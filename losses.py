# -*- coding: utf-8 -*-
"""训练损失：SSIM 与重建损失。

训练方式（自编码器融合的标准做法）：
    分别把红外、可见光图像送入 decoder(encoder(x)) 做自身重建，
    loss = mse_weight * MSE(pred, target) + ssim_weight * (1 - SSIM(pred, target))
    融合只在推理/测试阶段通过 fusion 策略完成。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['gaussian_window', 'SSIM', 'ReconstructionLoss', 'FusionLoss']


def gaussian_window(window_size=11, sigma=1.5, channels=1):
    """生成 (channels, 1, window_size, window_size) 的高斯核。"""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window.expand(channels, 1, window_size, window_size).contiguous()


class SSIM(nn.Module):
    """可微 SSIM（高斯窗，默认 11x11 / sigma=1.5，输入取值范围 [0, 1]）。"""

    def __init__(self, window_size=11, sigma=1.5, data_range=1.0, reduction='mean'):
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range
        self.reduction = reduction
        self.register_buffer('window', gaussian_window(window_size, sigma, 1))
        self.register_buffer('window_3ch', gaussian_window(window_size, sigma, 3))

    def forward(self, x, y):
        if x.shape != y.shape:
            raise ValueError(f"SSIM 输入尺寸不一致: {tuple(x.shape)} vs {tuple(y.shape)}")
        channels = x.shape[1]
        if channels == 3:
            window = self.window_3ch
        elif channels == 1:
            window = self.window
        else:
            window = gaussian_window(self.window_size, 1.5, channels)
        window = window.to(device=x.device, dtype=x.dtype)
        pad = self.window_size // 2

        mu_x = F.conv2d(x, window, padding=pad, groups=channels)
        mu_y = F.conv2d(y, window, padding=pad, groups=channels)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x_sq
        sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y_sq
        sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
            (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        )
        if self.reduction == 'mean':
            return ssim_map.mean()
        if self.reduction == 'sum':
            return ssim_map.sum()
        if self.reduction == 'none':
            return ssim_map
        raise ValueError(f"不支持的 reduction: {self.reduction}")


class ReconstructionLoss(nn.Module):
    """重建损失 = mse_weight * MSE + ssim_weight * (1 - SSIM)。"""

    def __init__(self, mse_weight=1.0, ssim_weight=0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.ssim_weight = ssim_weight
        self.mse = nn.MSELoss()
        self.ssim = SSIM()

    def forward(self, pred, target):
        loss = pred.new_zeros(())
        if self.mse_weight > 0:
            loss = loss + self.mse_weight * self.mse(pred, target)
        if self.ssim_weight > 0:
            loss = loss + self.ssim_weight * (1.0 - self.ssim(pred, target))
        return loss


def _gradient_magnitude(x):
    """水平/竖直一阶差分的幅值（前向差分，边界补零）。"""
    gx = F.pad(x[..., 1:] - x[..., :-1], (0, 1))
    gy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


class FusionLoss(nn.Module):
    """融合监督损失：式 (3)-(6)。

        L_int    = || F - max(IR, VIS) ||_1
        L_grad   = || |grad F| - max(|grad IR|, |grad VIS|) ||_1
        L_struct = [1 - SSIM(F, IR)] + [1 - SSIM(F, VIS)]
        L_total  = L_rec + alpha * (L_int + beta * L_grad + gamma * L_struct)

    F 为推理阶段融合输出 D(Fuse(E(IR), E(VIS)))；max 为逐像素取大，
    ||.||_1 在 batch 与通道上取平均。所有项输入范围 [0,1]。
    """

    def __init__(self, alpha=0.2, beta=0.5, gamma=0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ssim = SSIM()

    def forward(self, fused, ir, vis, l_rec):
        l_int = torch.mean(torch.abs(fused - torch.maximum(ir, vis)))
        l_grad = torch.mean(torch.abs(
            _gradient_magnitude(fused)
            - torch.maximum(_gradient_magnitude(ir), _gradient_magnitude(vis))))
        l_struct = (1.0 - self.ssim(fused, ir)) + (1.0 - self.ssim(fused, vis))
        total = l_rec + self.alpha * (l_int + self.beta * l_grad + self.gamma * l_struct)
        return total, {'int': l_int.detach(), 'grad': l_grad.detach(), 'struct': l_struct.detach()}
