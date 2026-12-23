# -*- coding: utf-8 -*-
"""红外-可见光图像融合常用客观指标（numpy 输入，输入为 [0,1] 的 2D 数组）。

已实现指标（除特别说明外，数值越大越好）：
    EN    信息熵（0-255 直方图，单位 bit）
    SD    标准差（0-255 尺度）
    SF    空间频率（0-255 尺度）
    MI    互信息总和 MI(F,IR) + MI(F,VIS)
    SCD   相关系数差之和（配准度/互补信息）
    SSIM  0.5 * (SSIM(F,IR) + SSIM(F,VIS))
    Qabf  0.5 * (Qabf(F,IR) + Qabf(F,VIS))，边缘信息保持度
    VIF   VIFP(IR,F) + VIFP(VIS,F)，像素域视觉信息保真度求和

说明：
    - 不同论文/toolbox 对 MI、VIF 是“求和”还是“取平均”、以及 Qabf/SSIM 的方向
      定义可能不同；本模块采用 IVIF 领域常见的“对两幅源图求和/求平均”约定，
      对比其他代码结果时请确认口径一致；
    - VIF 使用 Sheikh 等的像素域 VIF（VIFP）实现，噪声方差 sigma_nsq=2（0-255 尺度）；
    - Qabf 采用 Xydeas & Petrović 的 Sobel 梯度/方向保持公式。
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from losses import SSIM, gaussian_window

__all__ = [
    'compute_metrics',
    'entropy', 'std_dev', 'spatial_frequency',
    'mutual_information', 'scd', 'ssim', 'qabf', 'vifp',
]

_EPS = 1e-12
_SSIM = SSIM()


# ----------------------------------------------------------------------
# 公共工具
# ----------------------------------------------------------------------
def _to_2d(x):
    """接受 numpy / torch 输入，返回 [0,1] 的 2D float32 数组（3 通道转灰度）。"""
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim == 3:
        if arr.shape[-1] == 3:
            arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])
        elif arr.shape[0] == 3:
            arr = (0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2])
        else:
            raise ValueError(f"无法识别的图像形状: {arr.shape}")
    if arr.ndim != 2:
        raise ValueError(f"图像应为 2D 或带通道的 3D，实际形状: {arr.shape}")
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _quantize(x):
    """[0,1] -> uint8 (0-255)。"""
    return np.clip(np.round(np.asarray(x, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# EN / SD / SF（0-255 尺度）
# ----------------------------------------------------------------------
def entropy(x):
    """图像信息熵 EN（bit）。"""
    q = _quantize(x).ravel()
    hist = np.bincount(q, minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def std_dev(x):
    """图像标准差 SD（0-255 尺度）。"""
    q = _quantize(x).astype(np.float64)
    return float(q.std())


def spatial_frequency(x):
    """空间频率 SF（0-255 尺度）。"""
    q = _quantize(x).astype(np.float64)
    rf = np.sqrt(np.mean(np.diff(q, axis=0) ** 2))
    cf = np.sqrt(np.mean(np.diff(q, axis=1) ** 2))
    return float(np.sqrt(rf ** 2 + cf ** 2))


# ----------------------------------------------------------------------
# MI / SCD
# ----------------------------------------------------------------------
def mutual_information(a, b):
    """两幅图（0-255 量化后）的互信息（bit）。"""
    a = _quantize(a).ravel()
    b = _quantize(b).ravel()
    joint = np.histogram2d(a, b, bins=256, range=[[0, 256], [0, 256]])[0]
    joint = joint / joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    pab = joint[nz]
    return float(np.sum(pab * np.log2(pab / (pa @ pb)[nz])))


def _corr(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denom <= _EPS:
        return 0.0
    return float((a * b).sum() / denom)


def scd(fused, ir, vis):
    """SCD = corr(IR - F, IR) + corr(VIS - F, VIS)（输入 [0,1] 浮点）。"""
    fused = np.asarray(fused, dtype=np.float64)
    ir = np.asarray(ir, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    return float(_corr(ir - fused, ir) + _corr(vis - fused, vis))


# ----------------------------------------------------------------------
# SSIM
# ----------------------------------------------------------------------
def ssim(a, b):
    """单幅图像对的 SSIM（[0,1]，高斯窗 11x11）。"""
    ta = torch.from_numpy(np.asarray(a, dtype=np.float32))[None, None]
    tb = torch.from_numpy(np.asarray(b, dtype=np.float32))[None, None]
    return float(_SSIM(ta, tb))


# ----------------------------------------------------------------------
# Qabf（Xydeas & Petrović）
# ----------------------------------------------------------------------
_QABF_RG, _QABF_KG, _QABF_SG = 0.9994, -15.0, 0.5
_QABF_RA, _QABF_KA, _QABF_SA = 0.9879, -22.0, 0.8

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                         [-2.0, 0.0, 2.0],
                         [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0],
                         [0.0, 0.0, 0.0],
                         [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


def _gradient_mag_ori(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None]
    gx = F.conv2d(x, _SOBEL_X, padding=1)
    gy = F.conv2d(x, _SOBEL_Y, padding=1)
    g = torch.sqrt(gx * gx + gy * gy + _EPS)
    a = torch.atan2(gy, gx)
    return g, a


def _qabf_one(fused, src):
    gs, a_s = _gradient_mag_ori(src)
    gf, a_f = _gradient_mag_ori(fused)
    # 夹角按圆周最小夹角（∈[0, π]）
    diff = torch.abs(torch.atan2(torch.sin(a_s - a_f), torch.cos(a_s - a_f)))

    maximum = torch.maximum(gs, gf)
    minimum = torch.minimum(gs, gf)
    gamma_g = torch.where(maximum > 0, minimum / (maximum + _EPS), torch.ones_like(gs))
    gamma_a = (1.0 - diff / (math.pi / 2.0)).clamp(min=0.0)

    qg = _QABF_RG / (1.0 + torch.exp(_QABF_KG * (gamma_g - _QABF_SG)))
    qa = _QABF_RA / (1.0 + torch.exp(_QABF_KA * (gamma_a - _QABF_SA)))
    q = qg * qa

    weight = gs  # 以源图边缘强度加权
    denom = float(weight.sum())
    if denom <= _EPS:
        return 0.0
    return float((q * weight).sum() / denom)


def qabf(fused, src):
    """融合图相对单幅源图的 Qabf（[0,1]）。"""
    return _qabf_one(fused, src)


# ----------------------------------------------------------------------
# VIFP（Sheikh & Bovik 像素域 VIF）
# ----------------------------------------------------------------------
def _gaussian_blur(x, kernel):
    pad = kernel.shape[-1] // 2
    x = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    return F.conv2d(x, kernel)


def vifp(ref, dist, sigma_nsq=2.0):
    """VIFP(ref, dist)：以 ref 为参考，计算 dist 的视觉信息保真度。

    输入为 [0,1] 的 2D 数组；内部按 0-255 尺度计算。
    """
    ref_t = torch.from_numpy(np.asarray(ref, dtype=np.float32))[None, None] * 255.0
    dist_t = torch.from_numpy(np.asarray(dist, dtype=np.float32))[None, None] * 255.0
    eps = 1e-10
    num = ref_t.new_zeros(())
    den = ref_t.new_zeros(())

    for scale in range(1, 5):
        n = 2 ** (5 - scale) + 1        # 17, 9, 5, 3
        sigma = n / 5.0
        kernel = gaussian_window(n, sigma, 1)
        if scale > 1:
            ref_t = _gaussian_blur(ref_t, kernel)[:, :, ::2, ::2]
            dist_t = _gaussian_blur(dist_t, kernel)[:, :, ::2, ::2]

        mu1 = _gaussian_blur(ref_t, kernel)
        mu2 = _gaussian_blur(dist_t, kernel)
        sigma1_sq = _gaussian_blur(ref_t * ref_t, kernel) - mu1 * mu1
        sigma2_sq = _gaussian_blur(dist_t * dist_t, kernel) - mu2 * mu2
        sigma12 = _gaussian_blur(ref_t * dist_t, kernel) - mu1 * mu2
        sigma1_sq = sigma1_sq.clamp(min=0.0)
        sigma2_sq = sigma2_sq.clamp(min=0.0)

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        mask1 = sigma1_sq < eps
        g = torch.where(mask1, torch.zeros_like(g), g)
        sv_sq = torch.where(mask1, sigma2_sq, sv_sq)
        sigma1_sq = torch.where(mask1, torch.zeros_like(sigma1_sq), sigma1_sq)

        mask2 = sigma2_sq < eps
        g = torch.where(mask2, torch.zeros_like(g), g)
        sv_sq = torch.where(mask2, torch.zeros_like(sv_sq), sv_sq)

        mask3 = g < 0
        sv_sq = torch.where(mask3, sigma2_sq, sv_sq)
        g = torch.where(mask3, torch.zeros_like(g), g)

        sv_sq = sv_sq.clamp(min=eps)
        num = num + torch.log10(1.0 + g * g * sigma1_sq / (sv_sq + sigma_nsq)).sum()
        den = den + torch.log10(1.0 + sigma1_sq / sigma_nsq).sum()

    if float(den) <= eps:
        return 0.0
    return float(num / den)


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def compute_metrics(fused, ir, vis):
    """计算一组成对融合结果的全部指标，返回 dict[str, float]。

    Args:
        fused, ir, vis: 2D 数组或张量，范围 [0,1]，尺寸一致。
    """
    fused = _to_2d(fused)
    ir = _to_2d(ir)
    vis = _to_2d(vis)
    if not (fused.shape == ir.shape == vis.shape):
        raise ValueError(
            f"三幅图尺寸必须一致: fused={fused.shape}, ir={ir.shape}, vis={vis.shape}"
        )

    return {
        'EN': entropy(fused),
        'SD': std_dev(fused),
        'SF': spatial_frequency(fused),
        'MI': mutual_information(fused, ir) + mutual_information(fused, vis),
        'SCD': scd(fused, ir, vis),
        'SSIM': 0.5 * (ssim(fused, ir) + ssim(fused, vis)),
        'Qabf': 0.5 * (_qabf_one(fused, ir) + _qabf_one(fused, vis)),
        'VIF': vifp(ir, fused) + vifp(vis, fused),
    }
