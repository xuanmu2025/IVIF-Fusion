# -*- coding: utf-8 -*-
"""红外-可见光图像融合网络（自编码器，DenseFuse 风格改进版）。

结构：
    plain 结构：共享编码器 in_ch -> base -> 2*base -> 4*base -> 4*base（三次下采样）
    skip  结构：带跳跃连接的多尺度融合（编码器输出 1/2、1/4 与全分辨率特征，
                各尺度分别融合后送入 U-Net 式解码器），细节保留更好
    融合策略：l1 = 软 L1 加权 / max = 绝对值取大 / add = 平均
    解码器：与编码器对称的 3 次上采样，sigmoid 输出 (0, 1)

用法：
    model = AutoEncoderFusion()
    fused = model(ir, vis)          # 测试/推理：融合（任意尺寸都可）
    rec_ir = model.reconstruct(ir)  # 训练：自编码重建（IR/VIS 分别喂入）

注意：
    - 输入需归一化到 [0, 1] 的单通道灰度图，形状 (B, 1, H, W)；
    - 编码器默认 3 次 stride=2 下采样，forward 会自动 padding 到 8 的倍数再裁回原尺寸；
    - 训练时 BatchNorm 需要 batch_size > 1，小 batch 可用 norm='gn'。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    'AutoEncoderFusion',
    'Encoder',
    'Decoder',
    'EncoderSkip',
    'DecoderSkip',
    'ConvBlock',
    'make_norm',
    'SOFT_L1_FUSION',
]

# 编码器总下采样倍数（3 次 stride=2）
PAD_MULTIPLE = 8


def make_norm(channels, norm='bn'):
    """构造归一化层：bn（默认）、gn、in。"""
    if norm == 'bn':
        return nn.BatchNorm2d(channels)
    if norm == 'gn':
        groups = min(8, channels)
        while groups > 0 and channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm == 'in':
        return nn.InstanceNorm2d(channels, affine=True)
    raise ValueError(f"不支持的 norm: {norm}，可选: bn / gn / in")


class ConvBlock(nn.Module):
    """Conv3x3 -> Norm -> ReLU。"""

    def __init__(self, in_channels, out_channels, stride=1, norm='bn'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              stride=stride, padding=1)
        self.norm = make_norm(out_channels, norm)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)), inplace=True)


class Encoder(nn.Module):
    """共享特征编码器。输入 H x W，输出 (H/8) x (W/8) 的 4*base 通道特征。"""

    def __init__(self, in_channels=1, base=16, norm='bn'):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, base, stride=2, norm=norm)      # H/2
        self.conv2 = ConvBlock(base, base * 2, stride=2, norm=norm)         # H/4
        self.conv3 = ConvBlock(base * 2, base * 4, stride=2, norm=norm)     # H/8
        self.conv4 = ConvBlock(base * 4, base * 4, stride=1, norm=norm)     # H/8

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x


class Decoder(nn.Module):
    """与编码器对称的 3 次上采样解码器，sigmoid 输出 (0, 1)。"""

    def __init__(self, out_channels=1, base=16, norm='bn'):
        super().__init__()
        self.conv1 = ConvBlock(base * 4, base * 4, stride=1, norm=norm)
        self.conv2 = ConvBlock(base * 4, base * 4, stride=1, norm=norm)
        self.conv3 = ConvBlock(base * 4, base * 2, stride=1, norm=norm)
        self.conv4 = ConvBlock(base * 2, base, stride=1, norm=norm)
        self.out = nn.Conv2d(base, out_channels, kernel_size=3, padding=1)

    def forward(self, feat):
        x = self.conv1(feat)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv2(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv3(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv4(x)
        x = self.out(x)
        return torch.sigmoid(x)


class EncoderSkip(nn.Module):
    """带多尺度跳跃特征的编码器（skip 结构）。

    额外增加一个保持分辨率的 conv0，并返回 (H, base) 的全分辨率特征；
    返回 (最终特征, (全分辨率特征, 1/2 特征, 1/4 特征))。
    """

    def __init__(self, in_channels=1, base=16, norm='bn'):
        super().__init__()
        self.conv0 = ConvBlock(in_channels, base, stride=1, norm=norm)   # H,     base
        self.conv1 = ConvBlock(base, base, stride=2, norm=norm)         # H/2,   base
        self.conv2 = ConvBlock(base, base * 2, stride=2, norm=norm)     # H/4,   2*base
        self.conv3 = ConvBlock(base * 2, base * 4, stride=2, norm=norm) # H/8,   4*base
        self.conv4 = ConvBlock(base * 4, base * 4, stride=1, norm=norm) # H/8,   4*base

    def forward(self, x):
        e0 = self.conv0(x)
        e1 = self.conv1(e0)
        e2 = self.conv2(e1)
        e3 = self.conv3(e2)
        feat = self.conv4(e3)
        return feat, (e0, e1, e2)


class DecoderSkip(nn.Module):
    """与 EncoderSkip 对应的 U-Net 式解码器，使用融合后的多尺度跳跃特征。"""

    def __init__(self, out_channels=1, base=16, norm='bn'):
        super().__init__()
        self.conv1 = ConvBlock(base * 4, base * 4, stride=1, norm=norm)
        self.conv2 = ConvBlock(base * 4 + base * 2, base * 4, stride=1, norm=norm)
        self.conv3 = ConvBlock(base * 4 + base, base * 2, stride=1, norm=norm)
        self.conv4 = ConvBlock(base * 2 + base, base, stride=1, norm=norm)
        self.out = nn.Conv2d(base, out_channels, kernel_size=3, padding=1)

    def forward(self, feat, skips):
        e0, e1, e2 = skips
        x = self.conv1(feat)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv2(torch.cat([x, e2], dim=1))
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv3(torch.cat([x, e1], dim=1))
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv4(torch.cat([x, e0], dim=1))
        x = self.out(x)
        return torch.sigmoid(x)


def SOFT_L1_FUSION(feat_ir, feat_vis, eps=1e-6):
    """软 L1 融合：w = |f_ir| / (|f_ir| + |f_vis|)，fused = w*f_ir + (1-w)*f_vis。

    与 DenseFuse 的 l1-norm 策略一致；相比硬取大，两路特征都能保留梯度。
    """
    weight_ir = torch.abs(feat_ir)
    weight_vis = torch.abs(feat_vis)
    weight = weight_ir / (weight_ir + weight_vis + eps)
    return weight * feat_ir + (1.0 - weight) * feat_vis


def _max_fusion(feat_ir, feat_vis):
    """绝对值取大（原 main.py 中的 l1_fusion，硬选择）。"""
    mask = (torch.abs(feat_ir) >= torch.abs(feat_vis)).to(feat_ir.dtype)
    return mask * feat_ir + (1.0 - mask) * feat_vis


def _add_fusion(feat_ir, feat_vis):
    return 0.5 * (feat_ir + feat_vis)


class AutoEncoderFusion(nn.Module):
    """IR/VIS 共享编码器 + 逐元素融合 + 解码器。

    Args:
        in_channels: 输入/输出通道数，默认 1（灰度 / 可见光 Y 通道）。
        base: 基础通道数，默认 16（编码器通道 16/32/64/64）。
        fusion: 'l1'（默认，软 L1）、'max'（取大）、'add'（平均）。
        norm: 'bn'（默认）、'gn'、'in'。
        arch: 'plain'（原自编码器结构，向后兼容旧检查点）或 'skip'
            （多尺度跳跃连接 + 各尺度融合，推荐用于新训练）。
    """

    FUSION_MODES = ('l1', 'max', 'add')
    ARCH_MODES = ('plain', 'skip')

    def __init__(self, in_channels=1, base=16, fusion='l1', norm='bn', arch='plain'):
        super().__init__()
        if fusion not in self.FUSION_MODES:
            raise ValueError(f"不支持的 fusion: {fusion}，可选: {self.FUSION_MODES}")
        if arch not in self.ARCH_MODES:
            raise ValueError(f"不支持的 arch: {arch}，可选: {self.ARCH_MODES}")
        self.in_channels = in_channels
        self.base = base
        self.fusion = fusion
        self.norm = norm
        self.arch = arch
        if arch == 'skip':
            self.encoder = EncoderSkip(in_channels=in_channels, base=base, norm=norm)
            self.decoder = DecoderSkip(out_channels=in_channels, base=base, norm=norm)
        else:
            self.encoder = Encoder(in_channels=in_channels, base=base, norm=norm)
            self.decoder = Decoder(out_channels=in_channels, base=base, norm=norm)

    # ---------- 基础组件 ----------
    def encode(self, x):
        """编码；skip 结构返回 (最终特征, 多尺度跳跃特征)，plain 结构只返回最终特征。"""
        return self.encoder(x)

    def decode(self, feat, skips=None):
        if self.arch == 'skip':
            return self.decoder(feat, skips)
        return self.decoder(feat)

    def fuse_features(self, feat_ir, feat_vis):
        """在特征空间融合。"""
        if self.fusion == 'l1':
            return SOFT_L1_FUSION(feat_ir, feat_vis)
        if self.fusion == 'max':
            return _max_fusion(feat_ir, feat_vis)
        if self.fusion == 'add':
            return _add_fusion(feat_ir, feat_vis)
        raise ValueError(f"不支持的 fusion: {self.fusion}")

    @staticmethod
    def pad_to_multiple(x, multiple=PAD_MULTIPLE):
        """用 replicate 边界补齐到 multiple 的倍数，避免下采样/上采样尺寸不匹配。"""
        h, w = x.shape[-2:]
        pad_h = (-h) % multiple
        pad_w = (-w) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return x

    # ---------- 对外接口 ----------
    def reconstruct(self, x):
        """自编码重建：decoder(encoder(x))，用于训练。输出与原图同尺寸。"""
        h, w = x.shape[-2:]
        x_pad = self.pad_to_multiple(x)
        encoded = self.encode(x_pad)
        if self.arch == 'skip':
            feat, skips = encoded
            out = self.decode(feat, skips)
        else:
            out = self.decode(encoded)
        return out[..., :h, :w]

    def forward(self, img_ir, img_vis):
        """融合：分别编码 -> 融合特征 -> 解码。输入可为任意尺寸的 4D 张量。"""
        h, w = img_ir.shape[-2:]
        ir_pad = self.pad_to_multiple(img_ir)
        vis_pad = self.pad_to_multiple(img_vis)
        if self.arch == 'skip':
            feat_ir, skips_ir = self.encode(ir_pad)
            feat_vis, skips_vis = self.encode(vis_pad)
            fused_feat = self.fuse_features(feat_ir, feat_vis)
            fused_skips = tuple(self.fuse_features(a, b) for a, b in zip(skips_ir, skips_vis))
            fused = self.decode(fused_feat, fused_skips)
        else:
            feat_ir = self.encode(ir_pad)
            feat_vis = self.encode(vis_pad)
            fused = self.decode(self.fuse_features(feat_ir, feat_vis))
        return fused[..., :h, :w]
