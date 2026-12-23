# -*- coding: utf-8 -*-
"""对比实验用模型定义：DenseFuse、IFCNN、SeAFusion。

模型结构与官方/公开实现保持一致（仅做少量不改变权重键名的整理），
用于在同一个 MSRS 测试集上按统一指标脚本重新评估。
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# DenseFuse（hli1221/densefuse-pytorch 参考实现）
# ======================================================================
class DenseFuseConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super().__init__()
        reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.dropout = nn.Dropout2d(p=0.5)
        self.is_last = is_last

    def forward(self, x):
        out = self.conv2d(self.reflection_pad(x))
        if self.is_last is False:
            out = F.relu(out, inplace=True)
        return out


class DenseFuseDenseConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.dense_conv = DenseFuseConvLayer(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        out = self.dense_conv(x)
        return torch.cat([x, out], 1)


class DenseFuseDenseBlock(nn.Module):
    def __init__(self, in_channels, kernel_size, stride):
        super().__init__()
        out_channels_def = 16
        denseblock = []
        denseblock += [
            DenseFuseDenseConv2d(in_channels, out_channels_def, kernel_size, stride),
            DenseFuseDenseConv2d(in_channels + out_channels_def, out_channels_def, kernel_size, stride),
            DenseFuseDenseConv2d(in_channels + out_channels_def * 2, out_channels_def, kernel_size, stride),
        ]
        self.denseblock = nn.Sequential(*denseblock)

    def forward(self, x):
        return self.denseblock(x)


class DenseFuseNet(nn.Module):
    def __init__(self, input_nc=1, output_nc=1):
        super().__init__()
        nb_filter = [16, 64, 32, 16]
        kernel_size = 3
        stride = 1
        self.conv1 = DenseFuseConvLayer(input_nc, nb_filter[0], kernel_size, stride)
        self.DB1 = DenseFuseDenseBlock(nb_filter[0], kernel_size, stride)
        self.conv2 = DenseFuseConvLayer(nb_filter[1], nb_filter[1], kernel_size, stride)
        self.conv3 = DenseFuseConvLayer(nb_filter[1], nb_filter[2], kernel_size, stride)
        self.conv4 = DenseFuseConvLayer(nb_filter[2], nb_filter[3], kernel_size, stride)
        self.conv5 = DenseFuseConvLayer(nb_filter[3], output_nc, kernel_size, stride)

    def encoder(self, input):
        return [self.DB1(self.conv1(input))]

    def fusion(self, en1, en2):
        # 该参考实现默认使用 addition 策略
        return [(en1[0] + en2[0]) / 2]

    def decoder(self, f_en):
        x2 = self.conv2(f_en[0])
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        output = self.conv5(x4)
        return [output]


# ======================================================================
# IFCNN（Zhang et al., Information Fusion 2020；VIF-Benchmark 权重）
# ======================================================================
class IFCNNConvBlock(nn.Module):
    def __init__(self, inplane, outplane):
        super().__init__()
        self.padding = (1, 1, 1, 1)
        self.conv = nn.Conv2d(inplane, outplane, kernel_size=3, padding=0, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(outplane)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = F.pad(x, self.padding, "replicate")
        out = self.conv(out)
        out = self.bn(out)
        out = self.relu(out)
        return out


class IFCNN(nn.Module):
    """IFCNN-MAX：conv1 使用 ResNet101 的 ImageNet 预训练首个卷积层（stride=1）。"""

    def __init__(self, fuse_scheme=0):
        super().__init__()
        self.fuse_scheme = fuse_scheme  # 0=MAX, 1=SUM, 2=MEAN
        # 与 torchvision resnet101.conv1 结构一致，但 stride=1、padding=0
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=0, bias=False)
        self.conv2 = IFCNNConvBlock(64, 64)
        self.conv3 = IFCNNConvBlock(64, 64)
        self.conv4 = nn.Conv2d(64, 3, kernel_size=1, padding=0, stride=1, bias=True)

    def forward(self, *tensors):
        outs = [F.pad(t, (3, 3, 3, 3), mode="replicate") for t in tensors]
        outs = [self.conv1(t) for t in outs]
        outs = [self.conv2(t) for t in outs]
        if self.fuse_scheme == 0:
            out = outs[0]
            for t in outs[1:]:
                out = torch.max(out, t)
        elif self.fuse_scheme == 1:
            out = outs[0]
            for t in outs[1:]:
                out = out + t
        elif self.fuse_scheme == 2:
            out = outs[0]
            for t in outs[1:]:
                out = out + t
            out = out / len(outs)
        else:
            out = outs[0]
            for t in outs[1:]:
                out = torch.max(out, t)
        out = self.conv3(out)
        return self.conv4(out)


# ======================================================================
# SeAFusion（Tang et al., Information Fusion 2022；VIF-Benchmark 权重）
# ======================================================================
class SeAFusionConvBnLeakyRelu2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1,
                 dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), negative_slope=0.2)


class SeAFusionConvBnTanh2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1,
                 dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return torch.tanh(self.conv(x)) / 2 + 0.5


class SeAFusionConvLeakyRelu2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1,
                 dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, stride=stride, dilation=dilation, groups=groups)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), negative_slope=0.2)


class SeAFusionSobelxy(nn.Module):
    def __init__(self, channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super().__init__()
        sobel_filter = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        self.convx = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding,
                               stride=stride, dilation=dilation, groups=channels, bias=False)
        self.convx.weight.data.copy_(torch.from_numpy(sobel_filter))
        self.convy = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding,
                               stride=stride, dilation=dilation, groups=channels, bias=False)
        self.convy.weight.data.copy_(torch.from_numpy(sobel_filter.T))

    def forward(self, x):
        sobelx = self.convx(x)
        sobely = self.convy(x)
        return torch.abs(sobelx) + torch.abs(sobely)


class SeAFusionConv1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, stride=1,
                 dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, stride=stride, dilation=dilation, groups=groups)

    def forward(self, x):
        return self.conv(x)


class SeAFusionDenseBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = SeAFusionConvLeakyRelu2d(channels, channels)
        self.conv2 = SeAFusionConvLeakyRelu2d(2 * channels, channels)

    def forward(self, x):
        x = torch.cat((x, self.conv1(x)), dim=1)
        x = torch.cat((x, self.conv2(x)), dim=1)
        return x


class SeAFusionRGBD(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dense = SeAFusionDenseBlock(in_channels)
        self.convdown = SeAFusionConv1(3 * in_channels, out_channels)
        self.sobelconv = SeAFusionSobelxy(in_channels)
        self.convup = SeAFusionConv1(in_channels, out_channels)

    def forward(self, x):
        x1 = self.convdown(self.dense(x))
        x2 = self.convup(self.sobelconv(x))
        return F.leaky_relu(x1 + x2, negative_slope=0.1)


class SeAFusionNet(nn.Module):
    def __init__(self, output=1):
        super().__init__()
        vis_ch = [16, 32, 48]
        inf_ch = [16, 32, 48]
        output = 1
        self.vis_conv = SeAFusionConvLeakyRelu2d(1, vis_ch[0])
        self.vis_rgbd1 = SeAFusionRGBD(vis_ch[0], vis_ch[1])
        self.vis_rgbd2 = SeAFusionRGBD(vis_ch[1], vis_ch[2])
        self.inf_conv = SeAFusionConvLeakyRelu2d(1, inf_ch[0])
        self.inf_rgbd1 = SeAFusionRGBD(inf_ch[0], inf_ch[1])
        self.inf_rgbd2 = SeAFusionRGBD(inf_ch[1], inf_ch[2])
        self.decode4 = SeAFusionConvBnLeakyRelu2d(vis_ch[2] + inf_ch[2], vis_ch[1] + vis_ch[1])
        self.decode3 = SeAFusionConvBnLeakyRelu2d(vis_ch[1] + inf_ch[1], vis_ch[0] + inf_ch[0])
        self.decode2 = SeAFusionConvBnLeakyRelu2d(vis_ch[0] + inf_ch[0], vis_ch[0])
        self.decode1 = SeAFusionConvBnTanh2d(vis_ch[0], output)

    def forward(self, image_vis, image_ir):
        x_vis_origin = image_vis[:, :1]
        x_inf_origin = image_ir
        x_vis_p = self.vis_conv(x_vis_origin)
        x_vis_p1 = self.vis_rgbd1(x_vis_p)
        x_vis_p2 = self.vis_rgbd2(x_vis_p1)
        x_inf_p = self.inf_conv(x_inf_origin)
        x_inf_p1 = self.inf_rgbd1(x_inf_p)
        x_inf_p2 = self.inf_rgbd2(x_inf_p1)
        x = self.decode4(torch.cat((x_vis_p2, x_inf_p2), dim=1))
        x = self.decode3(x)
        x = self.decode2(x)
        return self.decode1(x)


# ======================================================================
# TarDAL（CVPR 2022；VIF-Benchmark 的 PyTorch 推理权重）
# ======================================================================
class TarDALGenerator(nn.Module):
    """TarDAL 生成器：IR 与可见光 Y 两通道输入，输出融合图。"""

    def __init__(self, dim=32, depth=3):
        super().__init__()
        self.depth = depth
        self.encoder = nn.Sequential(
            nn.Conv2d(2, dim, (3, 3), (1, 1), 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        self.dense = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim * (i + 1), dim, (3, 3), (1, 1), 1),
                nn.BatchNorm2d(dim),
                nn.ReLU(),
            ) for i in range(depth)
        ])
        self.fuse = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(dim * (depth + 1), dim * 4, (3, 3), (1, 1), 1),
                nn.ReLU(),
            ),
            nn.Sequential(
                nn.Conv2d(dim * 4, dim * 2, (3, 3), (1, 1), 1),
                nn.BatchNorm2d(dim * 2),
                nn.ReLU(),
            ),
            nn.Sequential(
                nn.Conv2d(dim * 2, dim, (3, 3), (1, 1), 1),
                nn.BatchNorm2d(dim),
                nn.ReLU(),
            ),
            nn.Sequential(
                nn.Conv2d(dim, 1, (3, 3), (1, 1), 1),
                nn.Tanh(),
            ),
        )

    def forward(self, ir, vi):
        src = torch.cat([ir, vi], dim=1)
        x = self.encoder(src)
        for i in range(self.depth):
            t = self.dense[i](x)
            x = torch.cat([x, t], dim=1)
        return self.fuse(x)
