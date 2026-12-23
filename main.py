# -*- coding: utf-8 -*-
"""快速自检：只检查网络能否完成前向传播（不需要真实图片）。

真正的训练请用 train.py，测试/融合请用 test.py。
"""
import torch

from model import AutoEncoderFusion
from utils import get_device

DEVICE = get_device('auto')
IMG_SIZE = 256


def main():
    torch.manual_seed(0)
    model = AutoEncoderFusion(in_channels=1, base=16, fusion='l1', norm='bn', arch='skip').to(DEVICE)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备: {DEVICE} | 参数量: {n_params / 1e6:.3f}M")

    # 随机模拟两张灰度图张量，不需要图片文件
    ir_tensor = torch.rand((1, 1, IMG_SIZE, IMG_SIZE), device=DEVICE)
    vis_tensor = torch.rand((1, 1, IMG_SIZE, IMG_SIZE), device=DEVICE)

    with torch.no_grad():
        fused = model(ir_tensor, vis_tensor)
        rec_ir = model.reconstruct(ir_tensor)

    print("输入形状：", tuple(ir_tensor.shape), tuple(vis_tensor.shape))
    print("融合输出形状：", tuple(fused.shape))
    print("重建输出形状：", tuple(rec_ir.shape))
    assert fused.shape == ir_tensor.shape, "融合输出尺寸应与输入一致"
    assert rec_ir.shape == ir_tensor.shape, "重建输出尺寸应与输入一致"

    # 非 8 倍数尺寸也能自动 padding 后裁回原尺寸
    odd_ir = torch.rand((1, 1, 253, 251), device=DEVICE)
    odd_vis = torch.rand((1, 1, 253, 251), device=DEVICE)
    with torch.no_grad():
        odd_fused = model(odd_ir, odd_vis)
    print("任意尺寸（253x251）融合输出形状：", tuple(odd_fused.shape))
    assert odd_fused.shape == odd_ir.shape

    print("[OK] 网络前向传播跑通！")


if __name__ == "__main__":
    main()
