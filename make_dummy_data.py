# -*- coding: utf-8 -*-
"""生成合成红外-可见光成对图像，用于在不下载真实数据集时跑通训练/测试流程。

生成目录：
    <out>/train/ir/0000_IR.png    <out>/train/vi/0000_VIS.png
    <out>/test/ir/0000_IR.png     <out>/test/vi/0000_VIS.png
注意：合成数据只用于检查代码流程，不代表真实融合效果。
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_pair(rng, height, width):
    """生成一对人工场景：可见光为彩色几何形状，红外中"热目标"更亮。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    vis = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        vis[..., c] = 0.35 + 0.25 * (xx / width) + 0.10 * (yy / height)
    ir = 0.15 + 0.25 * (1.0 - yy / height)

    for _ in range(int(rng.integers(3, 7))):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, height))
        radius = int(rng.integers(max(2, min(height, width) // 10),
                                  max(3, min(height, width) // 3)))
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        vis[mask] = rng.uniform(0.2, 0.9, size=3)
        ir[mask] = rng.uniform(0.7, 1.0)

    vis += rng.normal(0.0, 0.02, vis.shape).astype(np.float32)
    ir += rng.normal(0.0, 0.02, ir.shape).astype(np.float32)
    return np.clip(ir, 0.0, 1.0), np.clip(vis, 0.0, 1.0)


def to_uint8(img):
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="生成合成成对图像用于流程自检")
    parser.add_argument('--out', default='data/dummy', help='输出根目录')
    parser.add_argument('--num_train', type=int, default=8, help='训练集图片对数')
    parser.add_argument('--num_test', type=int, default=2, help='测试集图片对数')
    parser.add_argument('--size', type=int, default=256, help='训练图尺寸（正方形）')
    parser.add_argument('--test_height', type=int, default=210, help='测试图高度（故意非 8 倍数）')
    parser.add_argument('--test_width', type=int, default=250, help='测试图宽度（故意非正方形）')
    parser.add_argument('--seed', type=int, default=0, help='随机种子')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    for split, count, height, width in (
        ('train', args.num_train, args.size, args.size),
        ('test', args.num_test, args.test_height, args.test_width),
    ):
        ir_dir = out / split / 'ir'
        vis_dir = out / split / 'vi'
        ir_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            ir, vis = make_pair(rng, height, width)
            name = f"{i:04d}"
            Image.fromarray(to_uint8(ir)).save(ir_dir / f"{name}_IR.png")
            Image.fromarray(to_uint8(vis)).save(vis_dir / f"{name}_VIS.png")
        print(f"{split}: {count} 对，{height}x{width} -> {out / split}")

    print("完成。示例训练命令见 README.md。")


if __name__ == '__main__':
    main()
