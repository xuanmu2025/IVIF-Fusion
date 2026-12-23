# -*- coding: utf-8 -*-
"""加载检查点，对成对红外/可见光图像做融合并计算指标。

示例：
    python test.py --checkpoint checkpoints/msrs/best.pth \
        --ir_dir data/MSRS/test/ir --vis_dir data/MSRS/test/vi \
        --save_dir results/msrs --color

输出：
    results/msrs/<name>.png        融合灰度图
    results/msrs/<name>_color.png  彩色融合图（--color，Y 取融合结果、Cb/Cr 取可见光原图）
    results/msrs/metrics.csv       每对图像的指标
    results/msrs/metrics_summary.csv  指标均值
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import PairedFusionDataset
from metrics import compute_metrics
from utils import build_model, get_device, torch_load

METRIC_KEYS = ('EN', 'SD', 'SF', 'MI', 'SCD', 'SSIM', 'Qabf', 'VIF')
METRIC_DIGITS = {'EN': 3, 'SD': 2, 'SF': 2, 'MI': 3, 'SCD': 4, 'SSIM': 4, 'Qabf': 4, 'VIF': 4}


def parse_args():
    parser = argparse.ArgumentParser(description="红外-可见光图像融合测试与指标计算")
    parser.add_argument('--checkpoint', required=True, help='训练好的检查点，如 checkpoints/msrs/best.pth')
    parser.add_argument('--ir_dir', required=True, help='红外测试图像目录')
    parser.add_argument('--vis_dir', required=True, help='可见光测试图像目录（与红外同名配对）')
    parser.add_argument('--save_dir', default='results', help='融合结果与指标保存目录')
    parser.add_argument('--fusion', default=None, choices=('l1', 'max', 'add'),
                        help='覆盖检查点中的融合策略；不指定则沿用训练配置')
    parser.add_argument('--color', action='store_true',
                        help='同时保存彩色融合图（融合 Y + 可见光原图 Cb/Cr）')
    parser.add_argument('--metrics', dest='metrics', action='store_true', default=True,
                        help='计算指标（默认开启）')
    parser.add_argument('--no_metrics', dest='metrics', action='store_false', help='不计算指标')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader 进程数')
    parser.add_argument('--device', default='auto', help='auto / cpu / cuda')
    parser.add_argument('--limit', type=int, default=0, help='只处理前 N 对图像，0 表示全部')
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch_load(args.checkpoint, map_location=device)
    cfg = dict(ckpt.get('config', {}))
    model = build_model(cfg, fusion=args.fusion, device=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"已加载检查点: {args.checkpoint} | 配置: {cfg} | 融合策略: {model.fusion} | 设备: {device}")

    dataset = PairedFusionDataset(args.ir_dir, args.vis_dir, patch_size=None, train=False, augment=False)
    total = len(dataset) if args.limit <= 0 else min(args.limit, len(dataset))
    print(f"共 {len(dataset)} 对图像，本次处理 {total} 对，结果保存到 {save_dir.resolve()}")

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(total):
            sample = dataset[i]
            name = sample['name']
            ir = sample['ir'].unsqueeze(0).to(device)    # (1,1,H,W)
            vis = sample['vis'].unsqueeze(0).to(device)
            fused = model(ir, vis)[0, 0].cpu().numpy()
            ir_np = sample['ir'][0].numpy()
            vis_np = sample['vis'][0].numpy()

            fused_u8 = np.clip(np.round(fused * 255.0), 0, 255).astype(np.uint8)
            fused_img = Image.fromarray(fused_u8)
            fused_img.save(save_dir / f"{name}.png")

            if args.color:
                with Image.open(dataset.pairs[i][1]) as img:
                    vis_rgb = img.convert('RGB')
                _, cb, cr = vis_rgb.convert('YCbCr').split()
                size = fused_img.size
                if cb.size != size:
                    cb = cb.resize(size, Image.BILINEAR)
                    cr = cr.resize(size, Image.BILINEAR)
                color_img = Image.merge('YCbCr', (fused_img, cb, cr)).convert('RGB')
                color_img.save(save_dir / f"{name}_color.png")

            if args.metrics:
                metrics = compute_metrics(fused, ir_np, vis_np)
                rows.append({'name': name, **metrics})

            if (i + 1) % 20 == 0 or i + 1 == total:
                print(f"[{i + 1}/{total}] 已处理 {name}，用时 {time.time() - t0:.1f}s")

    if args.metrics and rows:
        csv_path = save_dir / 'metrics.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['name', *METRIC_KEYS])
            writer.writeheader()
            writer.writerows(rows)

        means = {k: float(np.mean([row[k] for row in rows])) for k in METRIC_KEYS}
        summary_path = save_dir / 'metrics_summary.csv'
        with open(summary_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['metric', 'mean'])
            writer.writeheader()
            for k in METRIC_KEYS:
                writer.writerow({'metric': k, 'mean': f"{means[k]:.{METRIC_DIGITS[k]}f}"})

        print("\n指标均值（越大越好）:")
        print("  " + "  ".join(f"{k}={means[k]:.{METRIC_DIGITS[k]}f}" for k in METRIC_KEYS))
        print(f"逐图指标: {csv_path}")
        print(f"指标均值: {summary_path}")

    print(f"完成，共处理 {total} 对图像，耗时 {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
