# -*- coding: utf-8 -*-
"""统计模型参数量、权重存储、单对 FLOPs 与 CPU 推理时间。

测量条件：640×480 单对图像、float32、仅前向计算（不含图像 I/O 与指标计算）。
FLOPs 由 torch.utils.flop_counter.FlopCounterMode 统计（乘加按 2 次运算计）。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import AutoEncoderFusion  # noqa: E402
from baselines.models import DenseFuseNet, IFCNN, SeAFusionNet  # noqa: E402


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000.0)
    return float(np.median(times)), float(np.mean(times))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--out", default="results/complexity.csv")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    ir = torch.rand(1, 1, args.height, args.width)
    vis_y = torch.rand(1, 1, args.height, args.width)
    vis_rgb3 = ir.repeat(1, 3, 1, 1)

    with torch.no_grad():
        ours_plain = AutoEncoderFusion(arch="plain").eval()
        ours_skip = AutoEncoderFusion(arch="skip").eval()
        densefuse = DenseFuseNet().eval()
        ifcnn = IFCNN().eval()
        seafusion = SeAFusionNet().eval()

        def fuse_densefuse():
            f1 = densefuse.encoder(ir * 255.0)[0]
            f2 = densefuse.encoder(vis_y * 255.0)[0]
            w1 = f1.abs().sum(1, keepdim=True)
            w2 = f2.abs().sum(1, keepdim=True)
            ff = (w1 * f1 + w2 * f2) / (w1 + w2 + 1e-10)
            return densefuse.decoder([ff])[0]

        def fuse_seafusion():
            return seafusion(vis_y, ir)

        methods = [
            ("Ours (plain)", ours_plain, lambda: ours_plain(ir, vis_y)),
            ("Ours (skip)", ours_skip, lambda: ours_skip(ir, vis_y)),
            ("DenseFuse", densefuse, fuse_densefuse),
            ("IFCNN", ifcnn, lambda: ifcnn(vis_rgb3, vis_rgb3)),
            ("SeAFusion", seafusion, fuse_seafusion),
        ]

        rows = []
        for name, model, fn in methods:
            n_params = sum(p.numel() for p in model.parameters())
            with FlopCounterMode(display=False) as fc:
                fn()
            flops = fc.get_total_flops()
            median_ms, mean_ms = bench(fn)
            rows.append({
                "method": name,
                "params_M": round(n_params / 1e6, 4),
                "weight_MB_fp32": round(n_params * 4 / 1e6, 2),
                "GFLOPs": round(flops / 1e9, 2),
                "cpu_ms_median": round(median_ms, 1),
                "cpu_ms_mean": round(mean_ms, 1),
            })
            print(rows[-1], flush=True)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
