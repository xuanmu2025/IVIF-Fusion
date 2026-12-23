# -*- coding: utf-8 -*-
"""在统一指标脚本下评估任意方法保存的融合结果。

示例：
    python baselines/evaluate_fusion.py \
        --fused_dir results/baselines/seafusion \
        --ir_dir data/MSRS/test/ir --vis_dir data/MSRS/test/vi
输出：<fused_dir>/metrics.csv 与 <fused_dir>/metrics_summary.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset import list_images, build_pairs  # noqa: E402
from metrics import compute_metrics  # noqa: E402

METRIC_KEYS = ("EN", "SD", "SF", "MI", "SCD", "SSIM", "Qabf", "VIF")
METRIC_DIGITS = {"EN": 3, "SD": 2, "SF": 2, "MI": 3, "SCD": 4, "SSIM": 4, "Qabf": 4, "VIF": 4}


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description="统一评估融合结果目录")
    parser.add_argument("--fused_dir", required=True)
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    fused_dir = Path(args.fused_dir)
    if not fused_dir.is_absolute():
        fused_dir = ROOT / fused_dir
    out_dir = Path(args.out_dir) if args.out_dir else fused_dir
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    fused_files = list_images(fused_dir)
    fused_map = {p.stem: p for p in fused_files}
    use = []
    missing = []
    for ir_path, vis_path in pairs:
        f = fused_map.get(ir_path.stem)
        if f is None:
            missing.append(ir_path.stem)
        else:
            use.append((ir_path, vis_path, f))
    if missing:
        raise FileNotFoundError(f"融合目录缺少 {len(missing)} 个文件（如 {missing[:5]}）: {fused_dir}")
    print(f"评估 {len(use)} 对: {fused_dir}", flush=True)

    rows = []
    for i, (ir_path, vis_path, f_path) in enumerate(use, 1):
        fused = load_gray(f_path)
        ir = load_gray(ir_path)
        vis = load_gray(vis_path)
        if not (fused.shape == ir.shape == vis.shape):
            raise ValueError(f"尺寸不一致: {f_path.name}: {fused.shape}, {ir.shape}, {vis.shape}")
        m = compute_metrics(fused, ir, vis)
        rows.append({"name": ir_path.stem, **m})
        if i % 50 == 0 or i == len(use):
            print(f"[{i}/{len(use)}]", flush=True)

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", *METRIC_KEYS])
        writer.writeheader()
        writer.writerows(rows)
    means = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
    summary_path = out_dir / "metrics_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean"])
        writer.writeheader()
        for k in METRIC_KEYS:
            writer.writerow({"metric": k, "mean": f"{means[k]:.{METRIC_DIGITS[k]}f}"})
    print("MEAN " + " ".join(f"{k}={means[k]:.{METRIC_DIGITS[k]}f}" for k in METRIC_KEYS))
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()
