# -*- coding: utf-8 -*-
"""传统融合基线：像素取大（max）、像素平均（mean）、拉普拉斯金字塔（laplacian）。

在 MSRS 测试集上生成灰度融合结果，输出到 results/baselines/<method>/<name>.png。
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset import build_pairs  # noqa: E402

_GAUSS = (torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0)
_GAUSS = (_GAUSS[:, None] * _GAUSS[None, :]).view(1, 1, 5, 5)


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def save_gray(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def _to_tensor(arr):
    return torch.from_numpy(arr)[None, None]


def _blur(x):
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), _GAUSS)


def _laplacian_pyramid(x, levels=4):
    pyr = []
    for _ in range(levels):
        down = _blur(x)[..., ::2, ::2]
        up = F.interpolate(down, size=x.shape[-2:], mode="bilinear", align_corners=False)
        pyr.append(x - up)
        x = down
    pyr.append(x)
    return pyr


def laplacian_fusion(ir, vis, levels=4):
    h, w = ir.shape[-2:]
    mult = 2 ** levels
    pad_h, pad_w = (-h) % mult, (-w) % mult
    if pad_h or pad_w:
        ir = F.pad(ir, (0, pad_w, 0, pad_h), mode="replicate")
        vis = F.pad(vis, (0, pad_w, 0, pad_h), mode="replicate")
    pyr_ir = _laplacian_pyramid(ir, levels)
    pyr_vis = _laplacian_pyramid(vis, levels)
    fused = []
    for l in range(levels):
        a, b = pyr_ir[l], pyr_vis[l]
        fused.append(torch.where(a.abs() >= b.abs(), a, b))
    x = 0.5 * (pyr_ir[-1] + pyr_vis[-1])
    for l in range(levels - 1, -1, -1):
        x = F.interpolate(x, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + fused[l]
    return x[..., :h, :w].clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="生成传统融合基线结果")
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_root", default="results/baselines")
    parser.add_argument("--methods", default="max,mean,laplacian")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"共 {len(pairs)} 对，方法: {methods}")

    for method in methods:
        out_dir = ROOT / args.out_root / method
        out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    for k, (ir_path, vis_path) in enumerate(pairs, 1):
        ir_np = load_gray(ir_path)
        vis_np = load_gray(vis_path)
        if ir_np.shape != vis_np.shape:
            vis_img = Image.fromarray((vis_np * 255).astype(np.uint8)).resize(
                (ir_np.shape[1], ir_np.shape[0]), Image.BILINEAR)
            vis_np = np.asarray(vis_img, dtype=np.float32) / 255.0
        ir = _to_tensor(ir_np)
        vis = _to_tensor(vis_np)
        with torch.no_grad():
            for method in methods:
                if method == "max":
                    fused = torch.maximum(ir, vis)[0, 0].numpy()
                elif method == "mean":
                    fused = (0.5 * (ir + vis))[0, 0].numpy()
                elif method == "laplacian":
                    fused = laplacian_fusion(ir, vis)[0, 0].numpy()
                else:
                    raise ValueError(f"unknown method: {method}")
                save_gray(fused, ROOT / args.out_root / method / f"{ir_path.stem}.png")
        if k % 50 == 0 or k == len(pairs):
            print(f"[{k}/{len(pairs)}] {ir_path.name}", flush=True)


if __name__ == "__main__":
    main()
