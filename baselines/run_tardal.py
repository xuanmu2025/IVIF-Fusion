# -*- coding: utf-8 -*-
"""运行 TarDAL（GAN 类对比方法）并在 MSRS 测试集上保存融合结果。

权重：data/_baselines/weights/tardal.pt（VIF-Benchmark 发布的 TarDAL-DT 权重）
预处理与 VIF-Benchmark 的 TarDAL 推理一致：IR 灰度与可见光灰度（Y）均归一化到 [0,1]。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset import build_pairs  # noqa: E402
from baselines.models import TarDALGenerator  # noqa: E402

WEIGHTS = ROOT / "data" / "_baselines" / "weights"


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def save_gray(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    parser = argparse.ArgumentParser(description="运行 TarDAL 融合")
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_root", default="results/baselines")
    parser.add_argument("--weights", default=str(WEIGHTS / "tardal.pt"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model = TarDALGenerator(dim=32, depth=3)
    state = torch.load(args.weights, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state and not any(k.startswith(("encoder.", "dense.", "fuse.")) for k in state):
        state = state["model"]
    model.load_state_dict(state)
    model.eval()

    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    out_dir = ROOT / args.out_root / "tardal"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"method=tardal, pairs={len(pairs)}, threads={torch.get_num_threads()}", flush=True)

    for k, (ir_path, vis_path) in enumerate(pairs, 1):
        ir = load_gray(ir_path)
        vis = load_gray(vis_path)
        if vis.shape != ir.shape:
            vis_img = Image.fromarray((vis * 255).astype(np.uint8)).resize(
                (ir.shape[1], ir.shape[0]), Image.BILINEAR)
            vis = np.asarray(vis_img, dtype=np.float32) / 255.0
        ir_t = torch.from_numpy(ir)[None, None]
        vis_t = torch.from_numpy(vis)[None, None]
        with torch.no_grad():
            fused = model(ir_t, vis_t).clamp(0.0, 1.0)[0, 0].numpy()
        save_gray(fused, out_dir / f"{ir_path.stem}.png")
        if k % 50 == 0 or k == len(pairs):
            print(f"[{k}/{len(pairs)}] {ir_path.name}", flush=True)


if __name__ == "__main__":
    main()
