# -*- coding: utf-8 -*-
"""运行 SwinFusion（Transformer 类对比方法）并保存融合结果。

权重：data/_baselines/weights/SwinFusion.pth（VIF-Benchmark 发布的 SwinFusion 权重）。
按 VIF-Benchmark 的 SwinFusion 测试脚本处理：灰度输入、窗口边界反射填充后裁剪。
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
from baselines.swinfusion_net import SwinFusion  # noqa: E402

WEIGHTS = ROOT / "data" / "_baselines" / "weights" / "SwinFusion.pth"
WINDOW = 8


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def save_gray(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def load_model():
    try:
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(WEIGHTS, map_location="cpu")
    model = SwinFusion(upscale=1, in_chans=1, img_size=128, window_size=WINDOW, img_range=1.0,
                       depths=[6, 6, 6, 6], embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2,
                       upsampler=None, resi_connection="1conv")
    model.load_state_dict(checkpoint)
    model.eval()
    return model


def pad_reflect_flip(x, window=WINDOW):
    _, _, h, w = x.shape
    h_pad = (h // window + 1) * window - h
    w_pad = (w // window + 1) * window - w
    x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h + h_pad, :]
    x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w + w_pad]
    return x


def main():
    parser = argparse.ArgumentParser(description="运行 SwinFusion 融合")
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_root", default="results/baselines")
    parser.add_argument("--samples", default="", help="逗号分隔的样本名；为空则处理整集")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    model = load_model().to(device)
    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.samples:
        wanted = {s.strip() for s in args.samples.split(",") if s.strip()}
        pairs = [(a, b) for a, b in pairs if a.stem in wanted]
    if args.limit > 0:
        pairs = pairs[: args.limit]
    out_dir = ROOT / args.out_root / "swinfusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"method=swinfusion, pairs={len(pairs)}, threads={torch.get_num_threads()}, device={device}", flush=True)

    for k, (ir_path, vis_path) in enumerate(pairs, 1):
        out_path = out_dir / f"{ir_path.stem}.png"
        if out_path.exists():
            continue
        ir = torch.from_numpy(load_gray(ir_path))[None, None]
        vis = torch.from_numpy(load_gray(vis_path))[None, None]
        if vis.shape != ir.shape:
            vis = torch.nn.functional.interpolate(vis, size=ir.shape[-2:], mode="bilinear", align_corners=False)
        h, w = ir.shape[-2:]
        ir_p = pad_reflect_flip(ir)
        vis_p = pad_reflect_flip(vis)
        ir_p = ir_p.to(device)
        vis_p = vis_p.to(device)
        with torch.inference_mode():
            out = model(ir_p, vis_p)
        out = out[..., :h, :w].clamp(0.0, 1.0)[0, 0].detach().cpu().numpy()
        save_gray(out, out_path)
        print(f"[{k}/{len(pairs)}] {ir_path.name}", flush=True)


if __name__ == "__main__":
    main()
