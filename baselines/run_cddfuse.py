# -*- coding: utf-8 -*-
"""运行 CDDFuse（Transformer/CNN 混合类对比方法）并保存 MSRS 测试集融合结果。

权重：data/_baselines/weights/CDDFuse_IVF.pth（官方 IVF 权重）。
流程与官方 test_IVF.py 一致：IR / 可见光灰度分别编码，基频与细节特征相加融合，
解码后逐图 min-max 归一化。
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
from baselines.cddfuse_net import (  # noqa: E402
    Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction,
)

WEIGHTS = ROOT / "data" / "_baselines" / "weights" / "CDDFuse_IVF.pth"


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def save_gray(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_weights(path):
    """兼容不同 PyTorch 版本的权重加载（旧版不支持 weights_only 参数）。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_models(device):
    encoder = Restormer_Encoder()
    decoder = Restormer_Decoder()
    base_fuse = BaseFeatureExtraction(dim=64, num_heads=8)
    detail_fuse = DetailFeatureExtraction(num_layers=1)
    state = load_weights(WEIGHTS)
    encoder.load_state_dict(strip_module(state["DIDF_Encoder"]))
    decoder.load_state_dict(strip_module(state["DIDF_Decoder"]))
    base_fuse.load_state_dict(strip_module(state["BaseFuseLayer"]))
    detail_fuse.load_state_dict(strip_module(state["DetailFuseLayer"]))
    for m in (encoder, decoder, base_fuse, detail_fuse):
        m.eval()
        if str(device) == "cpu":
            m.to(memory_format=torch.channels_last)
        m.to(device)
    return encoder, decoder, base_fuse, detail_fuse


def main():
    parser = argparse.ArgumentParser(description="运行 CDDFuse 融合")
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_root", default="results/baselines")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--shard_count", type=int, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    encoder, decoder, base_fuse, detail_fuse = build_models(device)
    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    pairs = pairs[args.shard_index::args.shard_count]
    out_dir = ROOT / args.out_root / "cddfuse"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"method=cddfuse, shard={args.shard_index}/{args.shard_count}, pairs={len(pairs)}, "
          f"threads={torch.get_num_threads()}, device={device}", flush=True)

    for k, (ir_path, vis_path) in enumerate(pairs, 1):
        out_path = out_dir / f"{ir_path.stem}.png"
        if out_path.exists():
            continue
        ir = load_gray(ir_path)
        vis = load_gray(vis_path)
        if vis.shape != ir.shape:
            vis_img = Image.fromarray((vis * 255).astype(np.uint8)).resize(
                (ir.shape[1], ir.shape[0]), Image.BILINEAR)
            vis = np.asarray(vis_img, dtype=np.float32) / 255.0
        ir_t = torch.from_numpy(ir)[None, None]
        vis_t = torch.from_numpy(vis)[None, None]
        if str(device) == "cpu":
            ir_t = ir_t.contiguous(memory_format=torch.channels_last)
            vis_t = vis_t.contiguous(memory_format=torch.channels_last)
        ir_t = ir_t.to(device)
        vis_t = vis_t.to(device)
        with torch.inference_mode():
            fv_b, fv_d, _ = encoder(vis_t)
            fi_b, fi_d, _ = encoder(ir_t)
            fused_b = base_fuse(fv_b + fi_b)
            fused_d = detail_fuse(fv_d + fi_d)
            fused, _ = decoder(vis_t, fused_b, fused_d)
            lo, hi = fused.min(), fused.max()
            fused = (fused - lo) / (hi - lo).clamp_min(1e-8)
        save_gray(fused[0, 0].detach().cpu().numpy(), out_path)
        if k % 10 == 0 or k == len(pairs):
            print(f"[{k}/{len(pairs)}] {ir_path.name}", flush=True)


if __name__ == "__main__":
    main()
