# -*- coding: utf-8 -*-
"""运行深度学习对比方法（DenseFuse / IFCNN / SeAFusion）并保存融合结果。

权重默认位于 data/_baselines/weights：
    densefuse_gray.model     DenseFuse 官方 PyTorch 参考权重
    IFCNN-MAX.pth            IFCNN-MAX 权重（VIF-Benchmark）
    SeAFusion.pth            SeAFusion 权重（VIF-Benchmark）
    resnet101-63fe2227.pth   IFCNN 的 conv1 初始化权重（ResNet101 ImageNet）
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
from baselines.models import DenseFuseNet, IFCNN, SeAFusionNet  # noqa: E402

WEIGHTS = ROOT / "data" / "_baselines" / "weights"

_IFCNN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IFCNN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_gray(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_model(method):
    if method == "densefuse":
        model = DenseFuseNet()
        state = _torch_load(WEIGHTS / "densefuse_gray.model")
        model.load_state_dict(state)
    elif method == "ifcnn":
        model = IFCNN(fuse_scheme=0)
        state = _torch_load(WEIGHTS / "IFCNN-MAX.pth")
        # conv1 不在 IFCNN 检查点中，使用 ResNet101 的 conv1
        res = _torch_load(WEIGHTS / "resnet101-63fe2227.pth")
        if "state_dict" in res:
            res = res["state_dict"]
        model.load_state_dict(state, strict=False)
        model.conv1.weight.data.copy_(res["conv1.weight"])
    elif method == "seafusion":
        model = SeAFusionNet(output=1)
        state = _torch_load(WEIGHTS / "SeAFusion.pth")
        model.load_state_dict(state)
    else:
        raise ValueError(method)
    model.eval()
    return model


def fuse_densefuse(model, ir_np, vis_np):
    # 官方实现输入/输出为 0-255 灰度
    ir = torch.from_numpy(ir_np * 255.0)[None, None]
    vis = torch.from_numpy(vis_np * 255.0)[None, None]
    with torch.no_grad():
        f1 = model.encoder(ir)[0]
        f2 = model.encoder(vis)[0]
        # DenseFuse 的 L1-norm 融合：按像素对通道求 L1 范数再归一化加权
        w1 = f1.abs().sum(dim=1, keepdim=True)
        w2 = f2.abs().sum(dim=1, keepdim=True)
        fused_feat = (w1 * f1 + w2 * f2) / (w1 + w2 + 1e-10)
        out = model.decoder([fused_feat])[0]
    return (out.clamp(0, 255.0) / 255.0)[0, 0].numpy()


def fuse_ifcnn(model, ir_np, vis_np):
    ir = torch.from_numpy(ir_np)[None, None].repeat(1, 3, 1, 1)
    vis = torch.from_numpy(vis_np)[None, None].repeat(1, 3, 1, 1)
    ir = (ir - _IFCNN_MEAN) / _IFCNN_STD
    vis = (vis - _IFCNN_MEAN) / _IFCNN_STD
    with torch.no_grad():
        out = model(ir, vis)
    out = (out * _IFCNN_STD + _IFCNN_MEAN).clamp(0.0, 1.0)
    # 与 VIF-Benchmark 中 cv2 BGR2GRAY 的权重一致
    gray = 0.114 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.299 * out[:, 2:3]
    return gray[0, 0].numpy()


def fuse_seafusion(model, vis_rgb, ir_np):
    # visible 取 Y 通道（[0,1]），红外为 [0,1] 灰度
    R, G, B = vis_rgb[..., 0], vis_rgb[..., 1], vis_rgb[..., 2]
    vis_y = 0.299 * R + 0.587 * G + 0.114 * B
    vy = torch.from_numpy(vis_y.astype(np.float32))[None, None]
    ir = torch.from_numpy(ir_np)[None, None]
    with torch.no_grad():
        out = model(vy, ir)
    return out[0, 0].clamp(0.0, 1.0).numpy()


def main():
    parser = argparse.ArgumentParser(description="运行外部融合对比方法")
    parser.add_argument("--method", required=True, choices=("densefuse", "ifcnn", "seafusion"))
    parser.add_argument("--ir_dir", default="data/MSRS/test/ir")
    parser.add_argument("--vis_dir", default="data/MSRS/test/vi")
    parser.add_argument("--out_root", default="results/baselines")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model = load_model(args.method)
    pairs = build_pairs(ROOT / args.ir_dir, ROOT / args.vis_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    out_dir = ROOT / args.out_root / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"method={args.method}, pairs={len(pairs)}, threads={torch.get_num_threads()}", flush=True)

    need_rgb = args.method == "seafusion"
    for k, (ir_path, vis_path) in enumerate(pairs, 1):
        ir_np = load_gray(ir_path)
        if need_rgb:
            vis_np = load_rgb(vis_path)
            if vis_np.shape[:2] != ir_np.shape:
                vis_img = Image.fromarray((vis_np * 255).astype(np.uint8)).resize(
                    (ir_np.shape[1], ir_np.shape[0]), Image.BILINEAR)
                vis_np = np.asarray(vis_img, dtype=np.float32) / 255.0
            fused = fuse_seafusion(model, vis_np, ir_np)
        else:
            vis_np = load_gray(vis_path)
            if vis_np.shape != ir_np.shape:
                vis_img = Image.fromarray((vis_np * 255).astype(np.uint8)).resize(
                    (ir_np.shape[1], ir_np.shape[0]), Image.BILINEAR)
                vis_np = np.asarray(vis_img, dtype=np.float32) / 255.0
            if args.method == "densefuse":
                fused = fuse_densefuse(model, ir_np, vis_np)
            else:
                fused = fuse_ifcnn(model, ir_np, vis_np)
        save_gray(fused, out_dir / f"{ir_path.stem}.png")
        if k % 20 == 0 or k == len(pairs):
            print(f"[{k}/{len(pairs)}] {ir_path.name}", flush=True)


if __name__ == "__main__":
    main()
