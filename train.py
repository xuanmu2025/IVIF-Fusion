# -*- coding: utf-8 -*-
"""训练红外-可见光融合自编码器。

训练目标：共享编码器 + 解码器分别重建红外、可见光图像（重建损失），
推理时再用融合策略（l1 / max / add）生成融合图。

示例：
    python train.py --ir_dir data/MSRS/train/ir --vis_dir data/MSRS/train/vi \
        --save_dir checkpoints/msrs --epochs 50 --batch_size 8 --patch_size 256

    # 使用独立验证集
    python train.py --ir_dir data/MSRS/train/ir --vis_dir data/MSRS/train/vi \
        --val_ir_dir data/MSRS/test/ir --val_vis_dir data/MSRS/test/vi \
        --save_dir checkpoints/msrs --epochs 50
"""
import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import PairedFusionDataset
from losses import ReconstructionLoss, FusionLoss
from utils import build_model, get_device, set_seed, torch_load


def parse_args():
    parser = argparse.ArgumentParser(description="训练红外-可见光图像融合自编码器")
    parser.add_argument('--ir_dir', required=True, help='红外训练图像目录')
    parser.add_argument('--vis_dir', required=True, help='可见光训练图像目录（与红外同名配对）')
    parser.add_argument('--val_ir_dir', default=None, help='验证集红外目录（可选）')
    parser.add_argument('--val_vis_dir', default=None, help='验证集可见光目录（可选）')
    parser.add_argument('--save_dir', default='checkpoints', help='检查点保存目录')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size（BatchNorm 需 >= 2）')
    parser.add_argument('--patch_size', type=int, default=256, help='训练随机裁剪尺寸')
    parser.add_argument('--lr', type=float, default=1e-4, help='初始学习率（Adam）')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Adam weight decay')
    parser.add_argument('--base', type=int, default=16, help='基础通道数（编码器 16/32/64/64）')
    parser.add_argument('--arch', default='skip', choices=('plain', 'skip'),
                        help='模型结构：skip=多尺度跳跃连接（推荐，默认），plain=基础自编码器')
    parser.add_argument('--fusion', default='l1', choices=('l1', 'max', 'add'),
                        help='融合策略：l1=软 L1 加权，max=绝对值取大，add=平均')
    parser.add_argument('--norm', default='bn', choices=('bn', 'gn', 'in'), help='归一化层类型')
    parser.add_argument('--mse_weight', type=float, default=1.0, help='MSE 重建损失权重')
    parser.add_argument('--ssim_weight', type=float, default=0.5, help='(1-SSIM) 损失权重')
    parser.add_argument('--fusion_loss', action='store_true',
                        help='启用式(3)-(6)融合监督损失：L_total = L_rec + alpha*(L_int + beta*L_grad + gamma*L_struct)')
    parser.add_argument('--alpha', type=float, default=0.2, help='融合监督项总权重 alpha（默认 0.2）')
    parser.add_argument('--beta', type=float, default=0.5, help='梯度项权重 beta（默认 0.5）')
    parser.add_argument('--gamma', type=float, default=0.5, help='结构项权重 gamma（默认 0.5）')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='梯度裁剪阈值，0 表示不裁剪')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='未提供验证集目录时，从训练集中随机划出的验证比例')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader 进程数')
    parser.add_argument('--threads', type=int, default=0,
                        help='CPU 线程数，0 表示沿用 PyTorch 默认值（约为物理核心数）')
    parser.add_argument('--preload', action='store_true',
                        help='启动时把所有图像读入内存，减少每 epoch 的磁盘读取（约占 0.7GB 内存/千对）')
    parser.add_argument('--val_crop', type=int, default=0,
                        help='验证集中心裁剪尺寸（如 256），0 表示整图验证；可大幅降低验证耗时')
    parser.add_argument('--val_every', type=int, default=1,
                        help='每 N 个 epoch 在验证集上评估一次（最后一个 epoch 总会评估）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--device', default='auto', help='auto / cpu / cuda')
    parser.add_argument('--resume', default=None, help='从检查点继续训练（如 checkpoints/msrs/last.pth）')
    return parser.parse_args()


@torch.no_grad()
def evaluate_reconstruction(model, loader, criterion, device):
    """使用模型当前 BN 统计量，在验证集上计算平均重建损失。"""
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        ir = batch['ir'].to(device)
        vis = batch['vis'].to(device)
        loss = criterion(model.reconstruct(ir), ir) + criterion(model.reconstruct(vis), vis)
        total += loss.item() * ir.size(0)
        count += ir.size(0)
    return total / max(count, 1)


def build_datasets(args):
    """构建训练/验证数据集；未给验证目录时按 val_ratio 随机划分。"""
    train_common = dict(patch_size=args.patch_size, train=True, preload=args.preload)
    val_common = dict(patch_size=None, train=False, augment=False, preload=args.preload,
                      center_crop=args.val_crop if args.val_crop > 0 else None)
    if args.val_ir_dir is not None:
        train_ds = PairedFusionDataset(args.ir_dir, args.vis_dir, **train_common)
        val_ds = PairedFusionDataset(args.val_ir_dir, args.val_vis_dir, **val_common)
        return train_ds, val_ds

    if not (0.0 < args.val_ratio < 1.0):
        raise SystemExit("--val_ratio 需在 (0, 1) 内；或同时提供 --val_ir_dir 与 --val_vis_dir")

    # 划分验证集时先用不预加载的数据集拿到配对列表，避免重复占内存
    base_ds = PairedFusionDataset(args.ir_dir, args.vis_dir, patch_size=args.patch_size, train=True)
    n_total = len(base_ds)
    n_val = max(1, int(round(n_total * args.val_ratio)))
    if n_total - n_val < 1:
        raise SystemExit(f"训练数据过少（共 {n_total} 对），无法划分训练/验证集")
    generator = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    train_indices = sorted(perm[n_val:])
    val_indices = sorted(perm[:n_val])

    train_ds = PairedFusionDataset(args.ir_dir, args.vis_dir, indices=train_indices, **train_common)
    val_ds = PairedFusionDataset(args.ir_dir, args.vis_dir, indices=val_indices, **val_common)
    return train_ds, val_ds


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = get_device(args.device)

    if (args.val_ir_dir is None) != (args.val_vis_dir is None):
        raise SystemExit("--val_ir_dir 与 --val_vis_dir 必须同时提供")
    if args.patch_size <= 0:
        raise SystemExit("--patch_size 必须为正整数")
    if args.batch_size < 1:
        raise SystemExit("--batch_size 必须 >= 1")
    if args.norm == 'bn' and args.batch_size == 1:
        raise SystemExit("BatchNorm 在 batch_size=1 时无法训练，请增大 --batch_size 或改用 --norm gn")
    if args.val_crop < 0:
        raise SystemExit("--val_crop 不能为负数")
    if args.val_every < 1:
        raise SystemExit("--val_every 必须 >= 1")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = build_datasets(args)
    if len(train_ds) < 2 and args.norm == 'bn':
        raise SystemExit(f"BatchNorm 训练至少需要 2 张训练图（当前 {len(train_ds)} 张），请改用 --norm gn")

    pin_memory = device.type == 'cuda'
    drop_last = len(train_ds) >= args.batch_size and (len(train_ds) % args.batch_size) == 1
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin_memory,
                              drop_last=drop_last, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=args.workers, pin_memory=pin_memory,
                            persistent_workers=args.workers > 0)

    model_cfg = {'in_channels': 1, 'base': args.base, 'fusion': args.fusion,
                 'norm': args.norm, 'arch': args.arch}
    resume_ckpt = torch_load(args.resume, map_location=device) if args.resume else None
    if resume_ckpt is not None:
        model_cfg.update(resume_ckpt.get('config', {}))

    model = build_model(model_cfg, device=device)
    criterion = ReconstructionLoss(mse_weight=args.mse_weight, ssim_weight=args.ssim_weight)
    fusion_criterion = FusionLoss(alpha=args.alpha, beta=args.beta, gamma=args.gamma) if args.fusion_loss else None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    start_epoch = 0
    best_loss = float('inf')
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model_state'])
        if 'optimizer_state' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        sched_state = resume_ckpt.get('scheduler_state')
        if sched_state is not None:
            saved_tmax = sched_state.get('T_max')
            if saved_tmax is None or saved_tmax == args.epochs:
                scheduler.load_state_dict(sched_state)
            else:
                print(f"注意: 检查点的学习率调度 T_max={saved_tmax} 与当前 --epochs={args.epochs} "
                      "不一致，按当前 epochs 重新初始化学习率调度")
        start_epoch = int(resume_ckpt.get('epoch', 0))
        best_loss = float(resume_ckpt.get('best_loss', float('inf')))
        print(f"已加载检查点 {args.resume}，从 epoch {start_epoch + 1} 继续，best_loss={best_loss:.4f}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备: {device} | 训练 {len(train_ds)} 对 | 验证 {len(val_ds)} 对 | 参数 {n_params / 1e6:.3f}M")
    print(f"配置: {model_cfg} | lr={args.lr} | batch={args.batch_size} | patch={args.patch_size} | "
          f"threads={torch.get_num_threads()} | preload={args.preload}")
    print(f"验证: 每 {args.val_every} 个 epoch，裁剪 {args.val_crop if args.val_crop > 0 else '整图'}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        seen = 0
        t0 = time.time()
        for batch in train_loader:
            ir = batch['ir'].to(device, non_blocking=pin_memory)
            vis = batch['vis'].to(device, non_blocking=pin_memory)

            pred_ir = model.reconstruct(ir)
            pred_vis = model.reconstruct(vis)
            l_rec = criterion(pred_ir, ir) + criterion(pred_vis, vis)
            loss = l_rec
            if fusion_criterion is not None:
                fused = model(ir, vis)
                loss, _ = fusion_criterion(fused, ir, vis, l_rec)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs = ir.size(0)
            running += loss.item() * bs
            seen += bs

        scheduler.step()
        train_loss = running / max(seen, 1)
        is_last_epoch = (epoch + 1) == args.epochs
        do_val = ((epoch + 1) % args.val_every == 0) or is_last_epoch
        val_loss = None
        improved = False
        if do_val:
            val_loss = evaluate_reconstruction(model, val_loader, criterion, device)
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]['lr']
        val_text = f"{val_loss:.4f}" if val_loss is not None else "-"
        print(f"Epoch {epoch + 1:03d}/{args.epochs} | train {train_loss:.4f} | "
              f"val {val_text} | lr {lr_now:.2e} | {elapsed:.1f}s"
              + (" | *best*" if improved else ""))

        ckpt = {
            'epoch': epoch + 1,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_loss': best_loss,
            'config': model_cfg,
            'args': vars(args),
        }
        if improved:
            torch.save(ckpt, save_dir / 'best.pth')
        torch.save(ckpt, save_dir / 'last.pth')

    print(f"训练结束。最优验证损失 {best_loss:.4f}，检查点保存在 {save_dir.resolve()}")
    if (save_dir / 'best.pth').exists():
        print(f"  最优模型: {save_dir / 'best.pth'}")
    print(f"  最后模型: {save_dir / 'last.pth'}")


if __name__ == '__main__':
    main()
