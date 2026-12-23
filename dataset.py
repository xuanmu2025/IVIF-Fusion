# -*- coding: utf-8 -*-
"""红外-可见光成对数据读取。

目录要求：两个目录（红外/可见光）中图像按文件名成对，默认按“去掉模态前后缀后的
文件名主干”配对，例如：
    ir/00001.png      vis/00001.png
    ir/01_IR.png      vis/01_VIS.png
    ir/IR_01.png      vis/VIS_01.png
均能正确配对。VIS 图像统一转为灰度（PIL 的 L 模式，即 Y 通道）送入网络；
训练时可选随机裁剪与翻转，验证/测试时保持原图尺寸。

数据集目录示例（MSRS）：
    data/MSRS/train/ir/*.png      data/MSRS/train/vi/*.png
    data/MSRS/test/ir/*.png       data/MSRS/test/vi/*.png
"""
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.pgm', '.ppm'}

__all__ = ['PairedFusionDataset', 'list_images', 'build_pairs']


def list_images(root):
    """递归列出目录下的所有图像文件（按路径排序）。"""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {root}")
    files = sorted(p for p in root.rglob('*')
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"目录中没有找到图像（支持 {sorted(IMG_EXTS)}）: {root}")
    return files


def _normalize_stem(stem):
    """去掉文件名前/后的模态前后缀并转小写，用于跨命名规则配对。

    例：'01_IR' -> '01'，'VIS_01' -> '01'，'00001' -> '00001'。
    """
    s = stem.lower()
    changed = True
    while changed:
        changed = False
        s2 = re.sub(r'^[_\-\s]*(?:infrared|visible|thermal|lwir|vis|ir|vi)[_\-\s]+', '', s)
        if s2 != s:
            s = s2
            changed = True
        s2 = re.sub(r'[_\-\s]+(?:infrared|visible|thermal|lwir|vis|ir|vi)$', '', s)
        if s2 != s:
            s = s2
            changed = True
    return s


def _index_by_key(files):
    index = {}
    for path in files:
        key = _normalize_stem(path.stem)
        index.setdefault(key, []).append(path)
    return index


def build_pairs(ir_dir, vis_dir):
    """返回 [(ir_path, vis_path), ...]，按红外路径排序。配对不上时抛出清晰错误。"""
    ir_files = list_images(ir_dir)
    vis_files = list_images(vis_dir)
    ir_index = _index_by_key(ir_files)
    vis_index = _index_by_key(vis_files)

    # 检查同一侧是否有重名/同键文件
    for label, index in (('红外', ir_index), ('可见光', vis_index)):
        for key, paths in index.items():
            if len(paths) > 1:
                names = ', '.join(p.name for p in paths[:5])
                raise ValueError(
                    f"{label}目录中以下文件配对键相同（'{key}'），无法唯一配对: {names}"
                    "...请重命名或分开存放。"
                )

    common = sorted(set(ir_index) & set(vis_index))
    pairs = [(ir_index[key][0], vis_index[key][0]) for key in common]
    pairs.sort(key=lambda pair: str(pair[0]))

    only_ir = sorted(set(ir_index) - set(vis_index))
    only_vis = sorted(set(vis_index) - set(ir_index))
    if only_ir or only_vis:
        examples_ir = [ir_index[k][0].name for k in only_ir[:5]]
        examples_vis = [vis_index[k][0].name for k in only_vis[:5]]
        raise FileNotFoundError(
            f"成对数据不完整：红外 {len(ir_files)} 张、可见光 {len(vis_files)} 张；"
            f"红外未匹配 {len(only_ir)} 个（如 {examples_ir}），"
            f"可见光未匹配 {len(only_vis)} 个（如 {examples_vis}）。"
            "默认按去掉模态前后缀后的文件名配对（如 01_IR.png ↔ 01_VIS.png），请检查文件名。"
        )
    if not pairs:
        raise FileNotFoundError(f"没有可配对的数据: ir={ir_dir}, vis={vis_dir}")
    return pairs


class PairedFusionDataset(Dataset):
    """成对红外/可见光融合数据集。

    Args:
        ir_dir, vis_dir: 红外与可见光目录。
        patch_size: 训练随机裁剪尺寸；None 表示不裁剪（测试/验证用）。
        train: 是否处于训练模式（决定是否随机裁剪）。
        augment: 是否翻转增广；None 时跟随 train。
        indices: 可选，仅使用 build_pairs 结果中的这些下标（用于划分训练/验证集）。
        preload: 是否在初始化时把全部图像读入内存（CPU 训练可明显减少每 epoch 的
            磁盘读取时间；MSRS 全量约需 0.7 GB 内存）。
        center_crop: 可选，固定中心裁剪尺寸（元数据与训练同尺寸裁剪），用于验证时
            减少计算量；None 表示保持原图尺寸。
    """

    def __init__(self, ir_dir, vis_dir, patch_size=256, train=True,
                 augment=None, indices=None, preload=False, center_crop=None):
        self.ir_dir = Path(ir_dir)
        self.vis_dir = Path(vis_dir)
        all_pairs = build_pairs(ir_dir, vis_dir)
        if indices is not None:
            all_pairs = [all_pairs[i] for i in indices]
        self.pairs = all_pairs
        self.patch_size = patch_size
        self.train = train
        self.augment = train if augment is None else augment
        self.center_crop = center_crop
        self.preload = preload
        self._cache = None
        if preload:
            self._cache = [self._load_pair_images(i) for i in range(len(all_pairs))]

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _load_gray(path):
        with Image.open(path) as img:
            return img.convert('L')

    @staticmethod
    def _random_crop(ir, vis, patch):
        """在成对图像上做同位置随机裁剪；图像过小时等比放大到至少 patch。"""
        w, h = ir.size
        if w < patch or h < patch:
            scale = max(patch / w, patch / h)
            new_w = max(patch, int(round(w * scale)))
            new_h = max(patch, int(round(h * scale)))
            ir = ir.resize((new_w, new_h), Image.BILINEAR)
            vis = vis.resize((new_w, new_h), Image.BILINEAR)
            w, h = new_w, new_h
        x = random.randint(0, w - patch)
        y = random.randint(0, h - patch)
        box = (x, y, x + patch, y + patch)
        return ir.crop(box), vis.crop(box)

    @staticmethod
    def _center_crop(ir, vis, crop):
        """成对图像统一中心裁剪；图像过小时等比放大到至少 crop。"""
        w, h = ir.size
        if w < crop or h < crop:
            scale = max(crop / w, crop / h)
            new_size = (max(crop, int(round(w * scale))), max(crop, int(round(h * scale))))
            ir = ir.resize(new_size, Image.BILINEAR)
            vis = vis.resize(new_size, Image.BILINEAR)
            w, h = new_size
        left = (w - crop) // 2
        top = (h - crop) // 2
        box = (left, top, left + crop, top + crop)
        return ir.crop(box), vis.crop(box)

    def _load_pair_images(self, idx):
        ir_path, vis_path = self.pairs[idx]
        ir = self._load_gray(ir_path)
        vis = self._load_gray(vis_path)
        if ir.size != vis.size:
            # 成对数据应已配准；尺寸不一致时把可见光缩放到红外尺寸
            vis = vis.resize(ir.size, Image.BILINEAR)
        return ir, vis

    def _prepare_pair(self, idx):
        if self._cache is not None:
            ir, vis = self._cache[idx]
        else:
            ir, vis = self._load_pair_images(idx)
        if self.center_crop is not None:
            ir, vis = self._center_crop(ir, vis, self.center_crop)
        if self.train and self.patch_size is not None:
            ir, vis = self._random_crop(ir, vis, self.patch_size)
        if self.augment:
            if random.random() < 0.5:
                ir = ImageOps.mirror(ir)
                vis = ImageOps.mirror(vis)
            if random.random() < 0.5:
                ir = ImageOps.flip(ir)
                vis = ImageOps.flip(vis)
        return ir, vis

    def __getitem__(self, idx):
        ir, vis = self._prepare_pair(idx)
        ir_np = np.asarray(ir, dtype=np.float32) / 255.0
        vis_np = np.asarray(vis, dtype=np.float32) / 255.0
        return {
            'ir': torch.from_numpy(ir_np).unsqueeze(0),    # (1, H, W)
            'vis': torch.from_numpy(vis_np).unsqueeze(0),  # (1, H, W)
            'name': self.pairs[idx][0].stem,
        }
