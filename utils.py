# -*- coding: utf-8 -*-
"""通用小工具：随机种子、设备选择、兼容不同 torch 版本的检查点加载。"""
import random

import numpy as np
import torch

__all__ = ['set_seed', 'get_device', 'torch_load', 'build_model']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name='auto'):
    if name is None or str(name).lower() == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda 设备，但当前环境 torch.cuda.is_available() 为 False；"
                           "请检查驱动/CUDA 或改用 --device cpu")
    return device


def torch_load(path, map_location='cpu'):
    """加载检查点；兼容不支持 weights_only 参数的旧版 torch。"""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_model(cfg, fusion=None, device=None):
    """根据检查点/命令行配置构建模型。cfg 键：in_channels / base / fusion / norm / arch。

    旧检查点没有 arch 字段时按 'plain' 处理，保证向后兼容。
    """
    from model import AutoEncoderFusion

    fusion = fusion or cfg.get('fusion', 'l1')
    model = AutoEncoderFusion(
        in_channels=cfg.get('in_channels', 1),
        base=cfg.get('base', 16),
        fusion=fusion,
        norm=cfg.get('norm', 'bn'),
        arch=cfg.get('arch', 'plain'),
    )
    if device is not None:
        model = model.to(device)
    return model
