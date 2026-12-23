# 对比实验

本目录用于在同一个 MSRS 测试集（361 对）上，用与项目一致的指标脚本评估传统方法、DenseFuse、IFCNN、
SeAFusion，以及补充的 Transformer/GAN 类方法（CDDFuse、SwinFusion、TarDAL）。

## 方法

| 方法 | 类型 | 实现/权重来源 |
|---|---|---|
| max | 像素级取大 | 本目录 `traditional.py` |
| mean | 像素级平均 | 本目录 `traditional.py` |
| laplacian | 拉普拉斯金字塔（4 层，细节层绝对值取大，基底层平均） | 本目录 `traditional.py`，Burt & Adelson (1983) |
| densefuse | 自编码器 | 官方 PyTorch 参考实现（`hli1221/densefuse-pytorch`）的 `densefuse_gray.model`，推理时用 L1-norm 特征融合 |
| ifcnn | CNN | IFCNN-MAX 权重（来自 `Linfeng-Tang/VIF-Benchmark`），conv1 使用 ResNet101 ImageNet 权重 |
| seafusion | 语义引导 CNN | SeAFusion 权重（来自 `Linfeng-Tang/VIF-Benchmark`） |
| cddfuse | Transformer/CNN 混合 | 官方 IVF 权重（`Zhaozixiang1228/MMIF-CDDFuse`，`CDDFuse_IVF.pth`） |
| swinfusion | Transformer | SwinFusion 权重（`Linfeng-Tang/VIF-Benchmark`，`SwinFusion.pth`） |
| tardal | GAN | TarDAL-DT 权重（`JinyuanLiu-CV/TarDAL`；同时备有 VIF-Benchmark 的 `tardal.pt`） |
| ours | 共享编码器 + skip 多尺度融合 | `checkpoints/msrs_skip/best.pth`，L1-norm 融合 |

## 权重路径

默认放在 `data/_baselines/weights/`：

- `densefuse_gray.model`：DenseFuse 参考权重
- `IFCNN-MAX.pth`：IFCNN 权重
- `SeAFusion.pth`：SeAFusion 权重
- `resnet101-63fe2227.pth`：ResNet101 ImageNet 权重（仅取 `conv1.weight`）
- `CDDFuse_IVF.pth`：CDDFuse 红外-可见光融合权重
- `SwinFusion.pth`：SwinFusion 权重
- `tardal.pt` / `tardal-dt.pth`：TarDAL-DT 权重

## 运行

```bash
# 1) 传统方法
python baselines/traditional.py --out_root results/baselines

# 2) 深度方法（可分别运行）
python baselines/run_external.py --method densefuse --out_root results/baselines --threads 4
python baselines/run_external.py --method ifcnn --out_root results/baselines --threads 4
python baselines/run_external.py --method seafusion --out_root results/baselines --threads 4

# 2b) Transformer / GAN 类补充方法
python baselines/run_cddfuse.py --out_root results/baselines --threads 2
python baselines/run_swinfusion.py --samples 00004N,00107D --out_root results/baselines --threads 6
python baselines/run_tardal.py --out_root results/baselines --threads 4

# 3) 统一指标评估（每个目录生成 metrics.csv 与 metrics_summary.csv）
python baselines/evaluate_fusion.py --fused_dir results/baselines/max --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/mean --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/laplacian --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/densefuse --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/ifcnn --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/seafusion --threads 2
python baselines/evaluate_fusion.py --fused_dir results/baselines/tardal --threads 6

# 4) 模型复杂度与 CPU 推理耗时（保存到 results/complexity.csv）
python baselines/complexity.py --threads 6
```

说明：

- 所有方法均保存融合结果的灰度/Y 通道（`uint8` PNG）用于指标计算；
- 输入仅做必要的灰度/归一化处理，不对融合结果做对比度拉伸；
- 各对比方法的训练数据、训练轮数与硬件条件不完全一致，结果用于横向参考；
- DenseFuse 参考实现的 `net.py` 默认只提供 addition 融合，本目录按其论文中的 L1-norm 特征融合公式（按像素对通道求 L1 范数）实现。
- 复杂度脚本中 IFCNN 的参数量只统计实际参与前向的卷积（含从 ResNet101 取得的 conv1），权重 MB 为参数量 × 4 字节。
- CDDFuse、SwinFusion 与 TarDAL 均已完成 361 对推理与统一指标统计，结果见各自的
  `metrics.csv` / `metrics_summary.csv`，汇总为 `results/baselines/transformer_gan_summary.csv`，
  并已加入论文表 8；定性对比见图 12。
- 推理脚本支持 GPU（`--device cuda`）；CPU 端也可运行，其中 SwinFusion 的 361 对全量推理耗时较长。
- CDDFuse 的网络定义依赖 `einops`；SwinFusion 的本地兼容层已替代 `timm` 小工具，无需额外安装 `timm`。
