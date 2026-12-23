# IVIF：红外-可见光图像融合（自编码器基线）

这是一个可直接训练、推理并计算客观指标的红外-可见光图像融合最小工程。
网络是 DenseFuse 风格的自编码器：红外与可见光共享编码器，在特征空间按
`l1`（软 L1 加权）/`max`（绝对值取大）/`add`（平均）融合，再由解码器生成融合图。

## 项目结构

| 文件 | 作用 |
|---|---|
| [main.py](main.py) | 前向传播自检（不需要真实图片） |
| [model.py](model.py) | 编码器/解码器/`AutoEncoderFusion` 与融合策略 |
| [dataset.py](dataset.py) | 成对 IR/VIS 数据读取、随机裁剪、翻转、文件名自动配对 |
| [losses.py](losses.py) | SSIM 与重建损失（MSE + 0.5×(1-SSIM)） |
| [metrics.py](metrics.py) | EN/SD/SF/MI/SCD/SSIM/Qabf/VIF 指标 |
| [train.py](train.py) | 训练脚本（保存 `best.pth` / `last.pth`，支持断点续训） |
| [test.py](test.py) | 融合测试、彩色融合输出、指标 CSV |
| [prepare_data.py](prepare_data.py) | 把 `MSRS-main.zip` 自动整理成 `data/MSRS` 并校验配对 |
| [make_dummy_data.py](make_dummy_data.py) | 生成合成成对图像，用于流程自检 |
| [utils.py](utils.py) | 随机种子、设备选择、兼容版检查点加载 |
| [docs/](docs/) | 论文初稿（docx / pdf）、插图与论文生成脚本 |
| [baselines/](baselines/) | 对比实验：传统方法、DenseFuse、IFCNN、SeAFusion，以及 CDDFuse/SwinFusion/TarDAL 的推理与评估脚本 |

## 1. 环境

```bash
pip install -r requirements.txt
```

依赖为 `torch`、`numpy`、`Pillow` 与 `einops`（CDDFuse 对比方法需要）。仅有 CPU 也能运行；如要使用 GPU，请按
[pytorch.org](https://pytorch.org/get-started/locally/) 安装与显卡驱动匹配的 CUDA 版 PyTorch。
若启动时提示 `CUDA initialization ... driver ... too old`，说明当前 CUDA 驱动过旧，
脚本会自动退回 CPU。

## 2. 数据准备

数据按“红外目录 + 可见光目录”提供，文件名成对即可，例如：

```
data/MSRS/
├── train/ir/*.png
├── train/vi/*.png
├── test/ir/*.png
└── test/vi/*.png
```

配对规则（见 `dataset.build_pairs`）：

- 先按文件名（不含扩展名）配对；
- 自动忽略模态前后缀，如 `01_IR.png ↔ 01_VIS.png`、`IR_01.png ↔ VIS_01.png`、`00001.png ↔ 00001.png`；
- 支持的后缀/前缀：`ir`/`IR`、`infrared`、`thermal`、`lwir`、`vis`、`visible`、`vi`；
- 有文件无法配对时会报错并列出未匹配的文件名，清理或重命名后重试；
- 红外与可见光尺寸不一致时，可见光会被缩放到红外尺寸；建议直接使用已配准的数据集。

`dataset.py` 统一把可见光转灰度（PIL `L` 模式，即 Y 通道）送入网络，训练前归一化到 `[0,1]`。

### 用压缩包一键整理 MSRS

拿到 MSRS 的压缩包（例如桌面上的 `MSRS-main.zip`）后，直接运行：

```bash
python prepare_data.py --zip "/path/to/MSRS-main.zip" --out data/MSRS
```

- 自动识别包内根目录（如 `MSRS-main/`），只提取 `train/`、`test/`、`detection/`，跳过 README、`visualize.py`、`__MACOSX`；
- 输出目录已有内容时增量补全（相同文件跳过）；加 `--force` 会先清空 `data/MSRS` 再整理；
- `--no_labels` / `--no_detection` 可跳过分割标注 / 检测子集；
- 结束后自动校验 `train` 与 `test` 的红外/可见光配对，MSRS 应分别为 1083 对与 361 对；
- 整理结果：`data/MSRS/train/{ir,vi,Segmentation_labels}`、`data/MSRS/test/{ir,vi,Segmentation_labels}`、`data/MSRS/detection/{ir,vi,labels}`。

> 当前工作区已经整理好：`data/MSRS`（train 1083 对、test 361 对）以及用于泛化测试的
> `data/RoadScene`（221 对，红外取 `cropinfrared`，可见光取与红外同尺寸的 `crop_LR_visible`）。

### 推荐数据集

| 数据集 | 规模 | 特点 | 获取 |
|---|---|---|---|
| **MSRS** | 1083 训练 + 361 测试 | 道路场景、昼夜，640×480，已配准 | [Linfeng-Tang/MSRS](https://github.com/Linfeng-Tang/MSRS) |
| **M3FD** | 4200 对（另有 300 对独立场景） | 多场景多目标，日/夜 | [TarDAL (M3FD)](https://github.com/JinyuanLiu-CV/TarDAL) |
| **RoadScene** | 221 对 | 道路/车辆/行人，已配准 | [hanna-xu/RoadScene](https://github.com/hanna-xu/RoadScene) |
| **TNO** | 约 261 对 | 经典夜间基准，适合做测试 | [TNO (figshare)](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) |
| **FMB** | 1500 对（1220/280） | 全天时、恶劣天气，带语义标注 | [JinyuanLiu-CV/SegMiF (FMB)](https://github.com/JinyuanLiu-CV/SegMiF) |
| **LLVIP** | 15,488 对 | 低照度行人监控 | [bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP) |

**推荐搭配**：用 MSRS 的 `train/` 训练，`test/` 以及 TNO、RoadScene 做测试与泛化评估。

## 3. 快速自检（不下载数据）

```bash
python main.py                    # 只检查网络前向/重建/任意尺寸
python make_dummy_data.py         # 生成 data/dummy 合成数据（仅用于流程检查）

python train.py --ir_dir data/dummy/train/ir --vis_dir data/dummy/train/vi \
    --val_ir_dir data/dummy/test/ir --val_vis_dir data/dummy/test/vi \
    --save_dir checkpoints/smoke --epochs 2 --batch_size 2 --patch_size 64 --workers 0

python test.py --checkpoint checkpoints/smoke/best.pth \
    --ir_dir data/dummy/test/ir --vis_dir data/dummy/test/vi \
    --save_dir results/smoke --color --workers 0
```

> 合成数据只用于确认流程通路，不代表真实融合效果。

## 4. 训练

以 MSRS 为例：

```bash
python train.py \
    --ir_dir data/MSRS/train/ir --vis_dir data/MSRS/train/vi \
    --val_ir_dir data/MSRS/test/ir --val_vis_dir data/MSRS/test/vi \
    --save_dir checkpoints/msrs \
    --epochs 50 --batch_size 8 --patch_size 256 --lr 1e-4 \
    --fusion l1 --norm bn --workers 4
```

- 不提供 `--val_ir_dir/--val_vis_dir` 时，会按 `--val_ratio`（默认 0.1）从训练集随机划分验证集；
- 训练目标是重建损失，分别重建红外与可见光：`MSE + 0.5×(1-SSIM)`，权重可用 `--mse_weight` / `--ssim_weight` 调整；
- `--batch_size 8` 可根据显存调整；使用 `--norm bn` 时训练 batch 不能为 1（可改用 `--norm gn`）；
- 每个 epoch 保存 `last.pth`，验证损失下降时保存 `best.pth`；`--resume checkpoints/msrs/last.pth` 可续训；
- 融合策略 `--fusion l1|max|add` 只影响推理，训练完成后也可以在测试时用 `test.py --fusion ...` 切换；
- 结构 `--arch` 默认 `skip`（多尺度跳跃连接，推荐）；`--arch plain` 是基础自编码器，用于复现旧检查点。

### CPU 训练提速选项

没有可用 GPU 时，默认整图验证每个 epoch 可能要花几十秒到一分钟，可加以下参数：

| 参数 | 作用 |
|---|---|
| `--preload` | 启动时把图像读入内存，后续从内存取图；MSRS 全量约占 0.7 GB 内存 |
| `--val_crop 256` | 验证集中心裁剪到 256×256，只用于挑选检查点，不改变训练与最终测试 |
| `--val_every 3` | 每 3 个 epoch 验证一次（最后一个 epoch 必验证） |
| `--threads 12` | 手动指定 CPU 线程数（默认约等于物理核心数） |
| `--workers 0` | Windows 下若 DataLoader 多进程报权限/启动错误，用 0 |

本机 GPU 驱动过旧（`nvidia-smi` 显示 CUDA 11.1，而当前 torch 是 CUDA 12.4 版本），
因此当前训练默认走 CPU；更新显卡驱动并安装匹配的 PyTorch 后可用 `--device auto` 自动使用 GPU。

## 5. 测试与指标

```bash
python test.py \
    --checkpoint checkpoints/msrs/best.pth \
    --ir_dir data/MSRS/test/ir --vis_dir data/MSRS/test/vi \
    --save_dir results/msrs --color --workers 0
```

输出：

- `results/msrs/<name>.png`：融合灰度图；
- `results/msrs/<name>_color.png`：彩色融合图（`--color`），融合结果作为 Y，Cb/Cr 直接取自可见光原图（YCbCr 重组为 RGB）；
- `results/msrs/metrics.csv`：每对图像的指标；
- `results/msrs/metrics_summary.csv`：指标均值。

常用参数：`--fusion max`（覆盖检查点配置）、`--no_metrics`（跳过指标，导出更快）、`--limit N`（只处理前 N 对）。

RoadScene 泛化测试：

```bash
python test.py --checkpoint checkpoints/msrs_skip/best.pth \
    --ir_dir data/RoadScene/ir --vis_dir data/RoadScene/vi \
    --save_dir results/roadscene_skip --color --workers 0
```

### 指标口径（均为越大越好）

| 指标 | 含义 | 实现口径 |
|---|---|---|
| EN | 信息熵 | 0-255 直方图，单位 bit |
| SD | 标准差 | 0-255 尺度 |
| SF | 空间频率 | 0-255 尺度 |
| MI | 互信息 | `MI(F,IR) + MI(F,VIS)` |
| SCD | 相关系数差 | `corr(IR−F, IR) + corr(VIS−F, VIS)` |
| SSIM | 结构相似度 | `0.5×(SSIM(F,IR)+SSIM(F,VIS))` |
| Qabf | 边缘信息保持度 | Xydeas & Petrović 公式，`0.5×(Qabf(F,IR)+Qabf(F,VIS))` |
| VIF | 视觉信息保真度 | VIFP（0-255 尺度，sigma_nsq=2），`VIFP(IR,F)+VIFP(VIS,F)` |

注意：不同论文/Matlab toolbox 对 MI、VIF 求和还是取平均、SSIM/Qabf 的方向可能不同，
本实现采用 IVIF 领域常见约定，做表格对比时请统一口径。若需与某个公开 Matlab 工具
（如 [Evaluation-for-Image-Fusion](https://github.com/Linfeng-Tang/Evaluation-for-Image-Fusion)）
严格对齐，请以该工具的数值为准。

## 6. 当前实验结果

本机只有旧 NVIDIA 驱动（CUDA 11.1，无法被当前 CUDA 12.4 版 PyTorch 使用），
因此以下结果均为 CPU 训练：`batch_size=8, patch_size=128, lr=1e-4, 20 epochs,
val_ratio=0.1, --preload --val_crop 256`；`fusion=l1`，在 MSRS 上未使用测试集训练。

| 模型 | 测试集 | EN | SD | SF | MI | SCD | SSIM | Qabf | VIF |
|---|---|---|---|---|---|---|---|---|---|
| `plain`（基础自编码器） | MSRS test（361 对） | 5.675 | 34.37 | 4.67 | 1.670 | 0.8353 | 0.6597 | 0.1086 | 0.2650 |
| `skip`（多尺度跳跃连接） | MSRS test（361 对） | 5.874 | 30.48 | 9.02 | 1.993 | 1.0201 | 0.7121 | 0.3545 | 0.5302 |
| `skip`（多尺度跳跃连接） | RoadScene（221 对） | 6.763 | 30.57 | 9.52 | 2.870 | 1.4799 | 0.7147 | 0.4178 | 0.5185 |

- 相比 `plain`，`skip` 在 SF/Qabf/VIF 上提升明显，融合结果细节更清晰；`plain` 的重建偏平滑。
- 结果位置：`results/msrs`（plain）、`results/msrs_skip`、`results/roadscene_skip`；
  检查点：`checkpoints/msrs/best.pth`、`checkpoints/msrs_skip/best.pth`。
- 当前只是轻量基线：继续用 GPU 训练更多 epoch、增大 `patch_size`（如 256）、
  或加入融合/梯度/显著性损失，指标还有提升空间。

### 融合策略消融（同一 skip 检查点，仅推理阶段改变策略，MSRS test 361 对）

| 策略 | EN | SD | SF | MI | SCD | SSIM | Qabf | VIF |
|---|---|---|---|---|---|---|---|---|
| L1-norm | 5.874 | 30.48 | 9.02 | 1.993 | 1.0201 | 0.7121 | 0.3545 | 0.5302 |
| max | 5.907 | 31.48 | 9.27 | 2.006 | 0.9519 | 0.7113 | 0.3697 | 0.5423 |
| add | 5.550 | 19.21 | 4.91 | 1.941 | 1.3814 | 0.7180 | 0.2008 | 0.5028 |

`max` 在 EN/SD/SF/MI/Qabf/VIF 上略高于 L1-norm 但 SCD 较低；`add` 的对比度、细节与边缘保持明显下降。
结果目录：`results/msrs_skip`（L1-norm）、`results/msrs_skip_max`、`results/msrs_skip_add`。

### 与现有方法的对比（MSRS test 361 对，统一指标脚本重新计算）

对比方法包括像素级取大、平均、Laplacian 金字塔、DenseFuse（L1-norm）、IFCNN-MAX 和 SeAFusion。
实现、权重来源与运行方式见 [baselines/README.md](baselines/README.md)。

| 方法 | 类型 | EN | SD | SF | MI | SCD | SSIM | Qabf | VIF |
|---|---|---|---|---|---|---|---|---|---|
| max | 像素级 | 6.624 | 42.28 | 10.99 | 6.527 | 0.3802 | 0.7086 | 0.6040 | 1.0436 |
| mean | 像素级 | 5.779 | 23.58 | 6.03 | 2.674 | 1.2518 | 0.7350 | 0.3548 | 0.6930 |
| Laplacian | 金字塔 | 6.315 | 31.79 | 11.56 | 1.915 | 0.8481 | 0.6912 | 0.5741 | 0.8764 |
| DenseFuse | 自编码器 | 6.471 | 38.34 | 9.66 | 3.877 | 0.7595 | 0.7326 | 0.5560 | 0.8976 |
| IFCNN | CNN | 5.990 | 31.07 | 12.57 | 1.879 | 0.9119 | 0.7050 | 0.5053 | 0.6551 |
| SeAFusion | 语义引导 | 6.651 | 41.80 | 11.09 | 4.027 | 0.4329 | 0.7074 | 0.5913 | 0.9650 |
| 本文（plain） | 自编码器 | 5.675 | 34.37 | 4.67 | 1.670 | 0.8353 | 0.6597 | 0.1086 | 0.2650 |
| 本文（skip+L1） | 自编码器 | 5.874 | 30.48 | 9.02 | 1.993 | 1.0201 | 0.7121 | 0.3545 | 0.5302 |

说明：各对比方法的训练数据与训练预算与本文不同，结果仅作横向参考。本文轻量模型在 Qabf、VIF 等指标上仍有明显差距。
复现命令:

```bash
python baselines/traditional.py --out_root results/baselines
python baselines/run_external.py --method densefuse --out_root results/baselines --threads 4
python baselines/run_external.py --method ifcnn --out_root results/baselines --threads 4
python baselines/run_external.py --method seafusion --out_root results/baselines --threads 4
python baselines/evaluate_fusion.py --fused_dir results/baselines/densefuse --threads 2
```

### 模型轻量性（640×480 单对，CPU 6 线程，float32，仅前向）

| 方法 | 参数量 (M) | 权重 (MB) | 单对 FLOPs (G) | CPU 推理 (ms/对) |
|---|---|---|---|---|
| Ours (plain) | 0.158 | 0.63 | 8.98 | 92 |
| Ours (skip) | 0.186 | 0.74 | 12.65 | 170 |
| DenseFuse | 0.074 | 0.30 | 54.06 | 428 |
| IFCNN | 0.084 | 0.33 | 79.63 | 475 |
| SeAFusion | 0.167 | 0.67 | 101.99 | 1008 |

本文 skip 模型约 0.186M 参数、0.74MB 权重，CPU 单对推理约 0.17s；在参数量与对比方法同处亚百万级的同时，FLOPs 与推理
耗时明显更低。统计脚本：`baselines/complexity.py`，结果见 `results/complexity.csv`（耗时随 CPU 环境略有波动）。

### Transformer/GAN 类方法对比（MSRS test 361 对）

已补充 CDDFuse（Transformer/CNN 双分支）、SwinFusion（Transformer）与 TarDAL（GAN）在 MSRS 测试集上的
全量融合结果和指标，三者均已加入论文表 8；论文中对应定性图 12，图片文件为
[fig12_transformer_gan.png](docs/figures/fig12_transformer_gan.png)。
三者均使用公开预训练权重，结果与指标文件位于 `results/baselines/{cddfuse,swinfusion,tardal}/`。

- `results/baselines/tardal/metrics.csv`、`results/baselines/cddfuse/metrics.csv`、
  `results/baselines/swinfusion/metrics.csv` 及各自的 `metrics_summary.csv` 均已完成 **361 对**全量统计；
- 三种方法的汇总表见 `results/baselines/transformer_gan_summary.csv`；
- 复现命令与权重路径见 [baselines/README.md](baselines/README.md)。

## 7. 模型说明

- 两种结构由 `arch` 控制（检查点里保存该配置，`test.py` 自动按检查点构建）：
  - `skip`（新训练默认）：编码器除 1/8 深度特征外，还保留全分辨率、1/2、1/4 尺度特征；
    解码器为 U-Net 式跳跃连接结构。推理时在每个尺度分别融合两路特征再解码，
    因此细节/边缘保持明显好于基础版（参数约 0.19M）。
  - `plain`：3 次 stride=2 降采样 + 3 次上采样的基础自编码器（约 0.16M 参数），
    第一个检查点 `checkpoints/msrs` 即为此结构，旧检查点可继续加载。
- 编码器通道：`base=16 → 32 → 64 → 64`，总下采样 8 倍；解码器用双线性上采样 + 卷积，
  最后 `sigmoid` 输出 `(0,1)`；
- 融合：`l1` 为软 L1 加权 `w=|f_ir|/(|f_ir|+|f_vis|)`，`max` 为原来的绝对值取大（硬选择，
  梯度只流向被选中的分支），`add` 为平均；当前训练只使用重建损失，融合策略在推理时生效；
- 任意尺寸输入：`model.forward` 会 replicate padding 到 8 的倍数再裁回原尺寸；
- 训练时 IR、VIS 分别调用 `model.reconstruct(x)` 做单模态重建（每次前向只输入一路图像，**不做跨模态特征融合、不生成融合图**）；
  推理时调用 `model(ir, vis)` 才进行跨模态特征融合。
- 论文 3.4 节给出了融合监督损失（强度/梯度/结构项）的扩展设计；当前主实验和代码仍取 α=0，仅使用重建损失，
  未启用融合监督项。

## 8. 常见问题

1. **数据配不上**：报错会列出未匹配文件名，检查 `01_IR.png` 与 `01_VIS.png` 是否只差模态后缀；
   若命名差异较大，可先写个小脚本重命名。
2. **Windows 上 `--workers` 报错**：先用 `--workers 0`；确认脚本入口有 `if __name__ == '__main__'`（已处理）后可设为 4。
3. **BatchNorm 报 `Expected more than 1 value per channel`**：训练 batch=1 不支持 BN，增大 `--batch_size`
   或改用 `--norm gn`。
4. **输出偏灰/对比度低**：本基线只训练重建损失，训练轮数少时解码器输出接近 0.5；建议用默认的
   `--arch skip` 多训练一些 epoch，或尝试在训练中加入融合/显著性/梯度损失。
5. **想直接输出彩色融合图**：测试时加 `--color`（YCbCr 方式）；若要训练端到端原始 RGB 融合，
   需把编码器/解码器通道改为 3 并调整数据读取。

## 9. 后续可扩展方向

- 用 SSIM/梯度/显著性/互信息等损失组合，或引入感知损失提升融合质量；
- 增加注意力/多尺度模块，或在 MSRS 全量上训练后再对 TNO/RoadScene/FMB 做泛化测试；
- 增加与 DenseFuse 等基线的对比实验，统一使用 `metrics.py` 口径或 Matlab 工具评测。

## 10. 开源许可

本仓库的原创代码与文档采用 [MIT 许可](LICENSE)（Copyright (c) 2026 Xu Zhan, Zijun Qu, Sen Luo）。
`baselines/` 中的对比方法实现、第三方预训练权重以及 MSRS / RoadScene 数据集仍归各自原作者所有，
请遵循其原始许可与版权声明（详见 `baselines/README.md` 与数据集官方仓库）。
