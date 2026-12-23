# Thermal-Target-Preserving Multi-Scale Skip Autoencoder for Infrared and Visible Image Fusion

Reproduction code, evaluation protocol and reported numerical results for the manuscript
*"Thermal-Target-Preserving Multi-Scale Skip Autoencoder for Lightweight Infrared and Visible
Image Fusion"* (prepared for submission to *Infrared Physics & Technology*).

**Authors:** Xu Zhan (first and corresponding author), Zijun Qu, Sen Luo  
**Affiliation:** School of Automation and Information Engineering, Sichuan University of Science
& Engineering, Sichuan Province, China  
**Corresponding author:** zhanxuu@163.com

## 1. Overview

Infrared and visible sensors capture complementary information (emitted thermal radiation
versus reflected-light texture), but no ground-truth fused image exists for supervised
training. This repository implements a lightweight shared encoder–decoder trained only by
single-modality reconstruction (`MSE + 0.5 * (1 - SSIM)`). At inference, features at four
scales (full, 1/2, 1/4, 1/8) are fused independently by L1-norm soft weighting and passed
through a U-Net-style skip decoder, preserving thermal-target edges that a plain 1/8
bottleneck would dilute.

Key reported results on MSRS (361 test pairs):

| Setting | SF | Qabf | VIF | SSIM | mAP50 (detection subset) |
|---|---|---|---|---|---|
| Plain autoencoder | 4.67 | 0.1086 | 0.2650 | 0.6597 | 0.3956 |
| Skip + L1-norm (proposed) | 9.02 | 0.3545 | 0.5302 | 0.7121 | 0.8184 |
| Skip + fusion supervision | 7.63 | 0.3183 | 0.5161 | 0.7231 | 0.8581 |

The proposed model has 0.186M parameters (0.74 MB in float32) and runs at about 0.17 s per
640x480 pair on CPU. For reference, infrared mAP50 is 0.7470 and visible mAP50 is 0.7827 on
the same fixed detector protocol.

## 2. Repository layout

```
.
├── README.md                     # this file (English)
├── README_zh.md                  # Chinese documentation
├── requirements.txt              # Python dependencies
├── model.py                      # shared encoder/decoder, plain and skip architectures
├── losses.py                     # SSIM, reconstruction loss and optional FusionLoss
├── dataset.py                    # paired IR/VIS loading, cropping, augmentation
├── metrics.py                    # EN, SD, SF, MI, SCD, SSIM, Qabf, VIF
├── train.py                      # training and checkpoint selection
├── test.py                       # inference, color fusion and metric CSV
├── detection_eval.py             # downstream object detection evaluation
├── prepare_data.py               # unpack and organize the MSRS archive
├── main.py, make_dummy_data.py, utils.py
├── baselines/                    # traditional/learned comparison implementations and README
└── results/                      # reported numerical results and example figures
    ├── metrics_summary.csv / .json   # manuscript Tables 4-11 in machine-readable form
    ├── complexity.csv                # parameters, FLOPs and CPU runtime
    ├── detection/                    # detection_metrics.csv/.json, seed_stats.json
    └── figures/                      # framework and downstream detection illustrations
```

Large third-party datasets, pretrained comparison weights and model checkpoints are **not**
included; see Sections 3 and 6 for how to obtain them.

## 3. Requirements and datasets

```bash
pip install -r requirements.txt
```

Python 3.8+ with `torch`, `torchvision`, `numpy`, `Pillow` and `einops`. CPU-only execution
is supported; all reported experiments were run on CPU.

Download the public datasets from their original repositories (copyright remains with the
respective publishers):

- **MSRS** (road scenes, 1083 train + 361 test pairs, 640x480, plus a detection subset):
  https://github.com/Linfeng-Tang/MSRS
- **RoadScene** (221 registered pairs, used for cross-scene generalization only):
  https://github.com/hanna-xu/RoadScene

Organize the MSRS archive with:

```bash
python prepare_data.py --zip /path/to/MSRS-main.zip --out data/MSRS
```

Expected layout:

```
data/MSRS/
├── train/ir/*.png
├── train/vi/*.png
├── test/ir/*.png
├── test/vi/*.png
└── detection/{ir,vi,labels}/
```

## 4. Quick smoke test (no dataset needed)

```bash
python main.py
python make_dummy_data.py
python train.py --ir_dir data/dummy/train/ir --vis_dir data/dummy/train/vi \
    --val_ir_dir data/dummy/test/ir --val_vis_dir data/dummy/test/vi \
    --save_dir checkpoints/smoke --epochs 2 --batch_size 2 --patch_size 64 --workers 0
python test.py --checkpoint checkpoints/smoke/best.pth \
    --ir_dir data/dummy/test/ir --vis_dir data/dummy/test/vi \
    --save_dir results/smoke --color --workers 0
```

## 5. Reproducing the reported experiments

Training configuration of the main model (seed 42; 10% of the 1083 MSRS training pairs held
out as validation, giving 975 train / 108 val / 361 test):

```bash
python train.py \
    --ir_dir data/MSRS/train/ir --vis_dir data/MSRS/train/vi \
    --val_ratio 0.1 --val_crop 256 \
    --save_dir checkpoints/msrs_skip \
    --arch skip --fusion l1 --norm bn \
    --epochs 20 --batch_size 8 --patch_size 128 --lr 1e-4 --seed 42
```

Inference and eight no-reference metrics on the 361 MSRS test pairs:

```bash
python test.py --checkpoint checkpoints/msrs_skip/best.pth \
    --ir_dir data/MSRS/test/ir --vis_dir data/MSRS/test/vi \
    --save_dir results/msrs_skip --color --workers 0
```

Switch `--arch plain` for the baseline, omit `--fusion l1` / use `--fusion max` or `--fusion
add` for the fusion-strategy ablation, and add `--fusion_loss` (with `--alpha 0.2 --beta 0.5
--gamma 0.5`) for the fusion-supervised variant. Three-seed stability results use seeds 42,
43 and 44 with the same settings.

Downstream object detection on the official MSRS detection subset (80 pairs, 193 annotated
boxes; fixed COCO-pretrained torchvision Faster R-CNN ResNet-50 FPN, no fine-tuning,
score threshold 0.05, standard COCO AP):

```bash
python detection_eval.py --root . --weights /path/to/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
```

See `baselines/README.md` for comparison-method implementations, weight sources and
evaluation scripts.

## 6. Results and contact

All numerical results reported in Tables 4–11 of the manuscript are provided in
`results/metrics_summary.csv` and `results/metrics_summary.json`; detection metrics are in
`results/detection/detection_metrics.csv`, `detection_metrics.json` and `seed_stats.json`;
complexity measurements are in `results/complexity.csv`.

Code and data are available from the authors upon reasonable request. For questions,
collaboration or licensing, please contact **zhanxuu@163.com**. Please cite the corresponding
manuscript when using this code in academic work.

## 7. License

The original code and documentation in this repository are released under the
[MIT License](LICENSE) (Copyright (c) 2026 Xu Zhan, Zijun Qu, Sen Luo). Comparison-method
implementations in `baselines/`, third-party pretrained weights and the MSRS / RoadScene
datasets remain subject to the copyright and license terms of their respective authors; see
`baselines/README.md` and the official dataset repositories for details.
