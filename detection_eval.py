# -*- coding: utf-8 -*-
"""MSRS detection subset evaluation with a COCO-pretrained Faster R-CNN detector.

Protocol (fixed, reproducible):
  - Detector: torchvision Faster R-CNN ResNet50-FPN, COCO pretrained weights
    (fasterrcnn_resnet50_fpn_coco-258fb6c6.pth), evaluated on CPU without fine-tuning.
  - Classes: MSRS detection labels use YOLO IDs 0=person, 2=car, which map to
    COCO category IDs 1=person, 3=car in the detector output.
  - Score threshold: 0.05; no NMS override (model default).
  - Metrics: standard COCO AP averaged over IoU thresholds 0.50:0.05:0.95,
    plus AP@IoU=0.50 and AP@IoU=0.75, computed per class and averaged (mAP).

Usage:
    python detection_eval.py --root .
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection.faster_rcnn import fasterrcnn_resnet50_fpn

YOLO_TO_COCO = {0: 1, 2: 3}          # person, car
COCO_TO_NAME = {1: 'person', 3: 'car'}
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
SCORE_THRESH = 0.05


def load_gt(label_path, width, height):
    label_path = Path(label_path)
    boxes, labels = [], []
    if not label_path.is_file():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    for line in label_path.read_text(encoding='utf-8').strip().splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] not in {str(k) for k in YOLO_TO_COCO}:
            continue
        cls = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height
        boxes.append([x1, y1, x2, y2])
        labels.append(YOLO_TO_COCO[cls])
    return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(labels, dtype=np.int64))


def box_iou(boxes, gt_boxes):
    if len(boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(boxes), len(gt_boxes)), dtype=np.float32)
    ix1 = np.maximum(boxes[:, None, 0], gt_boxes[None, :, 0])
    iy1 = np.maximum(boxes[:, None, 1], gt_boxes[None, :, 1])
    ix2 = np.minimum(boxes[:, None, 2], gt_boxes[None, :, 2])
    iy2 = np.minimum(boxes[:, None, 3], gt_boxes[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)[:, None]
    gt_area = np.prod(np.clip(gt_boxes[:, 2:] - gt_boxes[:, :2], 0, None), axis=1)[None, :]
    union = area + gt_area - inter
    return inter / np.maximum(union, 1e-6)


def evaluate_all(records, classes):
    """records: list of (gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores)."""
    results = {}
    for cls in classes:
        cls_records = []
        for gt_b, gt_l, pr_b, pr_l, pr_s in records:
            keep_gt = gt_l == cls
            keep_pr = pr_l == cls
            cls_records.append((gt_b[keep_gt], pr_b[keep_pr], pr_s[keep_pr]))
        n_gt = sum(len(g) for g, _, _ in cls_records)
        if n_gt == 0:
            results[cls] = {'AP50': 0.0, 'AP75': 0.0, 'mAP50_95': 0.0, 'n_gt': 0}
            continue
        # Flatten all detections, sorted by score descending (COCO protocol)
        items = []
        for img_id, (gt_b, pr_b, pr_s) in enumerate(cls_records):
            for score, box in zip(pr_s, pr_b):
                items.append((float(score), img_id, box))
        items.sort(key=lambda x: x[0], reverse=True)
        aps = []
        for thr in IOU_THRESHOLDS:
            matched = [set() for _ in cls_records]
            tp = np.zeros(len(items), dtype=np.float32)
            fp = np.zeros(len(items), dtype=np.float32)
            for i, (_, img_id, box) in enumerate(items):
                gt_b = cls_records[img_id][0]
                if len(gt_b) == 0:
                    fp[i] = 1.0
                    continue
                ious = box_iou(box[None, :], gt_b)[0]
                available = [j for j in range(len(gt_b)) if j not in matched[img_id]]
                if not available:
                    fp[i] = 1.0
                    continue
                best_j = max(available, key=lambda j: ious[j])
                if ious[best_j] >= thr:
                    tp[i] = 1.0
                    matched[img_id].add(best_j)
                else:
                    fp[i] = 1.0
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
            rec = cum_tp / n_gt
            ap = 0.0
            for t in np.linspace(0, 1, 101):
                idx = np.where(rec >= t)[0]
                ap += prec[idx[0]] if len(idx) else 0.0
            aps.append(ap / 101.0)
        results[cls] = {
            'AP50': float(aps[0]),
            'AP75': float(aps[5]),
            'mAP50_95': float(np.mean(aps)),
            'n_gt': int(n_gt),
        }
    results['mean'] = {
        'AP50': float(np.mean([results[c]['AP50'] for c in classes])),
        'AP75': float(np.mean([results[c]['AP75'] for c in classes])),
        'mAP50_95': float(np.mean([results[c]['mAP50_95'] for c in classes])),
        'n_gt': int(sum(results[c]['n_gt'] for c in classes)),
    }
    return results


def detect(model, img_path, device):
    img = Image.open(img_path).convert('RGB')
    arr = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float().div(255.0)
    with torch.no_grad():
        out = model([arr.to(device)])[0]
    boxes = out['boxes'].cpu().numpy()
    labels = out['labels'].cpu().numpy()
    scores = out['scores'].cpu().numpy()
    keep = (scores >= SCORE_THRESH) & np.isin(labels, list(COCO_TO_NAME))
    return boxes[keep], labels[keep], scores[keep], img.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=r'D:\pycharm\IVIF')
    parser.add_argument('--weights', default=None)
    parser.add_argument('--out_dir', default=None)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--methods', default=None,
                        help='Comma-separated source:dir pairs; default auto-discovers.')
    args = parser.parse_args()

    root = Path(args.root)
    det_root = root / 'data/MSRS/detection'
    label_dir = det_root / 'labels'
    weights_path = Path(args.weights or root / 'data/_baselines/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth')
    out_dir = Path(args.out_dir or root / 'results/detection')
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    device = torch.device('cpu')
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    state = torch.load(weights_path, map_location='cpu', weights_only=False)
    model.load_state_dict(state)
    model.eval().to(device)
    print(f'Detector loaded: {weights_path.name}', flush=True)

    ir_files = sorted((det_root / 'ir').glob('*.png'))
    stems = [p.stem for p in ir_files if (label_dir / f'{p.stem}.txt').is_file()
             and (det_root / 'vi' / p.name).is_file()]
    print(f'Evaluation images: {len(stems)}', flush=True)

    if args.methods:
        sources = {}
        for item in args.methods.split(','):
            name, path = item.split(':', 1)
            sources[name.strip()] = Path(path.strip())
    else:
        sources = {
            'IR': det_root / 'ir',
            'VIS': det_root / 'vi',
            'Ours (plain)': root / 'results/detection_fusion/plain',
            'Ours (skip+L1)': root / 'results/detection_fusion/skip',
            'Ours (skip+fusion loss)': root / 'results/detection_fusion/skip_fusion',
            'max': root / 'results/detection_fusion/max',
            'mean': root / 'results/detection_fusion/mean',
            'Laplacian': root / 'results/detection_fusion/laplacian',
            'DenseFuse': root / 'results/detection_fusion/densefuse',
            'SeAFusion': root / 'results/detection_fusion/seafusion',
            'CDDFuse': root / 'results/detection_fusion/cddfuse',
            'SwinFusion': root / 'results/detection_fusion/swinfusion',
            'TarDAL': root / 'results/detection_fusion/tardal',
        }

    classes = list(COCO_TO_NAME)
    all_rows = []
    for name, src in sources.items():
        if not src.is_dir():
            print(f'Skip (missing): {name} -> {src}', flush=True)
            continue
        records = []
        missing = 0
        for stem in stems:
            fp = src / f'{stem}.png'
            if not fp.is_file():
                missing += 1
                continue
            pr_b, pr_l, pr_s, (w, h) = detect(model, fp, device)
            gt_b, gt_l = load_gt(label_dir / f'{stem}.txt', w, h)
            records.append((gt_b, gt_l, pr_b, pr_l, pr_s))
        if not records:
            print(f'Skip (no images): {name}', flush=True)
            continue
        res = evaluate_all(records, classes)
        row = {
            'method': name, 'n_images': len(records), 'n_missing': missing,
            'AP50_person': res[1]['AP50'], 'AP50_car': res[3]['AP50'],
            'mAP50': res['mean']['AP50'], 'AP75': res['mean']['AP75'],
            'mAP50_95': res['mean']['mAP50_95'], 'n_gt': res['mean']['n_gt'],
        }
        all_rows.append(row)
        print(f"{name:26s} | mAP50={row['mAP50']:.4f} | AP75={row['AP75']:.4f} | "
              f"mAP50:95={row['mAP50_95']:.4f} | person={row['AP50_person']:.4f} | "
              f"car={row['AP50_car']:.4f} | imgs={len(records)}", flush=True)

    csv_path = out_dir / 'detection_metrics.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (out_dir / 'detection_metrics.json').write_text(
        json.dumps({'protocol': {
            'detector': 'torchvision fasterrcnn_resnet50_fpn (COCO pretrained)',
            'classes': 'person (YOLO 0 / COCO 1), car (YOLO 2 / COCO 3)',
            'score_threshold': SCORE_THRESH,
            'iou_thresholds': '0.50:0.05:0.95',
            'n_images': len(stems),
        }, 'results': all_rows}, indent=2), encoding='utf-8')
    print(f'Saved: {csv_path}', flush=True)


if __name__ == '__main__':
    main()
