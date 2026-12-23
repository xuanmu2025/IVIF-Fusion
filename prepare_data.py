# -*- coding: utf-8 -*-
"""把 MSRS 数据集压缩包整理成训练/测试可直接使用的目录结构。

示例（使用你桌面上的压缩包）：
    python prepare_data.py --zip "/path/to/MSRS-main.zip" --out data/MSRS

整理后的结构：
    data/MSRS/
    ├── train/ir/*.png
    ├── train/vi/*.png
    ├── train/Segmentation_labels/*.png   （--no_labels 可跳过）
    ├── test/ir/*.png
    ├── test/vi/*.png
    ├── test/Segmentation_labels/*.png
    └── detection/{ir,vi,labels}          （--no_detection 可跳过）

脚本会自动识别压缩包内的根目录（如 MSRS-main/），只提取数据集文件，
跳过 README.md、visualize.py、__MACOSX 等非数据内容；已存在且大小相同的文件会跳过。
完成后会用 dataset.build_pairs 校验红外/可见光是否逐一配对、数量是否正确。
"""
import argparse
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from dataset import build_pairs

REQUIRED_MARKERS = ('train/ir/', 'train/vi/', 'test/ir/', 'test/vi/')
KEEP_TOPS = ('train', 'test', 'detection')
SKIP_NAMES = {'thumbs.db', 'desktop.ini'}


def _norm(name):
    return name.replace('\\', '/')


def _find_roots(names):
    """找出包含完整 train/test 图像目录的压缩包内根前缀，例如 'MSRS-main/'。"""
    roots = set()
    for name in names:
        path = _norm(name)
        if path.endswith('/'):
            continue
        for marker in REQUIRED_MARKERS:
            idx = path.find(marker)
            if idx != -1:
                roots.add(path[:idx])
    good = []
    for root in roots:
        if all(any(_norm(n).startswith(root + marker) for n in names)
               for marker in REQUIRED_MARKERS):
            good.append(root)
    # 嵌套打包时可能出现多个根，取最短（最外层）的一个
    return sorted(good, key=len)


def _safe_rel(name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        return None
    return rel


def main():
    parser = argparse.ArgumentParser(description="整理 MSRS 数据集压缩包到工作区")
    parser.add_argument('--zip', required=True, help='MSRS-main.zip 路径')
    parser.add_argument('--out', default='data/MSRS', help='输出目录（默认 data/MSRS）')
    parser.add_argument('--force', action='store_true', help='输出目录已存在时先清空再整理')
    parser.add_argument('--no_labels', action='store_true', help='不提取 Segmentation_labels')
    parser.add_argument('--no_detection', action='store_true', help='不提取 detection 子集')
    args = parser.parse_args()

    zip_path = Path(args.zip).expanduser().resolve()
    if not zip_path.is_file():
        raise SystemExit(f"压缩包不存在: {zip_path}")

    out = Path(args.out).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if out == out.parent or out == cwd or out in cwd.parents:
        raise SystemExit(f"输出目录不安全: {out}（不能是工作区根目录或其上级目录）")

    if out.exists():
        if args.force:
            print(f"清空已有输出目录: {out}")
            shutil.rmtree(out)
        else:
            print(f"输出目录已存在，将增量补全/跳过相同文件: {out}")
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        roots = _find_roots(names)
        if not roots:
            raise SystemExit(
                "压缩包中找不到 train/ir、train/vi、test/ir、test/vi，"
                "请确认这是 MSRS 数据集压缩包。"
            )
        if len(roots) > 1:
            print(f"发现多个候选根目录 {roots}，使用 {roots[0]!r}")
        root = roots[0]

        extracted = 0
        skipped_same = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            path = _norm(info.filename)
            if not path.startswith(root):
                continue
            rel = _safe_rel(path[len(root):])
            if rel is None or rel.parts[0] not in KEEP_TOPS:
                continue
            if rel.parts[0] == 'train' and len(rel.parts) > 1 and rel.parts[1].startswith('.'):
                continue
            if '__MACOSX' in rel.parts or rel.name.lower() in SKIP_NAMES:
                continue
            if args.no_labels and rel.parts[0] in ('train', 'test') and len(rel.parts) > 1 \
                    and rel.parts[1] == 'Segmentation_labels':
                continue
            if args.no_detection and rel.parts[0] == 'detection':
                continue

            target = out.joinpath(*rel.parts)
            if target.is_file() and target.stat().st_size == info.file_size:
                skipped_same += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    print(f"提取完成: 写入 {extracted} 个文件，跳过已存在 {skipped_same} 个文件")

    # 校验成对数据
    for split in ('train', 'test'):
        ir_dir = out / split / 'ir'
        vis_dir = out / split / 'vi'
        pairs = build_pairs(ir_dir, vis_dir)
        print(f"[{split}] 红外/可见光配对成功: {len(pairs)} 对")

    for split in ('train', 'test'):
        label_dir = out / split / 'Segmentation_labels'
        if label_dir.is_dir() and not args.no_labels:
            n = sum(1 for p in label_dir.iterdir() if p.is_file())
            print(f"[{split}] Segmentation_labels: {n} 个文件")
    detection_dir = out / 'detection'
    if detection_dir.is_dir() and not args.no_detection:
        for sub in ('ir', 'vi', 'labels'):
            d = detection_dir / sub
            if d.is_dir():
                n = sum(1 for p in d.iterdir() if p.is_file())
                print(f"[detection/{sub}] {n} 个文件")

    print(f"\n数据集已整理到: {out}")
    print("训练示例:")
    print(f"  python train.py --ir_dir {out / 'train' / 'ir'} "
          f"--vis_dir {out / 'train' / 'vi'} --save_dir checkpoints/msrs")


if __name__ == '__main__':
    main()
