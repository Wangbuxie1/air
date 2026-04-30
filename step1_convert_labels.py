"""
Step 1: 将 lines JSON 标注转换为 YOLO bbox 格式
标注来源: LEDG(左边缘线) + REDG(右边缘线) 两端点 -> 跑道外接矩形 bbox
输出格式: class x_center y_center width height (归一化到0~1)
"""
import os
import json
import re
from pathlib import Path

# ===== 路径配置 =====
BASE    = 'E:/run/relufrank/fs2020-runway-dataset/versions/1'
IMG_W, IMG_H = 640, 360   # lines标注是基于640x360尺寸
CLASS_ID = 0              # runway 只有一类

SPLITS = {
    'train': {
        'json':    f'{BASE}/labels/labels/lines/train_labels_640x360.json',
        'img_dir': f'{BASE}/1920x1080/1920x1080/train',
        'out_dir': 'E:/run/dataset/labels/train',
    },
    'test': {
        'json':    f'{BASE}/labels/labels/lines/test_labels_640x360.json',
        'img_dir': f'{BASE}/1920x1080/1920x1080/test',
        'out_dir': 'E:/run/dataset/labels/val',
    },
}


def lines_to_bbox(shapes):
    """
    从一张图的所有标注线段中提取跑道 bbox。
    优先用 LEDG + REDG 两条边缘线的所有端点求外接矩形。
    若两者均不存在则用全部标注点。
    返回 (x_min, y_min, x_max, y_max) 或 None
    """
    edge_labels = {'LEDG', 'REDG'}
    points = []
    edge_points = []
    for shape in shapes:
        for pt in shape['points']:
            x, y = float(pt[0]), float(pt[1])
            points.append((x, y))
            if shape['label'] in edge_labels:
                edge_points.append((x, y))

    use_pts = edge_points if len(edge_points) >= 2 else points
    if not use_pts:
        return None

    xs = [p[0] for p in use_pts]
    ys = [p[1] for p in use_pts]
    x_min, x_max = max(0, min(xs)), min(IMG_W, max(xs))
    y_min, y_max = max(0, min(ys)), min(IMG_H, max(ys))

    if x_max <= x_min or y_max <= y_min:
        return None
    return x_min, y_min, x_max, y_max


def bbox_to_yolo(x_min, y_min, x_max, y_max):
    x_c = (x_min + x_max) / 2 / IMG_W
    y_c = (y_min + y_max) / 2 / IMG_H
    w   = (x_max - x_min) / IMG_W
    h   = (y_max - y_min) / IMG_H
    return x_c, y_c, w, h


skipped = 0
converted = 0

for split, cfg in SPLITS.items():
    os.makedirs(cfg['out_dir'], exist_ok=True)
    with open(cfg['json'], 'r', encoding='utf-8') as f:
        data = json.load(f)

    for fname, shapes in data.items():
        label_name = Path(fname).stem + '.txt'
        out_path   = os.path.join(cfg['out_dir'], label_name)

        if not shapes:
            skipped += 1
            continue

        bbox = lines_to_bbox(shapes)
        if bbox is None:
            skipped += 1
            continue

        x_c, y_c, w, h = bbox_to_yolo(*bbox)
        with open(out_path, 'w') as f:
            f.write(f'{CLASS_ID} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n')
        converted += 1

    print(f'[{split}] 转换完成: {converted} 张, 跳过(无标注): {skipped} 张')
    converted = skipped = 0

print('\n标注转换完成，输出目录: E:/run/dataset/labels/')

























