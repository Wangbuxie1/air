"""
Step 2b: 原始图片处理（不加天气效果）
将原始图片进行 letterbox 缩放后保存到 val/original 目录
同时复制对应的标签文件

输出目录结构:
  E:/run/dataset/
    images/
      val/
        original/   <- 原始图片（仅letterbox缩放，无天气效果）
    labels/
      val/
        original/   <- 对应标签
"""
import os
import cv2
import numpy as np
import shutil
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x

# ===== 路径配置 =====
BASE_DATASET = 'E:/run/relufrank/fs2020-runway-dataset/versions/1'
OUT_BASE = 'E:/run/dataset'
LABELS_SRC = 'E:/run/dataset/labels/val'  # 标签来源目录

SPLITS = {
    'val': f'{BASE_DATASET}/1920x1080/1920x1080/test',
}

TARGET_SIZE = (640, 640)  # YOLO 输入尺寸


def letterbox(img, target=(640, 640)):
    """等比例缩放后 letterbox 填充到目标尺寸"""
    h, w = img.shape[:2]
    tw, th = target
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    top = (th - nh) // 2
    left = (tw - nw) // 2
    canvas[top:top+nh, left:left+nw] = img_r
    return canvas


def process_original_images(split, src_dir):
    """处理原始图片：只进行letterbox缩放，不添加任何天气效果"""
    files = [f for f in os.listdir(src_dir) if f.lower().endswith('.png')]
    
    stats = {'processed': 0, 'skip': 0}
    
    for fname in tqdm(files, desc=f'{split}_original'):
        stem = Path(fname).stem
        label_src = os.path.join(LABELS_SRC, stem + '.txt')
        
        # 没有标注的跳过
        if not os.path.exists(label_src):
            stats['skip'] += 1
            continue
        
        img_path = os.path.join(src_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            stats['skip'] += 1
            continue
        
        # letterbox 到 640x640（原始图像，不加任何效果）
        img_processed = letterbox(img, TARGET_SIZE)
        
        # 输出目录
        out_img_dir = os.path.join(OUT_BASE, 'images', split, 'original')
        out_lbl_dir = os.path.join(OUT_BASE, 'labels', split, 'original')
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_lbl_dir, exist_ok=True)
        
        # 保存处理后的图像
        out_img_path = os.path.join(out_img_dir, fname)
        cv2.imwrite(out_img_path, img_processed)
        
        # 复制标签文件
        out_lbl_path = os.path.join(out_lbl_dir, stem + '.txt')
        shutil.copy2(label_src, out_lbl_path)
        
        stats['processed'] += 1
    
    print(f'[{split}] 原始图片处理完成: {stats["processed"]} 张, 跳过: {stats["skip"]} 张')
    return stats


def main():
    print('=' * 60)
    print('Step 2b: 原始图片处理（无天气效果）')
    print('=' * 60)
    
    for split, src_dir in SPLITS.items():
        if not os.path.isdir(src_dir):
            print(f'[警告] 目录不存在，跳过: {src_dir}')
            continue
        process_original_images(split, src_dir)
    
    print()
    print('=' * 60)
    print('完成！输出目录:')
    print(f'  {OUT_BASE}/images/val/original/  <- 原始图片（仅letterbox）')
    print(f'  {OUT_BASE}/labels/val/original/  <- 对应标签')
    print('=' * 60)


if __name__ == '__main__':
    main()
