"""
Step 2: 三种天气图像合成
  - 晴天: 图像增强算法 (HSV扰动 + 对比度/亮度调整 + 轻微锐化)
  - 雾天: 大气散射模型  I(x) = J(x)*t(x) + A*(1-t(x))
  - 雨天: 物理雨纹渲染 (随机雨条纹 + 运动模糊 + 积水反光)

输出目录结构:
  E:/run/dataset/
    images/
      train/  (晴天+雾天+雨天图像混合)
      val/
    labels/
      train/  (step1 已生成)
      val/
"""
import os
import cv2
import numpy as np
import random
import shutil
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x

# ===== 路径配置 =====
BASE_DATASET = 'E:/run/relufrank/fs2020-runway-dataset/versions/1'
OUT_BASE     = 'E:/run/dataset'

SPLITS = {
    'train': f'{BASE_DATASET}/1920x1080/1920x1080/train',
    'val':   f'{BASE_DATASET}/1920x1080/1920x1080/test',
}

TARGET_SIZE = (640, 640)  # YOLO 输入尺寸

random.seed(42)
np.random.seed(42)


# ============================================================
# 工具函数
# ============================================================
def letterbox(img, target=(640, 640)):
    """等比例缩放后 letterbox 填充到目标尺寸"""
    h, w = img.shape[:2]
    tw, th = target
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    top  = (th - nh) // 2
    left = (tw - nw) // 2
    canvas[top:top+nh, left:left+nw] = img_r
    return canvas


# ============================================================
# 1. 晴天增强算法
# ============================================================
def augment_clear(img):
    """
    图像增强算法生成晴天数据:
      - HSV 色调/饱和度/亮度随机扰动
      - CLAHE 对比度增强
      - 轻微锐化 (随机)
      - Gamma 校正
    """
    # HSV 扰动
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.uniform(-10, 10), 0, 179)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2),  0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # CLAHE 对比度
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=random.uniform(1.0, 2.5), tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 轻微锐化
    if random.random() < 0.5:
        kernel = np.array([[0, -0.5, 0],
                           [-0.5, 3,  -0.5],
                           [0, -0.5, 0]], dtype=np.float32)
        img = cv2.filter2D(img, -1, kernel)
        img = np.clip(img, 0, 255).astype(np.uint8)

    # Gamma 校正
    gamma = random.uniform(0.85, 1.15)
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                    for i in range(256)], dtype=np.uint8)
    img = cv2.LUT(img, lut)
    return img


# ============================================================
# 2. 雾天合成 —— 大气散射模型
# ============================================================
def synthesize_fog(img, beta=None, A=None):
    """
    大气散射模型:
        I(x) = J(x) * t(x) + A * (1 - t(x))

    参数:
        J(x)  - 原始清晰图像
        t(x)  = exp(-beta * d(x))  透射率
        d(x)  - 场景深度图 (用行坐标透视估计)
        A     - 大气光照强度
        beta  - 大气散射系数 (控制雾浓度)
    """
    h, w = img.shape[:2]

    if beta is None:
        beta = random.uniform(0.4, 2.5)
    if A is None:
        A = random.uniform(180, 255)

    # 深度图: 图像顶部(远处) depth=1, 底部(近处) depth~0
    rows = np.arange(h, dtype=np.float32)
    depth_1d = 1.0 - (rows / h) ** 1.5          # 非线性透视
    depth = np.tile(depth_1d[:, np.newaxis], (1, w))  # (h, w)

    # 透射率
    t = np.exp(-beta * depth).astype(np.float32)      # (h, w)
    t3 = np.stack([t, t, t], axis=2)                  # (h, w, 3)

    # 合成
    J = img.astype(np.float32)
    I = J * t3 + A * (1.0 - t3)
    I = np.clip(I, 0, 255).astype(np.uint8)
    return I


# ============================================================
# 3. 雨天合成 —— 物理雨纹渲染
# ============================================================
def synthesize_rain(img, intensity=None):
    """
    物理雨纹渲染流程:
      1. 降低亮度和饱和度 (雨天光照减弱)
      2. 轻微雾气叠加 fog_alpha=0.10 (雨天能见度下降)
      3. 随机雨滴线段生成: 角度-5°~5°, 长度10~25px
      4. 垂直方向运动模糊核 15×15 (模拟雨滴运动拖影)
      5. 高斯噪点叠加 (模拟雨滴溅射效果)
      6. 水滴折射效果 (镜头水滴局部模糊扭曲)
    """
    h, w = img.shape[:2]

    if intensity is None:
        intensity = random.choice(['light', 'medium', 'heavy'])

    # 雨滴数量随强度变化，其余参数按规范固定
    n_drops = {'light': 300, 'medium': 700, 'heavy': 1500}[intensity]
    alpha   = {'light': 0.30, 'medium': 0.45, 'heavy': 0.60}[intensity]
    bf      = {'light': 0.90, 'medium': 0.80, 'heavy': 0.68}[intensity]

    # Step1: 亮度/饱和度降低
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.75, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * bf,   0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Step2: 轻微雾气叠加 fog_alpha=0.10
    fog_overlay = synthesize_fog(result.copy(), beta=0.15, A=random.uniform(200, 230))
    result = cv2.addWeighted(result, 0.90, fog_overlay, 0.10, 0)

    # Step3: 随机雨滴线段生成 (角度 -5°~5°, 长度 10~25px)
    rain_layer = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(n_drops):
        x1 = random.randint(0, w - 1)
        y1 = random.randint(-20, h - 1)
        length    = random.randint(10, 25)           # 固定 10~25px
        angle_deg = random.uniform(-5, 5)            # 固定 -5°~5°
        angle_rad = np.deg2rad(90 + angle_deg)
        x2 = int(x1 + length * np.cos(angle_rad))
        y2 = int(y1 + length * np.sin(angle_rad))
        brightness = random.randint(180, 255)
        thickness  = random.choice([1, 1, 1, 2])
        cv2.line(rain_layer, (x1, y1), (x2, y2),
                 (brightness, brightness, brightness), thickness, cv2.LINE_AA)

    # Step4: 垂直方向运动模糊核 15×15
    motion_kernel = np.zeros((15, 15), dtype=np.float32)
    motion_kernel[:, 7] = 1.0 / 15          # 第7列（中心列）= 垂直方向
    rain_layer = cv2.filter2D(rain_layer, -1, motion_kernel)

    # 雨条纹 Alpha 合成
    result = cv2.addWeighted(result, 1.0, rain_layer, alpha, 0)
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Step5: 高斯噪点 (模拟雨滴溅射效果)
    noise_sigma = {'light': 8, 'medium': 15, 'heavy': 25}[intensity]
    noise = np.zeros_like(result, dtype=np.float32)
    cv2.randn(noise, mean=0, stddev=noise_sigma)
    result = np.clip(result.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Step6: 水滴折射效果 (随机椭圆区域局部高斯模糊+轻微仿射扭曲)
    n_drops_lens = {'light': 3, 'medium': 6, 'heavy': 12}[intensity]
    for _ in range(n_drops_lens):
        # 随机椭圆中心和大小
        cx = random.randint(w // 6, w * 5 // 6)
        cy = random.randint(h // 6, h * 5 // 6)
        rx = random.randint(8, 25)
        ry = random.randint(5, 15)

        # 创建椭圆 mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

        # 局部区域高斯模糊（模拟水滴折射模糊）
        blurred = cv2.GaussianBlur(result, (9, 9), sigmaX=4)

        # 轻微仿射扭曲（水滴边缘折射偏移）
        shift_x = random.randint(-3, 3)
        shift_y = random.randint(-3, 3)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        shifted = cv2.warpAffine(blurred, M, (w, h))

        # 用 mask 将扭曲区域合成回原图
        mask3 = np.stack([mask, mask, mask], axis=2).astype(np.float32) / 255.0
        result = (result.astype(np.float32) * (1 - mask3) +
                  shifted.astype(np.float32) * mask3)
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


# ============================================================
# 主流程：生成三种天气数据集
# ============================================================
def process_split(split, src_dir):
    files = [f for f in os.listdir(src_dir) if f.lower().endswith('.png')]
    label_src_dir = f'{OUT_BASE}/labels/{split}'

    stats = {'clear': 0, 'fog': 0, 'rain': 0, 'skip': 0}

    for fname in tqdm(files, desc=f'{split}'):
        stem = Path(fname).stem
        label_file = os.path.join(label_src_dir, stem + '.txt')

        # 没有标注的跳过
        if not os.path.exists(label_file):
            stats['skip'] += 1
            continue

        img_path = os.path.join(src_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            stats['skip'] += 1
            continue

        # letterbox 到 640x640
        img = letterbox(img, TARGET_SIZE)

        # 夜间图像(亮度<40)跳过天气合成，直接跳过
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if np.mean(gray) < 35:
            stats['skip'] += 1
            continue

        weather_funcs = {
            'clear': augment_clear,
            'fog':   synthesize_fog,
            'rain':  synthesize_rain,
        }

        for weather, func in weather_funcs.items():
            out_img_dir = os.path.join(OUT_BASE, 'images', split, weather)
            out_lbl_dir = os.path.join(OUT_BASE, 'labels', split, weather)
            os.makedirs(out_img_dir, exist_ok=True)
            os.makedirs(out_lbl_dir, exist_ok=True)

            # 合成图像
            aug_img = func(img.copy())

            # 保存图像
            out_img_path = os.path.join(out_img_dir, fname)
            cv2.imwrite(out_img_path, aug_img)

            # 复制标注 (bbox 不随天气变化)
            out_lbl_path = os.path.join(out_lbl_dir, stem + '.txt')
            shutil.copy2(label_file, out_lbl_path)

            stats[weather] += 1

    print(f'[{split}] 晴天={stats["clear"]} 雾天={stats["fog"]} '
          f'雨天={stats["rain"]} 跳过={stats["skip"]}')
    return stats


if __name__ == '__main__':
    print('=' * 60)
    print('开始三种天气图像合成')
    print('=' * 60)

    for split, src_dir in SPLITS.items():
        if not os.path.isdir(src_dir):
            print(f'[警告] 目录不存在，跳过: {src_dir}')
            continue
        process_split(split, src_dir)

    print()
    print('=' * 60)
    print('完成！输出目录: E:/run/dataset/')
    print('目录结构:')
    print('  dataset/images/train/clear/  <- 晴天训练图')
    print('  dataset/images/train/fog/    <- 雾天训练图')
    print('  dataset/images/train/rain/   <- 雨天训练图')
    print('  dataset/labels/train/clear/  <- 对应标注')
    print('  dataset/labels/train/fog/')
    print('  dataset/labels/train/rain/')
    print('  (val 同结构)')
    print('=' * 60)
