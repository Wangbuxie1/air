"""
实验组1: YOLOv11n 基准模型训练
消融实验基线 - 不含任何改进模块
预期 mAP50 约 83%
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def main():
    # 加载官方预训练权重
    model = YOLO(str(ROOT / 'model' / 'yolo11n.pt'))

    # 开始训练
    results = model.train(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        epochs  = 100,
        imgsz   = 640,
        batch   = 16,
        device  = 0,
        project = 'E:/run/runs',
        name    = 'exp1_baseline',

        # 优化器
        optimizer     = 'AdamW',
        lr0           = 0.001,
        warmup_epochs = 3,

        # 数据增强 (对应架构设计)
        mosaic  = 0.5,
        mixup   = 0.0,
        hsv_h   = 0.015,
        hsv_s   = 0.7,
        hsv_v   = 0.4,
        fliplr  = 0.5,
        flipud  = 0.0,
        degrees = 10.0,

        # 训练策略
        patience = 20,
        workers  = 4,
        exist_ok = True,
    )

    print('\n' + '=' * 60)
    print('实验组1 基准训练完成')
    print(f'结果保存路径: E:/run/runs/exp1_baseline')
    print(f'最佳权重:     E:/run/runs/exp1_baseline/weights/best.pt')
    print('=' * 60)

    # 验证最佳模型
    best_model = YOLO(str(ROOT / 'runs' / 'exp1_baseline' / 'weights' / 'best.pt'))
    metrics = best_model.val(
        data   = 'E:/run/dataset/runway.yaml',
        imgsz  = 640,
        device = 0,
    )

    print('\n[基准模型验证结果]')
    print(f'  mAP50:    {metrics.box.map50:.4f}')
    print(f'  mAP50-95: {metrics.box.map:.4f}')
    print(f'  Precision:{metrics.box.mp:.4f}')
    print(f'  Recall:   {metrics.box.mr:.4f}')


if __name__ == '__main__':
    main()
