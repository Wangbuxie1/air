"""
实验组4: YOLOv11n + Transformer 增强（C2PSA叠加）
改进点:
  - 在 Backbone 末尾额外添加 1 层 C2PSA（Transformer 风格注意力）
  - 与实验组1/2/2.5/3保持同训练策略，便于公平对比
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def main():
    print('=' * 60)
    print('实验组4: YOLO + Transformer（C2PSA增强）')
    print('=' * 60)

    # 使用自定义结构
    model = YOLO(str(ROOT / 'configs' / 'yolo11n_transformer.yaml'))
    model.info()

    # 训练
    model.train(
        data='E:/run/dataset/runway.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='E:/run/runs',
        name='exp4_transformer',

        # 与基准一致的优化与增强策略
        optimizer='AdamW',
        lr0=0.001,
        warmup_epochs=3,

        mosaic=0.5,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        flipud=0.0,
        degrees=10.0,

        patience=20,
        workers=4,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        seed=42,
    )

    print('\n' + '=' * 60)
    print('实验组4 训练完成')
    print('结果目录: E:/run/runs/exp4_transformer')
    print('最佳权重: E:/run/runs/exp4_transformer/weights/best.pt')
    print('=' * 60)

    # 验证
    best_model = YOLO('E:/run/runs/exp4_transformer/weights/best.pt')
    metrics = best_model.val(
        data='E:/run/dataset/runway.yaml',
        imgsz=640,
        batch=16,
        device=0,
        verbose=True,
    )

    print('\n[实验组4 Transformer 验证结果]')
    print(f'  mAP50:    {metrics.box.map50:.4f}')
    print(f'  mAP50-95: {metrics.box.map:.4f}')
    print(f'  Precision:{metrics.box.mp:.4f}')
    print(f'  Recall:   {metrics.box.mr:.4f}')

    # 与基准对比
    baseline_map50 = 0.9365
    improvement = (metrics.box.map50 - baseline_map50) * 100
    print('\n[消融实验对比]')
    print(f'  实验组1 基准:      mAP50 = {baseline_map50 * 100:.2f}%')
    print(f'  实验组4 Transformer: mAP50 = {metrics.box.map50 * 100:.2f}%')
    print(f'  提升:               {improvement:+.2f}%')


if __name__ == '__main__':
    main()





