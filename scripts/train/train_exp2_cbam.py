"""
实验组2: YOLOv11n + CBAM 注意力机制
改进点: 在Backbone末尾(C2PSA后)插入CBAM模块
  - ChannelAttention: 增强雾天有效特征通道
  - SpatialAttention: 聚焦跑道边缘关键区域
参数对比: 基准2,590,035 -> +CBAM 2,689,970 (+99,935, +3.9%)
对比基准(实验组1): mAP50 = 93.65%
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def main():
    # 加载带CBAM的自定义配置
    model = YOLO(str(ROOT / 'configs' / 'yolo11n_cbam.yaml'))
    model.info()

    # 开始训练
    results = model.train(
        data    = str(ROOT / 'dataset' / 'runway.yaml'),
        epochs  = 100,
        imgsz   = 640,
        batch   = 16,
        device  = 0,
        project = 'E:/run/runs',
        name    = 'exp2_cbam',

        # 优化器 (与基准保持一致)
        optimizer     = 'AdamW',
        lr0           = 0.001,
        warmup_epochs = 3,

        # 数据增强 (与基准保持一致)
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
        pretrained = True,
    )

    print('\n' + '=' * 60)
    print('实验组2 CBAM训练完成')
    print(f'结果保存路径: E:/run/runs/exp2_cbam')
    print(f'最佳权重:     E:/run/runs/exp2_cbam/weights/best.pt')
    print('=' * 60)

    # 验证最佳模型
    best_model = YOLO(str(ROOT / 'runs' / 'exp2_cbam' / 'weights' / 'best.pt'))
    metrics = best_model.val(
        data   = str(ROOT / 'dataset' / 'runway.yaml'),
        imgsz  = 640,
        device = 0,
    )

    print('\n[实验组2 CBAM验证结果]')
    print(f'  mAP50:    {metrics.box.map50:.4f}')
    print(f'  mAP50-95: {metrics.box.map:.4f}')
    print(f'  Precision:{metrics.box.mp:.4f}')
    print(f'  Recall:   {metrics.box.mr:.4f}')
    print()
    print('[消融实验对比]')
    print(f'  实验组1 基准:  mAP50 = 93.65%')
    print(f'  实验组2 +CBAM: mAP50 = {metrics.box.map50*100:.2f}%')
    print(f'  提升:          {(metrics.box.map50 - 0.9365)*100:+.2f}%')


if __name__ == '__main__':
    main()
