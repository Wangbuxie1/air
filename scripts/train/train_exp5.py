"""
实验组5: YOLOv11n + 真正 SIoU + Neck增强 + 全局/局部特征增强 + 跑道几何约束
改进点:
  - 结构侧: Neck 中在 P4/P3 融合阶段加入额外 C3k2 增强层
  - 特征侧: Backbone 末端追加 C2PSA 做全局增强，P3 浅层加入 CA 做局部增强
  - 损失侧: 当前实验脚本显式注入真实 SIoU bbox loss
  - 任务侧: 通过轻量数据增强约束，贴近跑道长条形几何特征
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'modules' / 'attention'))
sys.path.insert(0, str(ROOT / 'modules' / 'losses'))

from modules.attention.coordinate_attention import CA
from modules.losses.siou_loss import patch_detection_model_with_siou
from ultralytics import YOLO
from ultralytics.nn import tasks as ultralytics_tasks


def register_custom_modules():
    ultralytics_tasks.CA = CA
    print('已注册自定义模块: CA -> CoordinateAttention')


register_custom_modules()
patch_detection_model_with_siou()


def main():
    print('=' * 72)
    print('实验组5: YOLOv11n + 真正 SIoU + Neck增强 + 全局/局部特征增强 + 跑道几何约束')
    print('结构实现: Backbone+C2PSA全局增强, P3+CA局部增强, Neck额外C3k2融合层')
    print('真实 SIoU 注入方式: monkey patch DetectionModel.init_criterion')
    print('=' * 72)

    model = YOLO(str(ROOT / 'configs' / 'yolo11n_trainexp5.yaml')).load(str(ROOT / 'model' / 'yolo11n.pt'))
    model.info()

    model.train(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='E:/run/runs',
        name='trainexp5',

        # 与前序实验保持一致的基础策略
        optimizer='AdamW',
        lr0=0.001,
        warmup_epochs=3,
        patience=20,
        workers=4,
        exist_ok=True,
        pretrained=False,
        verbose=True,
        amp=False,
        seed=42,

        # 面向跑道目标的增强与几何约束
        mosaic=0.3,
        mixup=0.0,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.3,
        fliplr=0.5,
        flipud=0.0,
        degrees=3.0,
        translate=0.05,
        scale=0.15,
        shear=0.0,
        perspective=0.0,

        # 真实 SIoU 已接入 ultralytics，保留常规损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )

    print('\n' + '=' * 72)
    print('实验组5 训练完成')
    print('结果目录: E:/run/runs/trainexp5')
    print('最佳权重: E:/run/runs/trainexp5/weights/best.pt')
    print('=' * 72)

    best_model = YOLO('E:/run/runs/trainexp5/weights/best.pt')
    metrics = best_model.val(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        imgsz=640,
        batch=16,
        device=0,
        verbose=True,
    )

    print('\n[实验组5 验证结果]')
    print(f'  mAP50:    {metrics.box.map50:.4f}')
    print(f'  mAP50-95: {metrics.box.map:.4f}')
    print(f'  Precision:{metrics.box.mp:.4f}')
    print(f'  Recall:   {metrics.box.mr:.4f}')

    baseline_map50 = 0.9365
    improvement = (metrics.box.map50 - baseline_map50) * 100
    print('\n[消融实验对比]')
    print(f'  实验组1 基准:  mAP50 = {baseline_map50 * 100:.2f}%')
    print(f'  实验组5 综合:  mAP50 = {metrics.box.map50 * 100:.2f}%')
    print(f'  提升:          {improvement:+.2f}%')


if __name__ == '__main__':
    main()

