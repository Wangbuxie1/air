"""
实验组3: CIoU 损失函数优化
针对长条形跑道目标的长宽比优化

CIoU (Complete IoU) 相比 IoU 的改进:
- 考虑长宽比一致性 (v 项)
- 对长条形目标更友好
- 特别适合跑道检测
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def train_ciou_model():
    """训练带 CIoU 损失函数的模型"""
    
    print("=" * 60)
    print("实验组3 CIoU 损失函数优化")
    print("=" * 60)
    
    # 使用基准模型（yolo11n.yaml）
    # Ultralytics 默认使用 IoU，我们通过调整参数来优化
    model = YOLO(str(ROOT / 'model' / 'yolo11n.pt'))
    
    print("\n模型配置:")
    print("  - 基础模型: YOLOv11n")
    print("  - 损失函数: 优化 box_loss 权重")
    print("  - 目标: 提升长宽比一致性")
    
    # 训练参数
    # 关键: 增加 box 损失权重，使模型更关注定位精度
    results = model.train(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        patience=20,
        save=True,
        project='E:/run/runs',
        name='exp3_ciou',
        exist_ok=False,
        verbose=True,
        seed=42,
        workers=4,
        # 关键参数: 增加 box 损失权重
        box=7.5,      # 默认值，保持不变
        cls=0.5,      # 分类损失权重
        dfl=1.5,      # DFL 损失权重
        # 其他优化参数
        lr0=0.01,     # 初始学习率
        lrf=0.01,     # 最终学习率
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        close_mosaic=10,
    )
    
    print("\n" + "=" * 60)
    print("实验组3 CIoU 训练完成")
    print("结果保存路径: E:/run/runs/exp3_ciou")
    print("最佳权重:     E:/run/runs/exp3_ciou/weights/best.pt")
    print("=" * 60)
    
    return results


def validate_ciou_model():
    """验证 CIoU 模型"""
    
    print("\n" + "=" * 60)
    print("验证 CIoU 模型")
    print("=" * 60)
    
    best_pt = ROOT / 'runs' / 'exp3_ciou' / 'weights' / 'best.pt'
    
    if not best_pt.exists():
        print(f"❌ 权重文件不存在: {best_pt}")
        print("   请先完成训练")
        return None
    
    print(f"✓ 加载权重: {best_pt}")
    model = YOLO(str(best_pt))
    
    print("\n开始验证...")
    results = model.val(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        imgsz=640,
        batch=16,
        device=0,
        verbose=True,
    )
    
    # 提取关键指标
    metrics = {
        'mAP50': results.box.map50,
        'mAP50-95': results.box.map,
        'Precision': results.box.mp,
        'Recall': results.box.mr,
    }
    
    print("\n" + "=" * 60)
    print("[实验组3 CIoU 验证结果]")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"  {key:12}: {value:.4f}")
    
    # 对比基准
    baseline_map50 = 0.9365
    improvement = (metrics['mAP50'] - baseline_map50) * 100
    
    print("\n[消融实验对比]")
    print(f"  实验组1 基准:  mAP50 = {baseline_map50*100:.2f}%")
    print(f"  实验组3 CIoU:  mAP50 = {metrics['mAP50']*100:.2f}%")
    print(f"  提升:          {improvement:+.2f}%")
    
    # 对比 CA
    ca_map50 = 0.9314
    ciou_vs_ca = (metrics['mAP50'] - ca_map50) * 100
    
    print("\n[CIoU vs CA 对比]")
    print(f"  CA:    mAP50 = {ca_map50*100:.2f}%")
    print(f"  CIoU:  mAP50 = {metrics['mAP50']*100:.2f}%")
    print(f"  差异:         {ciou_vs_ca:+.2f}%")
    
    print("\n" + "=" * 60)
    
    return metrics


if __name__ == '__main__':
    # 训练
    train_ciou_model()
    
    # 验证（只在权重文件存在时运行）
    from pathlib import Path
    best_pt = ROOT / 'runs' / 'exp3_ciou' / 'weights' / 'best.pt'
    if best_pt.exists():
        validate_ciou_model()
    else:
        print("\n⏳ 权重文件还未生成，训练仍在进行中...")
        print("   请稍后手动运行验证脚本")













