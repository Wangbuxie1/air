"""
实验组2.5: CA (Coordinate Attention) 注意力机制
对比 CBAM，CA 更适合线性目标（如跑道）
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'modules' / 'attention'))

from ultralytics import YOLO

def train_ca_model():
    """训练带 CA 注意力的模型"""
    
    print("=" * 60)
    print("实验组2.5 CA (Coordinate Attention) 训练")
    print("=" * 60)
    
    model = YOLO(str(ROOT / 'configs' / 'yolo11n_ca.yaml'))
    
    # 训练参数（降低 batch size 以适应显存）
    results = model.train(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        epochs=100,
        imgsz=640,
        batch=16,  # 从 32 降低到 16
        device=0,
        patience=20,
        save=True,
        project='E:/run/runs',
        name='exp2_5_ca',
        exist_ok=False,
        verbose=True,
        seed=42,
        workers=4,  # 减少数据加载工作进程
    )
    
    print("\n" + "=" * 60)
    print("实验组2.5 CA 训练完成")
    print("结果保存路径: E:/run/runs/exp2_5_ca")
    print("最佳权重:     E:/run/runs/exp2_5_ca/weights/best.pt")
    print("=" * 60)
    
    return results


def validate_ca_model():
    """验证 CA 模型"""
    
    print("\n" + "=" * 60)
    print("验证 CA 模型")
    print("=" * 60)
    
    model = YOLO(str(ROOT / 'runs' / 'exp2_5_ca' / 'weights' / 'best.pt'))
    
    results = model.val(
        data=str(ROOT / 'dataset' / 'runway.yaml'),
        imgsz=640,
        batch=16,  # 从 32 降低到 16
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
    
    print("\n[实验组2.5 CA 验证结果]")
    for key, value in metrics.items():
        print(f"  {key:12}: {value:.4f}")
    
    # 对比实验组1基准
    baseline_map50 = 0.9365  # 实验组1的 mAP50
    improvement = (metrics['mAP50'] - baseline_map50) * 100
    
    print("\n[消融实验对比]")
    print(f"  实验组1 基准:  mAP50 = {baseline_map50*100:.2f}%")
    print(f"  实验组2.5 +CA: mAP50 = {metrics['mAP50']*100:.2f}%")
    print(f"  提升:          {improvement:+.2f}%")
    
    print("\n" + "=" * 60)
    
    return metrics


if __name__ == '__main__':
    # 训练
    train_ca_model()
    
    # 验证（只在权重文件存在时运行）
    from pathlib import Path
    best_pt = ROOT / 'runs' / 'exp2_5_ca' / 'weights' / 'best.pt'
    if best_pt.exists():
        validate_ca_model()
    else:
        print("\n⏳ 权重文件还未生成，训练仍在进行中...")
        print("   请稍后手动运行验证脚本")

