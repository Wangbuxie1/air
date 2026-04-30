"""
验证 CA 模型 - 单独脚本
在训练完成后运行此脚本
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'modules' / 'attention'))

from ultralytics import YOLO


def validate_ca_model():
    """验证 CA 模型"""
    
    print("\n" + "=" * 60)
    print("验证 CA 模型")
    print("=" * 60)
    
    best_pt = ROOT / 'runs' / 'exp2_5_ca3' / 'weights' / 'best.pt'
    
    if not best_pt.exists():
        print(f"❌ 权重文件不存在: {best_pt}")
        print("   请先完成训练")
        return None
    
    print(f"✓ 加载权重: {best_pt}")
    model = YOLO(str(best_pt))
    
    print("\n开始验证...")
    results = model.val(
        data='E:/run/dataset/runway.yaml',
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
    print("[实验组2.5 CA 验证结果]")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"  {key:12}: {value:.4f}")
    
    # 对比实验组1基准
    baseline_map50 = 0.9365  # 实验组1的 mAP50
    improvement = (metrics['mAP50'] - baseline_map50) * 100
    
    print("\n[消融实验对比]")
    print(f"  实验组1 基准:  mAP50 = {baseline_map50*100:.2f}%")
    print(f"  实验组2.5 +CA: mAP50 = {metrics['mAP50']*100:.2f}%")
    print(f"  提升:          {improvement:+.2f}%")
    
    # 对比 CBAM
    cbam_map50 = 0.9092  # 实验组2的 mAP50
    ca_vs_cbam = (metrics['mAP50'] - cbam_map50) * 100
    
    print("\n[CA vs CBAM 对比]")
    print(f"  CBAM:  mAP50 = {cbam_map50*100:.2f}%")
    print(f"  CA:    mAP50 = {metrics['mAP50']*100:.2f}%")
    print(f"  差异:          {ca_vs_cbam:+.2f}%")
    
    print("\n" + "=" * 60)
    
    return metrics


if __name__ == '__main__':
    validate_ca_model()

