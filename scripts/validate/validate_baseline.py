"""
验证基准模型 best.pt 并输出 AP/mAP 指标
使用权重: E:/run/runs/exp1_baseline/weights/best.pt
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def validate_baseline_model():
    print("\n" + "=" * 60)
    print("验证基准模型（exp1_baseline）")
    print("=" * 60)

    best_pt = ROOT / 'runs' / 'exp1_baseline' / 'weights' / 'best.pt'
    data_yaml = ROOT / 'dataset' / 'runway.yaml'

    if not best_pt.exists():
        print(f"❌ 权重文件不存在: {best_pt}")
        return None

    if not data_yaml.exists():
        print(f"❌ 数据集配置不存在: {data_yaml}")
        return None

    print(f"✓ 加载权重: {best_pt}")
    model = YOLO(str(best_pt))

    print("\n开始验证并计算 AP/mAP ...")
    results = model.val(
        data=str(data_yaml),
        imgsz=640,
        batch=16,
        device=0,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("[exp1_baseline 验证结果]")
    print("=" * 60)
    print(f"  AP50 (mAP@0.5):      {results.box.map50:.4f}")
    print(f"  AP50-95 (mAP):       {results.box.map:.4f}")
    print(f"  Precision:           {results.box.mp:.4f}")
    print(f"  Recall:              {results.box.mr:.4f}")
    print("=" * 60)

    return results


if __name__ == '__main__':
    validate_baseline_model()

