"""
按天气分组验证基准模型，并分别输出 clear / fog / rain 的 AP/mAP。
使用权重: E:/run/runs/exp1_baseline/weights/best.pt
"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


WEIGHTS = ROOT / 'runs' / 'exp1_baseline' / 'weights' / 'best.pt'
BASE_DATA = ROOT / 'dataset' / 'runway.yaml'
WEATHERS = ['clear', 'fog', 'rain']


def build_weather_yaml(base_cfg: dict, weather: str, output_path: Path):
    cfg = dict(base_cfg)
    cfg['val'] = [f'images/val/{weather}']
    with output_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def validate_one_weather(model: YOLO, weather: str, tmpdir: Path):
    with BASE_DATA.open('r', encoding='utf-8') as f:
        base_cfg = yaml.safe_load(f)

    yaml_path = tmpdir / f'runway_{weather}.yaml'
    build_weather_yaml(base_cfg, weather, yaml_path)

    print("\n" + "-" * 60)
    print(f"开始验证天气子集: {weather}")
    print("-" * 60)

    results = model.val(
        data=str(yaml_path),
        imgsz=640,
        batch=16,
        device=0,
        verbose=True,
        project='E:/run/runs/detect',
        name=f'val_{weather}',
        exist_ok=True,
    )

    metrics = {
        'AP50': results.box.map50,
        'AP50-95': results.box.map,
        'Precision': results.box.mp,
        'Recall': results.box.mr,
    }

    print(f"[{weather} 验证结果]")
    print(f"  AP50 (mAP@0.5):      {metrics['AP50']:.4f}")
    print(f"  AP50-95 (mAP):       {metrics['AP50-95']:.4f}")
    print(f"  Precision:           {metrics['Precision']:.4f}")
    print(f"  Recall:              {metrics['Recall']:.4f}")

    return metrics


def validate_by_weather():
    print("\n" + "=" * 60)
    print("按天气分组验证基准模型（exp1_baseline）")
    print("=" * 60)

    if not WEIGHTS.exists():
        print(f"❌ 权重文件不存在: {WEIGHTS}")
        return None

    if not BASE_DATA.exists():
        print(f"❌ 数据集配置不存在: {BASE_DATA}")
        return None

    print(f"✓ 加载权重: {WEIGHTS}")
    model = YOLO(str(WEIGHTS))

    summary = {}
    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for weather in WEATHERS:
            summary[weather] = validate_one_weather(model, weather, tmpdir)

    print("\n" + "=" * 60)
    print("[按天气分组汇总]")
    print("=" * 60)
    for weather in WEATHERS:
        metrics = summary[weather]
        print(
            f"{weather:>5} | AP50: {metrics['AP50']:.4f} | "
            f"AP50-95: {metrics['AP50-95']:.4f} | "
            f"P: {metrics['Precision']:.4f} | R: {metrics['Recall']:.4f}"
        )
    print("=" * 60)

    return summary


if __name__ == '__main__':
    validate_by_weather()

