"""
评估模型在不同天气数据集和原始测试集上的性能。
支持两类权重：
1. Ultralytics/YOLO11/YOLO8 风格权重（使用 ultralytics.YOLO）
2. 官方老版 YOLOv5 权重（使用 third_party/yolov5/val.py 的 run 接口）
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("E:/run")
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

# 配置
MODEL_PATH = 'E:/run/runs/exp6_5_yolov5n_geoapprox/weights/best.pt'
# MODEL_PATH = 'E:/run/runs/exp1_baseline/weights/best.pt'
# MODEL_PATH = 'E:/run/runs/trainexp5/weights/best.pt'
DATASETS = {
    'clear': 'E:/run/dataset/images/val/clear',
    'fog': 'E:/run/dataset/images/val/fog',
    'rain': 'E:/run/dataset/images/val/rain',
    'original': 'E:/run/dataset/images/val/original',
}
TEST_DATASET = 'E:/run/dataset/images/val/original'
TEST_LABELS_DIR = 'E:/run/dataset/labels/val/original'
LABELS_DIR = 'E:/run/dataset/labels/val'
YOLOV5_ROOT = ROOT / 'third_party' / 'yolov5'


def is_legacy_yolov5_weight(model_path: str) -> bool:
    """通过路径和加载异常场景判断是否为老版 YOLOv5 权重。"""
    lowered = model_path.lower()
    return 'yolov5' in lowered or 'legacy' in lowered


class UltralyticsBackend:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = YOLO(model_path)

    def val(self, data_yaml: str) -> dict:
        results = self.model.val(
            data=data_yaml,
            imgsz=640,
            batch=16,
            device=0,
            verbose=True,
            save_json=False,
            save_hybrid=False,
        )
        return {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'Precision': float(results.box.mp),
            'Recall': float(results.box.mr),
        }


class LegacyYOLOv5Backend:
    def __init__(self, model_path: str):
        self.model_path = model_path
        sys.path.insert(0, str(YOLOV5_ROOT))
        from val import run as yolov5_val_run  # type: ignore

        self.val_run = yolov5_val_run

    def val(self, data_yaml: str) -> dict:
        results, _, _ = self.val_run(
            data=data_yaml,
            weights=self.model_path,
            batch_size=16,
            imgsz=640,
            conf_thres=0.001,
            iou_thres=0.6,
            task='val',
            device='0',
            workers=4,
            single_cls=False,
            augment=False,
            verbose=True,
            save_txt=False,
            save_hybrid=False,
            save_conf=False,
            save_json=False,
            project=YOLOV5_ROOT / 'runs' / 'val',
            name='exp_eval_weather_tmp',
            exist_ok=True,
            half=False,
            dnn=False,
            plots=False,
        )
        mp, mr, map50, map5095, _, _, _ = results
        return {
            'mAP50': float(map50),
            'mAP50-95': float(map5095),
            'Precision': float(mp),
            'Recall': float(mr),
        }


def load_backend(model_path: str):
    """优先按路径判断，失败时自动回退到老版 YOLOv5 后端。"""
    if is_legacy_yolov5_weight(model_path):
        return LegacyYOLOv5Backend(model_path), 'legacy_yolov5'

    try:
        return UltralyticsBackend(model_path), 'ultralytics'
    except TypeError as e:
        msg = str(e)
        if 'YOLOv5 model originally trained with https://github.com/ultralytics/yolov5' in msg:
            return LegacyYOLOv5Backend(model_path), 'legacy_yolov5'
        raise


def create_temp_yaml(name: str, image_dir: str, base_path: str = 'E:/run/dataset') -> str:
    yaml_content = f"""
path: {base_path}
train: {image_dir}
val: {image_dir}
test:

names:
  0: runway

nc: 1
"""
    yaml_path = f'E:/run/temp_{name}.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    return yaml_path


def evaluate_weather_dataset(backend, weather_type: str, image_dir: str, labels_dir: str):
    """评估单个天气数据集。labels_dir 参数保留是为了接口统一。"""
    print(f"\n{'=' * 60}")
    print(f"评估 {weather_type.upper()} 天气数据集")
    print(f"{'=' * 60}")
    print(f"图像目录: {image_dir}")

    if not Path(image_dir).exists():
        print(f"❌ 目录不存在: {image_dir}")
        return None

    image_files = list(Path(image_dir).glob('*.png')) + list(Path(image_dir).glob('*.jpg'))
    print(f"图像数量: {len(image_files)}")

    yaml_path = create_temp_yaml(weather_type, image_dir)
    try:
        metrics = backend.val(yaml_path)
        metrics.update({
            'weather': weather_type,
            'image_count': len(image_files),
        })

        print(f"\n{weather_type.upper()} 结果:")
        print(f"  mAP50:      {metrics['mAP50']:.4f}")
        print(f"  mAP50-95:   {metrics['mAP50-95']:.4f}")
        print(f"  Precision:  {metrics['Precision']:.4f}")
        print(f"  Recall:     {metrics['Recall']:.4f}")
        return metrics
    except Exception as e:
        print(f"❌ 评估失败: {e}")
        return None
    finally:
        if Path(yaml_path).exists():
            Path(yaml_path).unlink()


def evaluate_test_dataset_with_labels(backend, test_dir: str, labels_dir: str):
    print(f"\n{'=' * 60}")
    print("评估原始 TEST 数据集 (val/original)")
    print(f"{'=' * 60}")
    print(f"测试目录: {test_dir}")
    print(f"标签目录: {labels_dir}")

    if not Path(test_dir).exists():
        print(f"❌ 测试目录不存在: {test_dir}")
        return None

    all_images = list(Path(test_dir).glob('*.png')) + list(Path(test_dir).glob('*.jpg'))
    test_images = []
    for img_path in all_images:
        label_path = Path(labels_dir) / (img_path.stem + '.txt')
        if label_path.exists():
            test_images.append(img_path)

    print(f"测试图像总数: {len(all_images)}")
    print(f"有标签的图像数: {len(test_images)}")
    print(f"跳过(无标签): {len(all_images) - len(test_images)}")

    temp_base = Path('E:/run/temp_test_eval')
    temp_images_dir = temp_base / 'images' / 'test'
    temp_labels_dir = temp_base / 'labels' / 'test'

    if temp_base.exists():
        shutil.rmtree(temp_base)
    temp_images_dir.mkdir(parents=True, exist_ok=True)
    temp_labels_dir.mkdir(parents=True, exist_ok=True)

    print('复制测试图像到临时目录...')
    for img_path in test_images:
        shutil.copy2(img_path, temp_images_dir / img_path.name)

    print('复制对应的标签文件...')
    labels_copied = 0
    for img_path in test_images:
        label_name = img_path.stem + '.txt'
        label_src = Path(labels_dir) / label_name
        label_dst = temp_labels_dir / label_name
        if label_src.exists():
            shutil.copy2(label_src, label_dst)
            labels_copied += 1
    print(f'  成功复制标签: {labels_copied}')

    yaml_path = create_temp_yaml('test', str(temp_images_dir), base_path=str(temp_base))
    try:
        metrics = backend.val(yaml_path)
        metrics.update({
            'dataset': 'test_original',
            'image_count': len(test_images),
            'labels_copied': labels_copied,
        })

        print("\nTEST 数据集结果:")
        print(f"  mAP50:      {metrics['mAP50']:.4f}")
        print(f"  mAP50-95:   {metrics['mAP50-95']:.4f}")
        print(f"  Precision:  {metrics['Precision']:.4f}")
        print(f"  Recall:     {metrics['Recall']:.4f}")
        return metrics
    except Exception as e:
        print(f"❌ 评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if Path(yaml_path).exists():
            Path(yaml_path).unlink()
        if temp_base.exists():
            shutil.rmtree(temp_base)


def main():
    print('=' * 70)
    print('跑道检测模型 - 多数据集评估')
    print('=' * 70)

    model_path = MODEL_PATH
    print(f"\n加载模型: {model_path}")
    backend, backend_name = load_backend(model_path)
    print(f"模型加载完成，后端类型: {backend_name}")

    all_results = {
        'model': model_path,
        'backend': backend_name,
        'timestamp': datetime.now().isoformat(),
        'weather_results': {},
        'test_results': None,
    }

    print("\n" + '=' * 70)
    print('开始评估天气数据集')
    print('=' * 70)

    for weather, image_dir in DATASETS.items():
        if weather == 'original':
            result = evaluate_weather_dataset(backend, weather, image_dir, TEST_LABELS_DIR)
        else:
            result = evaluate_weather_dataset(backend, weather, image_dir, LABELS_DIR)
        if result:
            all_results['weather_results'][weather] = result

    print("\n" + '=' * 70)
    print('开始评估原始测试集')
    print('=' * 70)

    test_result = evaluate_test_dataset_with_labels(backend, TEST_DATASET, TEST_LABELS_DIR)
    if test_result:
        all_results['test_results'] = test_result

    print("\n" + '=' * 70)
    print('评估结果汇总')
    print('=' * 70)

    print("\n【天气数据集性能】")
    print(f"{'天气':<10} {'mAP50':<10} {'mAP50-95':<12} {'Precision':<12} {'Recall':<10} {'图像数':<8}")
    print('-' * 70)
    for weather, result in all_results['weather_results'].items():
        print(f"{weather:<10} {result['mAP50']:<10.4f} {result['mAP50-95']:<12.4f} "
              f"{result['Precision']:<12.4f} {result['Recall']:<10.4f} {result['image_count']:<8}")

    if all_results['test_results']:
        test = all_results['test_results']
        print("\n【原始测试集性能】")
        print(f"{'数据集':<10} {'mAP50':<10} {'mAP50-95':<12} {'Precision':<12} {'Recall':<10} {'图像数':<8}")
        print('-' * 70)
        print(f"{'test':<10} {test['mAP50']:<10.4f} {test['mAP50-95']:<12.4f} "
              f"{test['Precision']:<12.4f} {test['Recall']:<10.4f} {test['image_count']:<8}")

    output_file = 'E:/run/evaluation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 详细结果已保存到: {output_file}")
    print('=' * 70)


if __name__ == '__main__':
    main()
