from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import yaml


def load_dataset_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_image_dirs(data: dict, split: str) -> List[Path]:
    root = Path(data["path"])
    value = data[split]
    if isinstance(value, str):
        value = [value]
    return [root / item for item in value]


def image_size_from_path(image_path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            return im.size
    except Exception as exc:
        raise RuntimeError(f"无法读取图像尺寸: {image_path}") from exc


def label_path_from_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
    except ValueError:
        raise RuntimeError(f"图像路径不包含 images 目录: {image_path}")
    return Path(*parts).with_suffix(".txt")


def collect_wh(data_yaml: Path, imgsz: int) -> np.ndarray:
    data = load_dataset_yaml(data_yaml)
    all_wh: List[List[float]] = []
    train_dirs = resolve_image_dirs(data, "train")

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for image_dir in train_dirs:
        if not image_dir.exists():
            continue
        for image_path in image_dir.rglob("*"):
            if image_path.suffix.lower() not in image_suffixes:
                continue
            label_path = label_path_from_image(image_path)
            if not label_path.exists():
                continue

            try:
                width, height = image_size_from_path(image_path)
                gain_w = imgsz / width
                gain_h = imgsz / height
                lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    cols = line.split()
                    if len(cols) < 5:
                        continue
                    bw = float(cols[3]) * imgsz
                    bh = float(cols[4]) * imgsz
                    # 宽高已是归一化到原图，因此直接映射到 imgsz 即可
                    if bw > 1 and bh > 1:
                        all_wh.append([bw, bh])
            except Exception:
                continue

    if not all_wh:
        raise RuntimeError("未能从训练集收集到有效框尺寸，无法聚类 anchors。")
    return np.array(all_wh, dtype=np.float32)


def iou_distance(boxes: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    boxes = boxes[:, None, :]
    clusters = clusters[None, :, :]
    inter = np.minimum(boxes[..., 0], clusters[..., 0]) * np.minimum(boxes[..., 1], clusters[..., 1])
    box_area = boxes[..., 0] * boxes[..., 1]
    cluster_area = clusters[..., 0] * clusters[..., 1]
    union = box_area + cluster_area - inter + 1e-9
    return 1.0 - inter / union


def kmeans_anchors(boxes: np.ndarray, k: int, seed: int = 42, iterations: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    clusters = boxes[rng.choice(len(boxes), size=k, replace=False)].copy()

    for _ in range(iterations):
        distances = iou_distance(boxes, clusters)
        nearest = np.argmin(distances, axis=1)
        new_clusters = clusters.copy()
        for i in range(k):
            members = boxes[nearest == i]
            if len(members):
                new_clusters[i] = np.median(members, axis=0)
        if np.allclose(new_clusters, clusters):
            break
        clusters = new_clusters
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute exp6 runway anchors")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--clusters", type=int, default=9)
    args = parser.parse_args()

    boxes = collect_wh(Path(args.data), args.imgsz)
    anchors = kmeans_anchors(boxes, k=args.clusters)
    anchors = anchors[np.argsort(anchors.prod(axis=1))]
    anchor_rows = anchors.reshape(3, 6).round(2).tolist()

    payload = {
        "imgsz": args.imgsz,
        "clusters": args.clusters,
        "num_boxes": int(len(boxes)),
        "anchors": anchor_rows,
    }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()





