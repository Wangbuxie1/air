"""实验6.5：无角点标注条件下的近似几何约束版 YOLOv5n。

特点：
1. 继续使用官方老版 YOLOv5 anchor-based 训练栈。
2. 使用 exp6 相同网络与 anchors，保证公平对比。
3. 使用软几何约束损失代替真实 L_corner：
   - enclosure-penalized IoU（近似论文中的最小封闭区域惩罚项）
   - aspect-ratio consistency（跑道长宽比一致性软约束）
4. 不需要角点标注。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = Path(r"D:\Anaconda\envs\yolo\python.exe")
YOLOV5_ROOT = ROOT / "third_party" / "yolov5"
LOCAL_WEIGHTS = Path(r"C:\Users\Administrator\Downloads\yolov5n.pt")
MODEL_CFG = ROOT / "configs" / "yolov5n_exp6_legacy.yaml"
DATA_CFG = ROOT / "dataset" / "runway.yaml"
HYP_CFG = ROOT / "configs" / "hyp.exp6_5.legacy.yaml"
PROJECT_DIR = ROOT / "runs"
EXP_NAME = "exp6_5_yolov5n_geoapprox"


def ensure_ready() -> None:
    for p in (PYTHON_EXE, YOLOV5_ROOT, LOCAL_WEIGHTS, MODEL_CFG, DATA_CFG, HYP_CFG):
        if not p.exists():
            raise FileNotFoundError(f"缺少必要文件: {p}")


def build_command() -> list[str]:
    return [
        str(PYTHON_EXE),
        str(YOLOV5_ROOT / "train.py"),
        "--weights", str(LOCAL_WEIGHTS),
        "--cfg", str(MODEL_CFG),
        "--data", str(DATA_CFG),
        "--hyp", str(HYP_CFG),
        "--epochs", "100",
        "--batch-size", "16",
        "--imgsz", "640",
        "--device", "0",
        "--workers", "4",
        "--optimizer", "AdamW",
        "--project", str(PROJECT_DIR),
        "--name", EXP_NAME,
        "--exist-ok",
        "--patience", "20",
        "--seed", "42",
        "--noplots",
    ]


def main() -> None:
    ensure_ready()
    os.environ.setdefault("YOLOv5_DISABLE_AMP_CHECK", "1")
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    os.environ["YOLOV5_LOSS_MODE"] = "exp65"

    print("=" * 72)
    print("实验6.5: 老版 YOLOv5n + 近似几何约束损失")
    print("几何项: enclosure-penalized IoU + aspect-ratio consistency")
    print(f"Python环境: {PYTHON_EXE}")
    print(f"本地权重: {LOCAL_WEIGHTS}")
    print(f"模型配置: {MODEL_CFG}")
    print(f"超参数配置: {HYP_CFG}")
    print("=" * 72)

    cmd = build_command()
    print("[exp6.5] 启动命令:")
    print(" ".join(f'\"{x}\"' if ' ' in x else x for x in cmd))
    print()
    subprocess.run(cmd, check=True, cwd=str(YOLOV5_ROOT))


if __name__ == "__main__":
    main()





