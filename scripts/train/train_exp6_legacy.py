"""严格老版 YOLOv5 exp6 训练入口。

特点：
1. 使用官方老版 YOLOv5 训练栈（third_party/yolov5）。
2. 使用 anchor-based Detect 头。
3. 强制使用本地权重 C:/Users/Administrator/Downloads/yolov5n.pt。
4. 如果本地权重不存在则直接报错，不允许自动下载。
5. 使用 exp6 专用模型配置和超参数配置。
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
HYP_CFG = ROOT / "configs" / "hyp.exp6.legacy.yaml"
PROJECT_DIR = ROOT / "runs"
EXP_NAME = "exp6_yolov5n_legacy"


def ensure_ready() -> None:
    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"未找到 Conda Python: {PYTHON_EXE}")
    if not YOLOV5_ROOT.exists():
        raise FileNotFoundError(f"未找到老版 YOLOv5 代码栈: {YOLOV5_ROOT}")
    if not LOCAL_WEIGHTS.exists():
        raise FileNotFoundError(
            f"未找到本地 yolov5n 权重: {LOCAL_WEIGHTS}\n"
            "请确认该文件存在。当前脚本已禁用自动下载，只接受本地权重。"
        )
    for path in (MODEL_CFG, DATA_CFG, HYP_CFG):
        if not path.exists():
            raise FileNotFoundError(f"缺少必要配置文件: {path}")


def build_command() -> list[str]:
    return [
        str(PYTHON_EXE),
        str(YOLOV5_ROOT / "train.py"),
        "--weights",
        str(LOCAL_WEIGHTS),
        "--cfg",
        str(MODEL_CFG),
        "--data",
        str(DATA_CFG),
        "--hyp",
        str(HYP_CFG),
        "--epochs",
        "100",
        "--batch-size",
        "16",
        "--imgsz",
        "640",
        "--device",
        "0",
        "--workers",
        "4",
        "--optimizer",
        "AdamW",
        "--project",
        str(PROJECT_DIR),
        "--name",
        EXP_NAME,
        "--exist-ok",
        "--patience",
        "20",
        "--seed",
        "42",
        "--noplots",
    ]


def main() -> None:
    ensure_ready()
    os.environ.setdefault("YOLOv5_DISABLE_AMP_CHECK", "1")
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

    print("=" * 72)
    print("实验6 严格版: 官方老版 YOLOv5n anchor-based 训练栈")
    print(f"Python环境: {PYTHON_EXE}")
    print(f"YOLOv5代码: {YOLOV5_ROOT}")
    print(f"本地权重: {LOCAL_WEIGHTS}")
    print(f"模型配置: {MODEL_CFG}")
    print(f"数据配置: {DATA_CFG}")
    print("说明: 当前脚本只允许本地权重，不允许自动下载")
    print("=" * 72)

    cmd = build_command()
    print("[exp6-legacy] 启动命令:")
    print(" ".join(f'\"{x}\"' if ' ' in x else x for x in cmd))
    print()

    subprocess.run(cmd, check=True, cwd=str(YOLOV5_ROOT))


if __name__ == "__main__":
    main()

