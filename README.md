# Airplane Detection Agent (YOLOv5)

一个基于 YOLOv5 的飞机目标检测项目，并结合 AI/Agent 工作流实现训练实验的自动化迭代。  
项目目标：提升目标检测模型在真实数据上的训练效率、复现能力和调参质量。

---

## 1. 项目背景与核心痛点

在传统目标检测训练流程中，常见问题包括：

- **实验效率低**：手动修改参数、重复运行命令，迭代慢；
- **结果难复现**：训练配置、数据版本、环境差异导致实验不可复现；
- **调参成本高**：缺乏结构化对比，难以快速定位有效策略；
- **质量回归慢**：模型回退时定位原因困难。

本项目通过引入 Agent 化流程，尽量实现“任务拆解 → 实验执行 → 评估分析 → 下一轮建议”的闭环。

---

## 2. 主要能力

- 基于 YOLOv5 完成飞机目标检测训练与评估；
- 自动记录训练参数与结果指标（如 mAP / Recall / Loss）；
- 支持多组参数实验的批量执行与横向对比；
- 支持将实验过程沉淀为可追踪日志，提升复现性；
- 可扩展为多 Agent 协作流程（任务解析、实验编排、结果归因、策略建议）。

---

## 3. 项目结构（示例）

```text
run/
├─ third_party/
│  └─ yolov5/
│     ├─ train.py
│     ├─ val.py
│     ├─ detect.py
│     └─ runs/
│        ├─ train/exp*/
│        ├─ val/exp*/
│        └─ detect/exp*/
├─ datasets/                 # 本地数据（建议不上传）
├─ README.md
└─ .gitignore
```

---

## 4. 环境准备

> 建议 Python 3.8+，并使用虚拟环境。

```bash
# 1) 创建并激活虚拟环境（示例）
python -m venv .venv
.\.venv\Scripts\activate

# 2) 安装依赖（在 yolov5 目录）
cd third_party/yolov5
pip install -r requirements.txt
```

---

## 5. 训练与评估

### 5.1 开始训练（示例）

```bash
cd third_party/yolov5
python train.py --img 640 --batch 16 --epochs 100 --data data/airplane.yaml --weights yolov5s.pt --name airplane_exp
```

### 5.2 验证评估（示例）

```bash
python val.py --data data/airplane.yaml --weights runs/train/airplane_exp/weights/best.pt --img 640
```

### 5.3 推理测试（示例）

```bash
python detect.py --weights runs/train/airplane_exp/weights/best.pt --source path/to/images --img 640
```

---

## 6. 日志与产物位置

常见训练日志和结果文件位于：

- `third_party/yolov5/runs/train/exp*/results.csv`
- `third_party/yolov5/runs/train/exp*/results.png`
- `third_party/yolov5/runs/train/exp*/opt.yaml`
- `third_party/yolov5/runs/train/exp*/weights/best.pt`

这些文件可用于实验对比、复现和活动申请材料提交（截图/录屏）。

---

## 7. Agent 工作流说明（可用于活动申报）

本项目采用“长链推理 + 多阶段协作”的 AI 工作流思路：

1. **目标解析**：将自然语言目标转为可执行训练约束（精度、速度、资源）；
2. **配置理解**：读取训练脚本/超参并识别当前策略；
3. **实验编排**：自动生成参数组合并批量执行；
4. **结果归因**：汇总关键指标并分析收益来源；
5. **策略迭代**：输出下一轮调参建议，形成闭环。

该流程显著降低人工试错成本，提升实验效率与结论质量。

---

## 8. 注意事项

- 请勿将大型数据集、模型权重（如 `*.pt`）直接上传到 GitHub；
- 建议在 `.gitignore` 中排除 `runs/`、`weights/`、`datasets/` 等目录；
- 若需共享模型文件，建议使用网盘或模型仓库链接。

---

## 9. 后续计划

- 增加自动化实验报告导出（参数-指标对照表）；
- 增加失败实验自动诊断提示；
- 增加多模型对比（如 yolov5s/m/l）统一评测面板。



