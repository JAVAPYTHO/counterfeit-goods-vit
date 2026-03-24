<<<<<<< HEAD
# vit
=======
# Local-Global ViT 商品真伪识别项目

一个面向商品真伪识别任务的视觉 Transformer 实验项目，包含：

- **Baseline 对照实验**（ResNet50 / EfficientNet-B0 / ViT-B/16）
- **改进模型实验**（LocalGlobalViT + 数据增强 + 消融分析）
- **可解释性可视化**（Attention / Grad-CAM / t-SNE / 真伪对比）
- **超参数与敏感性分析**
- **结果资产规范化管理**（模型、指标、图表分层存放）

---

## 1. 项目结构

```text
proj/
├── improved/                      # 改进模型代码与实验脚本
│   ├── models/                    # 模型与训练核心组件
│   ├── visualization/             # 可视化脚本
│   ├── analysis/                  # 分析脚本
│   ├── reports/                   # 报告生成脚本
│   ├── docs/guides/               # 使用与部署指南
│   ├── train_improved_vit.py      # 主训练脚本
│   ├── train_optimal.py           # 最优配置训练入口
│   └── RUN_GUIDE.md               # 运行指南
├── checkpoints/
│   ├── baseline/                  # Baseline 模型与结果
│   │   └── visualization_results/ # Baseline 图表（已规范分层）
│   └── improved/                  # 改进模型权重、分析结果与图表
│       └── visualization_results/ # 全部可视化图表统一归档
├── requirements.txt
└── README.md
```

---

## 2. 环境准备

### 2.1 Python 版本

建议：`Python 3.9+`

### 2.2 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：`torch`、`torchvision`、`albumentations`、`opencv-python`、`scikit-learn`、`matplotlib` 等。

---

## 3. 快速开始

> 建议先进入 `improved/` 目录执行实验脚本。

```bash
cd improved
```

### 3.1 训练最优实验（推荐）

```bash
python train_optimal.py
```

### 3.2 训练全部实验（A/B/C/D）

```bash
python train_optimal.py --all
```

### 3.3 超参数分析

```bash
python run_hparam_analysis.py --mode both
```

### 3.4 消融实验

```bash
python ablation_study.py --experiment C
```

---

## 4. 可视化与可解释性

在 `improved/` 目录下运行：

```bash
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_comparison.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --real-image path/to/real.jpg --fake-image path/to/fake.jpg
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --data-root <your_data_root> --val-dir test
```

图表默认输出到：

- `checkpoints/improved/visualization_results/model_interpretability/`
  - `attention/`
  - `gradcam/`
  - `comparison/`
  - `tsne/`

此外还统一管理了：

- `checkpoints/improved/visualization_results/publication/`
- `checkpoints/improved/visualization_results/ablation/`
- `checkpoints/improved/visualization_results/sensitivity/`
- `checkpoints/baseline/visualization_results/`

---

## 5. 结果文件说明

### 5.1 Baseline 结果

`checkpoints/baseline/` 包含：

- `*_best.pth`：模型权重
- `*_history.json`：训练过程
- `*_metrics.json`：评估指标
- `model_comparison_*.json/csv`：对比统计
- `visualization_results/`：图表（comparison / analysis / metrics 分层）

### 5.2 Improved 结果

`checkpoints/improved/` 包含：

- 训练权重、历史、指标文件
- 消融、敏感性、报告产物
- `visualization_results/`：统一图表归档目录

---

## 6. 文档入口

- 运行说明：`improved/RUN_GUIDE.md`
- 实验说明：`improved/docs/guides/EXPERIMENT_GUIDE.md`
- 部署说明：`improved/docs/guides/DEPLOYMENT_GUIDE.md`

---

## 7. 建议的 GitHub 上传规范

在上传前建议：

1. 增加 `.gitignore`，排除大文件与临时文件（如 `*.pth`、日志、缓存）。
2. 如需公开模型，请使用 Release 或外部存储链接，不直接提交超大权重。
3. 在仓库 `About` 与 Topics 中标注关键词：`pytorch`、`vision-transformer`、`image-classification`、`model-interpretability`。

---

## 8. 免责声明

本项目用于研究与工程实践演示，请确保数据集使用与发布符合相关法律法规及数据授权要求。
>>>>>>> f8f148c (chore: normalize project structure, visualization assets, and README)
