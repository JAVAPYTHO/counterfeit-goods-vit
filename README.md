# 基于 ViT 的假冒伪劣商品识别（GL-ViT）

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-GL--ViT%20(LocalGlobalViT)-0EA5E9?style=flat-square" />
  <img src="https://img.shields.io/badge/Task-Counterfeit%20Recognition-10B981?style=flat-square" />
</p>

本项目对应论文《基于 ViT 的假冒伪劣商品识别》，面向电商场景下的真假商品细粒度识别任务。
为保证术语一致，文档统一采用命名：**GL-ViT（LocalGlobalViT）**。

---

## 1. 方法概述（论文对应）

GL-ViT（LocalGlobalViT）由三部分组成：

1. **全局特征提取（ViT Backbone）**：建模长程依赖与整体语义。
2. **局部关键特征建模（Local Attention）**：选择并增强高响应局部 token。
3. **视觉对比注意力（VCA）**：融合全局与局部信息，强化真假差异特征。

核心实现：`improved/models/model_local_vit.py`。

---

## 2. 消融实验设置（A/B/C/D）

- **A**：原生 ViT + 基础增强（基线）
- **B**：原生 ViT + 强增强（Mixup/CutMix）
- **C**：GL-ViT（LocalGlobalViT）+ 基础增强（仅结构改进）
- **D**：GL-ViT（LocalGlobalViT）+ 强增强 + 对比损失（论文主模型）

默认训练口径（当前脚本已对齐）：

- Epochs：`150`
- Optimizer：`AdamW`
- Patch Size：`16`
- Encoder Layers：`12`
- Keep Ratio：`0.25`（C/D）
- Local Blocks：`2`（C/D）
- Label Smoothing：A/C=`0.0`，B/D=`0.1`
- Contrastive Loss：默认仅 D 启用

---

## 3. 指标定义与统计口径

- **Accuracy（ACC）**：Top-1 分类准确率。
- **Precision（P） / Recall（R） / F1-score（F1）**：按论文实验章节的分类评估流程统计。
- **Area Under ROC Curve（AUC）**：推荐采用多分类 One-vs-Rest（OVR）宏平均；若论文原表未给出，则在结果表中明确标注“未报告”。

> 建议在论文正文、图注与 README 中保持同一统计口径，避免横向对比偏差。

---

## 4. 论文表格与结果口径

### 4.1 表5-0 训练超参数设置（论文）

| 参数名称              | 参数值                               |
| --------------------- | ------------------------------------ |
| 输入尺寸              | 224 × 224                           |
| 优化器                | AdamW (Weight Decay = 0.05)          |
| 初始学习率            | 1e-4                                 |
| 学习率调度            | Cosine Annealing + Warmup (5 epochs) |
| 批次大小 (Batch Size) | 32                                   |
| 训练轮数 (Epochs)     | 50                                   |
| 损失函数              | 交叉熵损失 (Cross-Entropy Loss)      |
| 预训练权重            | ImageNet-21k                         |

### 4.2 表5-1 不同模型在测试集上的性能对比（论文）

| 模型名称        |    准确率（%） |    精确率（%） |    召回率（%） |    F1分数（%） |    特异度（%） | 参数量（M） | FPS |
| --------------- | -------------: | -------------: | -------------: | -------------: | -------------: | ----------: | --: |
| ResNet50        |           89.1 |           88.5 |           87.8 |           88.1 |           90.3 |        25.6 | 142 |
| EfficientNet-B3 |           90.8 |           90.2 |           89.5 |           89.8 |           92.1 |        12.2 | 118 |
| ViT-B/16        |           92.3 |           91.8 |           91.5 |           91.6 |           93.5 |        86.6 |  95 |
| Swin-T          |           93.1 |           92.6 |           92.3 |           92.4 |           94.2 |        28.3 |  89 |
| GL-ViT (Ours)   | **95.7** | **95.2** | **95.4** | **95.3** | **96.5** |        91.2 |  82 |

### 4.3 表5-2 消融实验结果（论文）

| 模型配置                |    准确率（%） |    精确率（%） |    召回率（%） |    F1分数（%） |
| ----------------------- | -------------: | -------------: | -------------: | -------------: |
| ViT-B/16 (Baseline)     |           92.3 |           91.8 |           91.5 |           91.6 |
| ViT + LA                |           94.1 |           93.6 |           93.2 |           93.4 |
| ViT + VCA               |           93.5 |           93.0 |           92.7 |           92.8 |
| ViT + LA + VCA (GL-ViT) | **95.7** | **95.2** | **95.4** | **95.3** |

- 结论：LA 与 VCA 均带来显著增益，组合后性能最佳，支撑 GL-ViT 结构设计。

### 4.4 Reproduced-on-this-repo（仓库复现实验口径）

本仓库复现实验结果以 `checkpoints/` 中导出的 `*_history.json` 与 `*_metrics.json` 为准。
注意：当前仓库的 `checkpoints/` 仅含 `.gitkeep` 占位，并未提交任何 `*_metrics.json`，因此表 5-1 / 5-2 的指标属**论文实验口径**，不建议表述为“仓库复现指标”。若与论文口径存在差异，建议在报告中同步披露：数据划分策略、随机种子、训练轮数、硬件环境与软件版本。

### 4.5 代码与论文口径差异（重要）

| 项目 | 论文表 5-0 | 仓库代码实际实现 | 说明 |
| --- | --- | --- | --- |
| 预训练权重 | ImageNet-21k | `ViT_B_16_Weights.IMAGENET1K_V1`（ImageNet-1k），见 `improved/models/model_local_vit.py` | 两者不一致，引用时请统一表述，以避免“21k 权重从哪来”这类追问 |
| 训练轮数 | 50 epochs | 150 epochs（`experiment_config.py` 默认） | 复现时为保证收敛放宽轮数 |
| 初始学习率 | 1e-4 | A/B=2e-4，C=1.5e-4，D=3e-4 | 同上，属复现口径而非论文定稿口径 |
| 结果文件 | 表 5-1 / 5-2 | `checkpoints/` 仅含 `.gitkeep` | 仓库不提供可复现的指标文件，指标引用请注明“论文口径” |

> 自查方法：读 `improved/models/model_local_vit.py` 中 `vit_b_16(weights=...)` 的取值，与 `improved/experiment_config.py` 中 `get_default_configs()` 的 `epochs / lr`，即可核对上表。

---

## 5. 图表展示与解释

> 图表位于 `assets/figures/showcase/`。

### 5.1 ROC 曲线对比

<p align="center">
  <img src="assets/figures/showcase/01_roc_curve_comparison.png" width="78%" />
</p>

- 含义：比较不同模型总体判别能力。
- 解释：曲线越靠左上、AUC 越高，区分真伪能力越强。
- 生成来源：基于评估预测结果统计绘制（参见 `improved/analysis` 下对比分析脚本）。

### 5.2 分类别准确率

<p align="center">
  <img src="assets/figures/showcase/02_per_category_accuracy.png" width="78%" />
</p>

- 含义：观察各商品类别的识别一致性。
- 解释：避免“总体高、局部类别失效”的问题。
- 生成来源：按类别统计验证集准确率并可视化（参见 `improved/analyze_training_results.py`）。

### 5.3 消融实验结果

<p align="center">
  <img src="assets/figures/showcase/03_ablation_study_results.png" width="78%" />
</p>

- 含义：验证增强策略、结构改进和损失设计的独立贡献。
- 解释：A→B（增强收益），A→C（结构收益），B/C→D（协同收益）。
- 生成来源：`improved/ablation_study.py` 结果汇总后绘制。

### 5.4 验证准确率对比曲线

<p align="center">
  <img src="assets/figures/showcase/04_validation_accuracy_comparison_a.png" width="78%" />
</p>

<p align="center">
  <img src="assets/figures/showcase/05_validation_accuracy_comparison_b.png" width="78%" />
</p>

- 含义：观察收敛速度、后期上限与曲线稳定性。
- 生成来源：训练日志 `*_history.json` 曲线重绘（参见 `improved/analyze_training_results.py`）。

### 5.5 GL-ViT 训练/验证曲线

<p align="center">
  <img src="assets/figures/showcase/06_glvit_training_validation_curves.png" width="78%" />
</p>

- 含义：联合观察训练集与验证集趋势。
- 解释：用于判断过拟合与训练稳定性。
- 生成来源：`train_improved_vit.py --plot` 导出的曲线图。

---

## 6. 可复现实验信息

### 6.1 环境

```bash
pip install -r requirements.txt
```

建议：Python `3.9+`，PyTorch `2.x`。

### 6.2 数据目录约定

```text
假冒/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── test/
    ├── class_1/
    ├── class_2/
    └── ...
```

训练脚本基于 `ImageFolder`。

### 6.3 主模型（实验 D）复现命令

```bash
cd improved
python train_improved_vit.py \
  --experiment D \
  --pretrained \
  --epochs 150 \
  --patch-size 16 \
  --encoder-layers 12 \
  --keep-ratio 0.25 \
  --local-blocks 2 \
  --metrics --plot
```

### 6.4 复现实验 A/B/C/D

```bash
cd improved
python train_optimal.py --all
```

---

## 7. 项目结构

```text
vit/
├── improved/
│   ├── models/
│   │   ├── model_local_vit.py
│   │   ├── losses.py
│   │   └── data_augmentation.py
│   ├── visualization/
│   ├── analysis/
│   ├── train_improved_vit.py
│   ├── train_optimal.py
│   └── ablation_study.py
├── checkpoints/
├── assets/figures/
├── requirements.txt
└── README.md
```

---

## 8. 局限性与后续改进

- **跨域泛化**：不同平台拍摄风格、压缩失真、分辨率变化可能导致性能下降。
- **类不平衡影响**：长尾类别在宏观指标中可能被掩盖，需持续关注 per-class 指标。
- **对抗与伪装样本**：高仿样本可能显著提高误判风险。
- **数据漂移**：商品包装迭代后，模型需定期增量更新。

## 9. 合规声明

本项目用于学术研究与工程实践，数据使用与部署请遵守相关法律法规及平台规范。
