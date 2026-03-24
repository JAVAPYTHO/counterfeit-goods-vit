# 基于 Vision Transformer 的假冒伪劣商品识别

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Architecture-Local--Global%20ViT-0EA5E9?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Task-Counterfeit%20Detection-10B981?style=for-the-badge" />
</p>

> 一个面向商品真伪识别（Counterfeit Detection）的 ViT 工程化项目，覆盖 Baseline 对照、改进模型、可解释性可视化、消融分析与敏感性分析。

---

## 1. 项目亮点

- 面向真实业务场景：真假商品识别与风险筛查。
- 完整实验闭环：训练、评估、分析、可视化、报告。
- 模型体系完整：
  - Baseline：`ResNet50` / `EfficientNet-B0` / `ViT-B/16`
  - Improved：`LocalGlobalViT`
- 提供可解释性图谱：Grad-CAM、Attention、t-SNE、真/假对比。
- 已完成工程结构规范化：`models/`、`analysis/`、`visualization/`、`reports/`、`docs/guides/`。

---

## 2. 任务背景

在电商与供应链场景中，假冒伪劣商品识别不仅要求高准确率，还要求：

1. **可解释**：为什么判定为真/假，需要可视化证据；
2. **可复现**：训练和分析流程可重复；
3. **可维护**：目录结构与结果资产规范化，便于长期迭代。

本项目围绕上述目标设计。

---

## 3. 模型架构（矢量渲染）

下面是 Local-Global ViT 的架构示意图（SVG 矢量图，可无损缩放，适合论文/汇报/仓库展示）：

<p align="center">
  <img src="assets/figures/local_global_vit_architecture.svg" width="96%" alt="Local-Global ViT Architecture" />
</p>

### 架构要点

- `Patch Embedding`：将图像划分为 patch token 序列。
- `Local Token Selection`：基于重要性进行 Top-K 保留（如 `keep_ratio=0.25`）。
- `Local-Global Transformer`：融合全局依赖与局部细节关注。
- `Head`：输出真/假概率与置信度。

---

## 4. 方法与实验设计

### 4.1 Baseline

- ResNet50
- EfficientNet-B0
- ViT-B/16

### 4.2 Improved（A/B/C/D）

- **ExpA**：原生 ViT + 基础增强（基线）
- **ExpB**：原生 ViT + 强增强（Mixup/CutMix）
- **ExpC**：LocalGlobalViT + 基础增强
- **ExpD**：LocalGlobalViT + 强增强（最终方案）

---

## 5. 结果总览（来自当前仓库指标文件）

### 5.1 Baseline（best_val_acc）

| 模型 | best_val_acc |
|---|---:|
| ResNet50 | 95.08% |
| EfficientNet-B0 | 95.95% |
| ViT-B/16 | **96.81%** |

### 5.2 Improved（best_val_acc）

| 实验 | 模型设置 | best_val_acc |
|---|---|---:|
| ExpB | ViT + 强增强 | 94.80% |
| ExpC | LocalGlobalViT + 基础增强 | 94.70% |
| ExpD | LocalGlobalViT + 强增强 | **96.03%** |

> 注：你可以持续更新 `checkpoints/*_metrics.json`，并同步刷新此表格。

---

## 6. 可视化展示（建议放入仓库并在 README 直连）

### 6.1 Baseline 对比图

```markdown
![Baseline Accuracy](checkpoints/baseline/visualization_results/comparison/comparison_acc.png)
![Baseline Loss](checkpoints/baseline/visualization_results/comparison/comparison_loss.png)
```

### 6.2 可解释性图

```markdown
![GradCAM Comparison](checkpoints/improved/visualization_results/model_interpretability/comparison/real_vs_fake_gradcam_comparison.png)
![Attention Comparison](checkpoints/improved/visualization_results/model_interpretability/comparison/real_vs_fake_attention_comparison.png)
```

### 6.3 分析图（消融/敏感性）

```markdown
![Ablation](checkpoints/improved/visualization_results/ablation/experiment_abcd_comparison.png)
![Sensitivity](checkpoints/improved/visualization_results/sensitivity/sensitivity_tornado_chart.png)
```

---

## 7. 项目结构（重构后）

```text
proj/
├── improved/
│   ├── models/                    # 模型与训练组件
│   ├── visualization/             # 可解释性可视化脚本
│   ├── analysis/                  # 分析脚本
│   ├── reports/                   # 报告与图表生成
│   ├── docs/guides/               # 实验/部署文档
│   ├── train_improved_vit.py      # 主训练入口
│   └── train_optimal.py           # 最优配置入口
├── checkpoints/
│   ├── baseline/
│   │   └── visualization_results/
│   └── improved/
│       └── visualization_results/
├── assets/
│   └── figures/
│       └── local_global_vit_architecture.svg
├── requirements.txt
└── README.md
```

---

## 8. 环境安装

```bash
pip install -r requirements.txt
```

建议：`Python 3.9+`。

---

## 9. 快速开始

```bash
cd improved

# 训练最终推荐实验
python train_optimal.py

# 训练全部实验 A/B/C/D
python train_optimal.py --all

# 超参数分析
python run_hparam_analysis.py --mode both

# 消融实验
python ablation_study.py --experiment C
```

---

## 10. 可视化命令

```bash
cd improved
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_comparison.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --real-image path/to/real.jpg --fake-image path/to/fake.jpg
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --data-root <your_data_root> --val-dir test
```

---

## 11. 结果资产规范

- Baseline 图表：`checkpoints/baseline/visualization_results/`
- Improved 图表：`checkpoints/improved/visualization_results/`
  - `model_interpretability/`
  - `publication/`
  - `ablation/`
  - `sensitivity/`

---

## 12. GitHub 发布建议

1. 保持 README 中路径与命令可直接使用。
2. 大权重文件建议走 Release 或对象存储，不直接提交主仓库。
3. 推荐 Topics：
   - `vision-transformer`
   - `counterfeit-detection`
   - `pytorch`
   - `model-interpretability`

---

## 13. 免责声明

本项目用于研究与工程实践，请确保数据与部署符合相关法律法规及平台规范。
