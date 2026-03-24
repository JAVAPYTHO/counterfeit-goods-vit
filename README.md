# 基于 Vision Transformer 的假冒伪劣商品识别

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-Local--Global%20ViT-0EA5E9?style=flat-square" />
  <img src="https://img.shields.io/badge/Task-Counterfeit%20Detection-10B981?style=flat-square" />
</p>

这个项目聚焦于**假冒伪劣商品识别**。核心思路是在 ViT 基础上做局部-全局注意力建模，让模型不仅能给出“真/假”判断，还能给出可解释的视觉证据（Attention / Grad-CAM / t-SNE）。

---

## 1. 我们具体做了什么

- 做了 Baseline 对照：`ResNet50`、`EfficientNet-B0`、`ViT-B/16`
- 实现了改进模型：`LocalGlobalViT`
- 做了完整实验链路：训练、评估、消融、敏感性分析
- 做了可解释性可视化：注意力图、热力图、真伪对比图、特征分布图
- 对工程目录做了规范化重构，便于后续长期维护和 GitHub 展示

---

## 2. 模型架构图（矢量图）

### 2.1 Local-Global ViT 架构

<p align="center">
  <img src="assets/figures/local_global_vit_architecture.svg" width="96%" alt="Local-Global ViT Architecture" />
</p>

这个版本的架构图是 SVG 矢量格式，适合直接用于 README、汇报或论文草图。

### 2.2 项目流程总览（从数据到产出）

<p align="center">
  <img src="assets/figures/project_pipeline.svg" width="96%" alt="Project Pipeline" />
</p>

---

## 3. 方法与实验设计

### Baseline
- ResNet50
- EfficientNet-B0
- ViT-B/16

### Improved（A/B/C/D）
- **ExpA**：原生 ViT + 基础增强（基线）
- **ExpB**：原生 ViT + 强增强（Mixup/CutMix）
- **ExpC**：LocalGlobalViT + 基础增强
- **ExpD**：LocalGlobalViT + 强增强（最终方案）

---

## 4. 当前实验结果（来自仓库指标文件）

### 4.1 Baseline（best_val_acc）

| 模型 | best_val_acc |
|---|---:|
| ResNet50 | 95.08% |
| EfficientNet-B0 | 95.95% |
| ViT-B/16 | **96.81%** |

### 4.2 Improved（best_val_acc）

| 实验 | 模型设置 | best_val_acc |
|---|---|---:|
| ExpB | ViT + 强增强 | 94.80% |
| ExpC | LocalGlobalViT + 基础增强 | 94.70% |
| ExpD | LocalGlobalViT + 强增强 | **96.03%** |

> 说明：这些数字会随着你继续训练而变化，建议每次里程碑更新 README 的结果表。

---

## 5. 可视化展示（直接展示）

### 5.1 Baseline 对比

<p align="center">
  <img src="checkpoints/baseline/visualization_results/comparison/comparison_acc.png" width="48%" />
  <img src="checkpoints/baseline/visualization_results/comparison/comparison_loss.png" width="48%" />
</p>

### 5.2 可解释性对比（真货 vs 假货）

<p align="center">
  <img src="checkpoints/improved/visualization_results/model_interpretability/comparison/real_vs_fake_gradcam_comparison.png" width="48%" />
  <img src="checkpoints/improved/visualization_results/model_interpretability/comparison/real_vs_fake_attention_comparison.png" width="48%" />
</p>

### 5.3 分析图（消融 / 敏感性）

<p align="center">
  <img src="checkpoints/improved/visualization_results/ablation/experiment_abcd_comparison.png" width="48%" />
  <img src="checkpoints/improved/visualization_results/sensitivity/sensitivity_tornado_chart.png" width="48%" />
</p>

---

## 6. 项目结构（重构后）

```text
proj/
├── improved/
│   ├── models/                    # 模型与训练核心组件
│   ├── visualization/             # 可解释性可视化脚本
│   ├── analysis/                  # 分析脚本
│   ├── reports/                   # 报告与图表生成
│   ├── docs/guides/               # 实验、部署、调参文档
│   ├── train_improved_vit.py
│   └── train_optimal.py
├── checkpoints/
│   ├── baseline/
│   │   └── visualization_results/
│   └── improved/
│       └── visualization_results/
├── assets/
│   └── figures/
│       ├── local_global_vit_architecture.svg
│       └── project_pipeline.svg
├── requirements.txt
└── README.md
```

---

## 7. 环境安装

```bash
pip install -r requirements.txt
```

建议 Python 版本：`3.9+`

---

## 8. 快速开始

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

### 8.1 三步复现（最常用）

```bash
# 1) 训练最佳实验
cd improved && python train_optimal.py

# 2) 生成对比分析
python analyze_training_results.py

# 3) 生成可解释性对比图
python visualization/visualize_comparison.py \
  --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth \
  --real-image path/to/real.jpg \
  --fake-image path/to/fake.jpg
```

---

## 9. 可视化命令

```bash
cd improved
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_comparison.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --real-image path/to/real.jpg --fake-image path/to/fake.jpg
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --data-root <your_data_root> --val-dir test
```

---

## 10. 结果资产规范

- Baseline 图表：`checkpoints/baseline/visualization_results/`
- Improved 图表：`checkpoints/improved/visualization_results/`
  - `model_interpretability/`
  - `publication/`
  - `ablation/`
  - `sensitivity/`

---

## 11. 使用与发布建议

1. 如果仓库准备公开，建议把大模型权重放到 Release 或对象存储，README 保留下载链接。
2. 每次核心实验更新后，同步更新结果表和展示图，保持主页信息一致。
3. 建议配置 GitHub Topics：`vision-transformer`、`counterfeit-detection`、`model-interpretability`、`pytorch`。

---

## 12. Roadmap

- [x] Baseline/Improved 训练流程打通
- [x] 可解释性可视化（Attention / Grad-CAM / t-SNE）
- [x] 结果资产目录规范化
- [ ] 自动化实验报告汇总（单命令导出）
- [ ] 更完整的部署样例（API + 推理性能基准）

---

## 13. Citation

如果这个项目对你的研究或工程有帮助，欢迎引用（可按需替换作者与年份）：

```text
@misc{localglobalvit_counterfeit_2026,
  title={Counterfeit Commodity Recognition with Local-Global Vision Transformer},
  author={Project Contributors},
  year={2026},
  howpublished={\url{https://github.com/JAVAPYTHO/vit}}
}
```

---

## 14. 免责声明

本项目用于研究与工程实践，请确保数据使用与部署符合相关法律法规及平台规范。
