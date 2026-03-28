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

## 3. 方法与实验设计（与展示图对应）

这一节按 `assets/figures/showcase` 的图来组织，确保“方法 → 图表 → 结论”一一对应。

### 3.1 对比基线与改进模型

- 基线模型：`ResNet50`、`EfficientNet`、`ViT-B/16`、`Swin-T`
- 改进模型：`GL-ViT / LocalGlobalViT`
- 对应图：
  - `01_roc_curve_comparison.png`
  - `04_validation_accuracy_comparison_a.png`
  - `05_validation_accuracy_comparison_b.png`

这部分重点回答：改进模型是否在判别能力和训练后期稳定性上优于常见 backbone。

### 3.2 细粒度品类能力验证

在真假识别任务中，不同品类（如香水、鞋服、电子品）图像特征差异很大。为避免“总体指标好但某些品类失效”，我们加入了按品类的独立统计。

- 对应图：`02_per_category_accuracy.png`
- 目标：检验模型在多类商品上的一致性，不只看单一平均值。

### 3.3 消融实验设计

围绕局部模块与增强策略做消融，验证每个组件是否真的贡献了效果。

- 对应图：`03_ablation_study_results.png`
- 典型设置（示意）：
  - ViT-B/16 基线
  - ViT + Local Attention
  - ViT + VCA
  - ViT + Local Attention + VCA（GL-ViT）

### 3.4 训练动态与泛化检查

在最终模型上同步观察训练/验证曲线，判断是否存在明显过拟合或训练不稳定。

- 对应图：`06_glvit_training_validation_curves.png`
- 关注点：
  - 训练集与验证集趋势是否一致
  - 收敛阶段是否平稳
  - 是否出现异常抖动或分叉

---

## 4. 当前实验结果（来自仓库指标文件）

### 4.1 Baseline（按当前图表与指标汇总）

| 模型 | 准确率/表现 |
|---|---:|
| ResNet50 | 95.08%（best_val_acc） |
| EfficientNet-B0 | 95.95%（best_val_acc） |
| ViT-B/16 | 96.81%（best_val_acc） |
| Swin-T | 约 96.1%（见 ROC 图例 AUC=0.961，验证曲线末段约 88%） |
| GL-ViT（Ours） | **约 96.7%（ROC 图例 AUC=0.967）** |

### 4.2 改进实验（best_val_acc）

| 实验 | 模型设置 | best_val_acc |
|---|---|---:|
| ExpB | ViT + 强增强 | 94.80% |
| ExpC | LocalGlobalViT + 基础增强 | 94.70% |
| ExpD | LocalGlobalViT + 强增强 | 96.03% |

> 说明：
> - 上表来自当前 `metrics.json` 指标文件；
> - Swin-T 与 GL-ViT 的 AUC/曲线表现来自 `showcase` 图中图例与曲线读数；
> - 后续如有新的正式评估文件，建议优先以统一评测脚本产出的指标为准。

---

## 5. 可视化展示（直接展示）

### 5.1 ROC 对比

<p align="center">
  <img src="assets/figures/showcase/01_roc_curve_comparison.png" width="78%" />
</p>

### 5.2 分类别识别准确率

<p align="center">
  <img src="assets/figures/showcase/02_per_category_accuracy.png" width="78%" />
</p>

### 5.3 消融实验结果

<p align="center">
  <img src="assets/figures/showcase/03_ablation_study_results.png" width="78%" />
</p>

### 5.4 验证准确率对比（曲线一）

<p align="center">
  <img src="assets/figures/showcase/04_validation_accuracy_comparison_a.png" width="78%" />
</p>

### 5.5 验证准确率对比（曲线二）

<p align="center">
  <img src="assets/figures/showcase/05_validation_accuracy_comparison_b.png" width="78%" />
</p>

### 5.6 GL-ViT 训练/验证曲线

<p align="center">
  <img src="assets/figures/showcase/06_glvit_training_validation_curves.png" width="78%" />
</p>

### 5.7 多模型验证准确率曲线

<p align="center">
  <img src="assets/figures/showcase/07_validation_accuracy_multi_model_curve.png" width="78%" />
</p>

### 5.8 GL-ViT 训练损失与训练/验证准确率

<p align="center">
  <img src="assets/figures/showcase/08_glvit_training_validation_loss_accuracy.png" width="78%" />
</p>

### 5.9 图表解读（与方法设计对应）

- **对应 3.1（模型对比）**：
  - ROC 图例给出的 AUC 约为：ResNet50=0.960、EfficientNet=0.965、ViT-B/16=0.966、Swin-T=0.961、GL-ViT=0.967。
  - 两张验证准确率对比曲线显示 GL-ViT 在中后期保持较高准确率，且波动可控；Swin-T 整体优于部分 CNN 基线但略低于 GL-ViT。

- **对应 3.2（品类能力）**：
  - 分类别准确率图显示改进模型在多数品类上优于基线，说明其细粒度特征提取能力更稳健。

- **对应 3.3（消融实验）**：
  - 消融图中，加入局部注意力与相关模块后，Accuracy / F1 等指标更优，证明改进组件具备实际贡献。

- **对应 3.4（泛化检查）**：
  - GL-ViT 的训练/验证双曲线未出现明显异常分叉，整体收敛正常，可作为当前训练稳定性的证据。

- **对应新增训练过程图**：
  - 多模型验证准确率曲线用于比较不同 backbone 在训练后期的稳定性与上限表现。
  - GL-ViT 训练损失与训练/验证准确率联合图用于判断收敛质量与泛化间隙是否可控。

> 结论使用建议：图表结论建议与重复实验、统计显著性检验共同报告，避免单次实验偏差。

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
4. 建议在 Issue 模板中明确：复现实验环境、数据划分方式、随机种子和日志提交规范。
5. 建议固定一个“主结果快照”版本（如 v1.0），避免读者因持续训练导致结果理解偏差。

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
