# 改进实验使用指南

本文档介绍改进实验的训练、超参数分析和可视化功能。

---

## 🚀 快速开始

### 1. 训练模型（最优参数）

```bash
cd improved

# 训练实验D（推荐，最终最佳模型，自动生成可视化）
python train_optimal.py

# 训练所有实验（A/B/C/D，串行，自动生成可视化）
python train_optimal.py --all

# 训练所有实验（并行，需要4个或更多GPU）
python train_optimal.py --all --parallel
```

**自动生成的可视化文件**（训练完成后）:
- `{model_name}_exp{exp}_loss.png` - Loss曲线
- `{model_name}_exp{exp}_acc.png` - Accuracy曲线
- `{model_name}_exp{exp}_cm.png` - 混淆矩阵（需要--metrics）
- `{model_name}_exp{exp}_metrics.json` - 评估指标（需要--metrics）

### 2. 超参数敏感性分析

```bash
python run_hparam_analysis.py --mode both
```

### 3. 消融实验

```bash
# 运行实验C的消融实验
python ablation_study.py --experiment C
```

### 4. 真货/假货对比可视化

```bash
python visualization/visualize_comparison.py \
    --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth \
    --real-image ../假冒/test/real_sample.jpg \
    --fake-image ../假冒/test/fake_sample.jpg \
    --output-dir ../checkpoints/improved/visualization_results/model_interpretability/comparison
```

---

## 📊 消融实验说明

### 实验设计（用于证明改进的有效性）

| 实验 | 模型架构 | 数据增强 | 说明 |
|------|---------|---------|------|
| **实验A** | 原生ViT | 标准增强 | **基线模型**，用于对比 |
| **实验B** | 原生ViT | Mixup/CutMix + 强增强 | 测试**数据增强**的效果 |
| **实验C** | LocalGlobalViT（局部注意力） | 标准增强（与A相同） | 测试**局部注意力模块**的效果 |
| **实验D** | LocalGlobalViT（局部注意力） | Mixup/CutMix + 强增强 | **最终最佳模型**，结合架构改进和数据增强 |

**消融实验逻辑**：
- 实验A：基线，作为对比基准
- 实验B：只添加数据增强，验证数据增强的有效性
- 实验C：只添加局部注意力模块，验证局部注意力的有效性（使用与A相同的数据增强，确保公平对比）
- 实验D：结合局部注意力模块和强数据增强，预期达到最佳性能

### 最优参数配置

**模型架构**:
- Patch Size: 16x16
- Encoder Layers: 12
- Keep Ratio: 0.25（实验C/D）
- Local Blocks: 2（实验C/D）

**训练超参数**:
- 学习率: 3e-4（AdamW优化器）
- 权重衰减: 1e-4
- 批次大小: 32
- 标签平滑: 0.1
- Warmup: 5 epochs
- 早停: 启用（patience=10）

---

## 🎨 可视化工具

### 1. Grad-CAM可视化
```bash
python visualization/visualize_gradcam.py \
    --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth \
    --images ../假冒/test/sample1.jpg ../假冒/test/sample2.jpg \
    --output-dir ../checkpoints/improved/visualization_results/model_interpretability/gradcam
```

### 2. Attention可视化
```bash
python visualization/visualize_attention.py \
    --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth \
    --images ../假冒/test/sample1.jpg \
    --output-dir ../checkpoints/improved/visualization_results/model_interpretability/attention
```

### 3. 真货/假货对比可视化（推荐）
```bash
python visualization/visualize_comparison.py \
    --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth \
    --real-image ../假冒/test/real_sample.jpg \
    --fake-image ../假冒/test/fake_sample.jpg \
    --output-dir ../checkpoints/improved/visualization_results/model_interpretability/comparison \
    --method both
```

### 4. t-SNE特征分布可视化
```bash
python visualization/visualize_tsne.py \
    --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth \
    --data-root ../假冒 \
    --val-dir test \
    --output-dir ../checkpoints/improved/visualization_results/model_interpretability/tsne
```

---

## 📝 文件说明

### 核心文件
- `train_improved_vit.py` - 主训练脚本（支持A/B/C）
- `train_optimal.py` - 使用最优参数训练（支持--all训练所有实验）
- `models/model_local_vit.py` - LocalGlobalViT模型定义
- `models/losses.py` - 损失函数
- `models/metrics.py` - 评估指标
- `models/data_augmentation.py` - 数据增强

### 分析工具
- `run_hparam_analysis.py` - 超参数敏感性分析
- `analyze_hparam_sweep.py` - 超参数分析工具
- `ablation_study.py` - 消融实验自动化
- `statistical_test.py` - 统计显著性检验

### 可视化工具（`visualization/`）
- `visualization/visualize_gradcam.py` - Grad-CAM可视化
- `visualization/visualize_attention.py` - Attention可视化
- `visualization/visualize_comparison.py` - 真货/假货对比可视化
- `visualization/visualize_tsne.py` - t-SNE特征分布可视化

---

## 🔧 参数调整建议

### 如果显存不足
- 减小 `--batch-size` (如 16 或 8)
- 减小 `--image-size` (如 192)

### 如果训练时间过长
- 减少 `--epochs` (如 30)
- 使用 `train_sample` 小样本数据集

### 如果过拟合严重
- 增加 `--weight-decay` (如 5e-4)
- 增加 `--label-smoothing` (如 0.2)

---

## 📚 详细文档

- `FEATURES_SUMMARY.md` - 完整功能说明
- `VISUALIZATION_SUMMARY.md` - 可视化功能详细说明
- `docs/guides/EXPERIMENT_GUIDE.md` - 实验使用指南
- `docs/guides/DEPLOYMENT_GUIDE.md` - 模型部署指南（ONNX导出、量化）
- `SYSTEM_ANALYSIS.md` - 系统完整性分析与改进建议

---

## 🚀 模型部署

### ONNX导出和量化
```bash
# 导出ONNX模型
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --export-onnx \
    --benchmark

# 动态量化
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --quantize-dynamic \
    --benchmark
```

详细使用说明请参考 `docs/guides/DEPLOYMENT_GUIDE.md`

---

生成时间：2024年
