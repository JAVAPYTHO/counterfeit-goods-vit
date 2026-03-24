# 实验指南：消融实验与超参数敏感性分析

本文档详细介绍如何运行消融实验和超参数敏感性分析，用于证明改进点的有效性。

> **注意**: 基础使用请参考 `README.md`

---

## 📊 实验设计

### 实验A/B/C/D对比（消融实验设计）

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

### 消融实验

系统化测试各个组件的贡献：
- 移除Mixup/CutMix
- 移除对比损失
- 移除标签平滑
- 不同的keep_ratio和local_blocks
- 不同的学习率

### 超参数敏感性分析

分析关键超参数对性能的影响：
- **Patch Size**: 16x16 vs 32x32
- **Encoder Layers**: 6层 vs 12层

---

## 🚀 快速开始

### 1. 训练实验A/B/C/D（对比实验）

```bash
cd improved

# 训练实验A（基线）
python train_optimal.py --experiment A

# 训练实验B（数据增强）
python train_optimal.py --experiment B

# 训练实验C（局部注意力）
python train_optimal.py --experiment C

# 训练实验D（最终最佳模型，推荐）
python train_optimal.py --experiment D

# 或者一次性训练所有实验（串行）
python train_optimal.py --all
```

**输出结果**:
- 模型检查点: `../checkpoints/improved/{model_name}_best.pth`
- 训练历史: `../checkpoints/improved/{model_name}_history.json`
- 评估指标: `../checkpoints/improved/{model_name}_metrics.json`
- 训练曲线: `../checkpoints/improved/{model_name}_loss.png`, `{model_name}_acc.png`
- 混淆矩阵: `../checkpoints/improved/{model_name}_cm.png`

---

### 2. 运行消融实验

消融实验用于证明各个组件的有效性。

#### 实验C/D的消融实验（推荐）

```bash
# 完整消融实验（实验C）
python ablation_study.py --experiment C

# 完整消融实验（实验D，最终最佳模型）
python ablation_study.py --experiment D

# 快速模式（减少实验数量，用于快速测试）
python ablation_study.py --experiment C --quick
```

**消融实验包括**:
1. `baseline_full`: 完整配置（基线）
2. `no_mixup`: 移除Mixup
3. `no_cutmix`: 移除CutMix
4. `no_mixup_cutmix`: 移除Mixup和CutMix
5. `no_contrastive`: 移除对比损失
6. `no_label_smoothing`: 移除标签平滑
7. `keep_ratio_0.1/0.5`: 不同的keep_ratio
8. `local_blocks_1/3`: 不同的local_blocks
9. `no_strong_aug`: 移除强数据增强
10. `lr_1e-4/1e-3`: 不同的学习率

**输出结果**:
- 消融实验结果: `../checkpoints/improved/ablation/ablation_results.json`
- 每个实验的检查点和指标

#### 实验A/B的消融实验

```bash
# 实验A的消融实验
python ablation_study.py --experiment A

# 实验B的消融实验
python ablation_study.py --experiment B
```

---

### 3. 超参数敏感性分析

分析Patch Size和Encoder Layers对模型性能的影响。

#### 一键运行（推荐）

```bash
# 运行扫描 + 分析（自动生成可视化）
python run_hparam_analysis.py --mode both
```

#### 分步运行

```bash
# 步骤1: 运行超参数扫描
python run_hparam_analysis.py --mode sweep

# 步骤2: 分析结果（生成可视化）
python run_hparam_analysis.py --mode analyze
```

**扫描配置**:
- Patch Size: 16x16, 32x32
- Encoder Layers: 6, 12
- 实验: A, C
- 总共8个配置组合

**输出结果**:
- 扫描历史文件: `../checkpoints/improved/sweep_exp*_patch*_L*_history.json`
- 可视化图表:
  - `hparam_analysis/patch_size_sensitivity.png` - Patch Size敏感性分析
  - `hparam_analysis/layer_sensitivity.png` - Encoder Layers敏感性分析
- 汇总表格: `hparam_analysis/hparam_sweep_summary.md`

---

## 📈 结果分析

### 实验对比

训练完实验A/B/C/D后，可以对比结果：

```bash
# 查看训练历史
cat ../checkpoints/improved/vit_b16_expA_history.json
cat ../checkpoints/improved/vit_b16_expB_history.json
cat ../checkpoints/improved/local_global_vit_expC_history.json
cat ../checkpoints/improved/local_global_vit_expD_history.json

# 查看评估指标
cat ../checkpoints/improved/vit_b16_expA_metrics.json
cat ../checkpoints/improved/vit_b16_expB_metrics.json
cat ../checkpoints/improved/local_global_vit_expC_metrics.json
cat ../checkpoints/improved/local_global_vit_expD_metrics.json
```

### 消融实验结果

```bash
# 查看消融实验结果
cat ../checkpoints/improved/ablation/ablation_results.json
```

结果包含每个消融实验的最佳验证准确率，可以对比：
- 移除某个组件后性能下降多少
- 哪些组件贡献最大

### 超参数敏感性分析

查看生成的Markdown表格和可视化图表：

```bash
# 查看汇总表格
cat ../checkpoints/improved/hparam_analysis/hparam_sweep_summary.md

# 查看可视化图表（需要图片查看器）
# hparam_analysis/patch_size_sensitivity.png
# hparam_analysis/layer_sensitivity.png
```

---

## 🔧 自定义配置

### 修改消融实验配置

编辑 `ablation_study.py` 中的 `get_ablation_configs_for_experiment_c()` 函数，添加或修改消融实验配置。

### 修改超参数扫描范围

编辑 `run_hparam_analysis.py` 中的 `configs` 列表，修改要扫描的超参数组合。

### 使用自定义配置文件

```bash
# 使用自定义YAML配置运行消融实验
python ablation_study.py --experiment C --config configs/custom_config.yaml
```

---

## 📝 论文写作建议

### 实验A/B/C/D对比部分

1. **表格**: 对比三个实验的准确率、F1分数、AUC等指标
2. **曲线图**: 展示训练曲线（loss和accuracy）
3. **结论**: 
   - 实验B相比A的提升 → 证明数据增强的有效性
   - 实验C相比B的提升 → 证明局部注意力模块的有效性

### 消融实验部分

1. **表格**: 列出所有消融实验的结果
2. **柱状图**: 对比移除不同组件后的性能变化
3. **结论**: 
   - 哪些组件贡献最大
   - 移除某个组件后性能下降多少

### 超参数敏感性分析部分

1. **表格**: Patch Size和Encoder Layers的组合结果
2. **可视化图表**: 使用生成的sensitivity图表
3. **结论**:
   - Patch Size的影响：16x16 vs 32x32
   - Encoder Layers的影响：6层 vs 12层
   - 最优配置选择

---

## ⚠️ 注意事项

1. **训练时间**: 
   - 完整训练可能需要数小时到数天
   - 建议先用小数据集（train_sample）快速测试
   - 使用 `--quick` 模式减少epochs

2. **显存要求**:
   - 实验C（LocalGlobalViT）需要更多显存
   - 如果显存不足，减小batch_size

3. **数据路径**:
   - 确保数据路径正确（默认: `../假冒`）
   - 训练集: `train` 或 `train_sample`
   - 验证集: `test`

4. **结果保存**:
   - 所有结果保存在 `../checkpoints/improved/` 目录
   - 建议定期备份重要结果

---

## 🎯 快速测试流程

如果想快速验证功能是否正常：

```bash
# 1. 快速训练实验C（少量epochs）
python train_improved_vit.py --experiment C --epochs 5 --pretrained --use-amp --metrics --plot

# 2. 快速消融实验（只运行前5个）
python ablation_study.py --experiment C --quick

# 3. 超参数扫描（使用小数据集和少量epochs）
# 修改 run_hparam_analysis.py 中的配置，使用 train_sample 和 epochs=5
python run_hparam_analysis.py --mode both
```

---

生成时间：2024年

