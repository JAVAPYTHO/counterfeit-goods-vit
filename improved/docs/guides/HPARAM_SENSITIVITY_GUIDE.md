# 超参数敏感性分析使用指南

## 📋 概述

本工具基于最终最优配置（实验D的优化版本）进行超参数敏感性分析，帮助您了解各个超参数对模型性能的影响。

## 🎯 分析的超参数

1. **学习率 (lr)**: 1e-5, 5e-5, 1e-4, 3e-4, 1e-3
2. **keep_ratio**: 0.05, 0.1, 0.25, 0.5
3. **标签平滑 (label_smoothing)**: 0.0, 0.05, 0.1, 0.2
4. **Mixup alpha**: 0.4, 0.8, 1.2
5. **CutMix alpha**: 0.5, 1.0, 1.5
6. **批次大小 (batch_size)**: 32, 64, 128
7. **权重衰减 (weight_decay)**: 1e-5, 1e-4, 1e-3

## 🚀 快速开始

### 1. 快速测试（单个超参数）

```bash
# 只分析学习率的敏感性（快速测试）
cd improved
python run_hparam_sensitivity.py --hparams lr --epochs 20
```

### 2. 分析多个超参数

```bash
# 分析学习率、keep_ratio和标签平滑
python run_hparam_sensitivity.py --hparams lr keep_ratio label_smoothing --epochs 30
```

### 3. 完整分析（所有超参数）

```bash
# 分析所有超参数（需要较长时间）
python run_hparam_sensitivity.py --epochs 50
```

### 4. 多次运行取平均（更稳定）

```bash
# 每个配置运行3次取平均
python hparam_sensitivity_analysis.py --n-runs 3 --epochs 50 --hparams lr keep_ratio
```

## 📊 输出结果

分析完成后，会在 `checkpoints/improved/hparam_sensitivity/` 目录下生成：

1. **sensitivity_results.json**: 原始结果数据（JSON格式）
2. **sensitivity_summary.csv**: 汇总表格（CSV格式）
3. **sensitivity_curves.png**: 敏感性曲线图
4. **sensitivity_report.md**: Markdown格式的详细报告

## 📈 结果解读

### 敏感性曲线图

- **蓝色实线**: 稳定准确率（最后30% epoch的平均值）
- **红色虚线**: 相对基准配置的变化
- **绿色虚线**: 基准配置的值

### 敏感性排名

报告中会按影响范围对超参数进行排序，帮助您识别：
- **最敏感的超参数**: 变化对性能影响最大
- **不敏感的超参数**: 可以在较大范围内调整

## ⚙️ 高级用法

### 自定义超参数范围

修改 `hparam_sensitivity_analysis.py` 中的 `hparam_ranges` 字典：

```python
self.hparam_ranges = {
    "lr": [1e-5, 5e-5, 1e-4, 3e-4, 1e-3],  # 自定义学习率范围
    "keep_ratio": [0.05, 0.1, 0.25, 0.5],  # 自定义keep_ratio范围
    # ... 其他超参数
}
```

### 修改基准配置

修改 `baseline_config` 字典以使用不同的基准配置：

```python
self.baseline_config = {
    "experiment": "D",
    "lr": 1e-4,
    "keep_ratio": 0.1,
    # ... 其他配置
}
```

## 💡 使用建议

1. **快速探索**: 先用少量epochs（20-30）快速测试所有超参数
2. **重点分析**: 识别出敏感的超参数后，增加epochs（50-100）进行详细分析
3. **多次运行**: 对于关键超参数，使用 `--n-runs 3` 获得更稳定的结果
4. **逐步分析**: 不要一次性分析所有超参数，可以分批进行

## ⏱️ 时间估算

- **单个超参数**（5个值，50 epochs）: 约2-3小时
- **所有超参数**（7个超参数，50 epochs）: 约14-21小时

建议：
- 先用少量epochs（20-30）快速扫描
- 然后对敏感的超参数进行详细分析

## 📝 示例

### 示例1: 快速测试学习率敏感性

```bash
python run_hparam_sensitivity.py --hparams lr --epochs 20
```

### 示例2: 详细分析关键超参数

```bash
python run_hparam_sensitivity.py \
    --hparams lr keep_ratio label_smoothing \
    --epochs 50 \
    --n-runs 3
```

### 示例3: 自定义输出目录

```bash
python hparam_sensitivity_analysis.py \
    --output-dir ../checkpoints/my_hparam_analysis \
    --epochs 30
```

## 🔍 故障排除

### 问题1: 内存不足

**解决方案**: 减小batch_size范围或使用更小的数据集

### 问题2: 训练时间过长

**解决方案**: 
- 减少epochs数量
- 只分析关键超参数
- 使用更小的数据集进行快速测试

### 问题3: 结果不稳定

**解决方案**: 
- 增加 `--n-runs` 参数（如 `--n-runs 3`）
- 增加训练epochs数量

## 📚 相关文档

- `COMPLETE_ANALYSIS_REPORT.md`: 完整实验分析报告
- `reports/generate_ablation_report.py`: 消融实验报告生成
- `train_final_optimal_config.py`: 最终最优配置训练脚本

## 🎓 学术用途

本工具生成的敏感性分析结果可以用于：
- 论文中的超参数敏感性分析章节
- 证明模型对超参数选择的鲁棒性
- 指导实际应用中的超参数调优

---

**生成时间**: 2024年
**版本**: 1.0
