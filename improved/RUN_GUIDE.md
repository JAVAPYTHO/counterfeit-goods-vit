# Improved模型运行指南

> **口径提醒**：本文示例命令中的 `--epochs 50`、`--lr 3e-4` 属于早期示例参数。`experiment_config.py` 中默认配置为 150 epochs（A/B 2e-4、C 1.5e-4、D 3e-4），论文表 5-0 为 50 epochs / 1e-4。报告与写作时请注明采用哪一套口径，完整差异见根目录 `README.md` 第 4.5 节。

## 快速开始

### 1. 运行单个实验

**实验A（原生ViT）：**
```bash
python train_improved_vit.py --experiment A --pretrained --use-amp --metrics --plot
```

**实验B（ViT + 数据增强）：**
```bash
python train_improved_vit.py --experiment B --pretrained --use-amp --metrics --plot --mixup-alpha 0.8 --cutmix-alpha 1.0
```

**实验C（LocalGlobalViT）：**
```bash
python train_improved_vit.py --experiment C --pretrained --use-amp --metrics --plot --keep-ratio 0.25 --local-blocks 2
```

### 2. 运行所有实验（自动）

```bash
python run_experiments.py --experiments A B C --epochs 50
```

### 3. 生成对比分析

如果已经训练了实验，可以直接生成对比分析：

```bash
python analyze_training_results.py
```

这会生成 `../checkpoints/improved/experiments_comparison.png` 对比图。

## 实验配置说明

### 实验A：基线模型
- **模型**: 原生ViT-B/16
- **数据增强**: 基础增强（RandomResizedCrop, HorizontalFlip, ColorJitter）
- **损失函数**: CrossEntropyLoss
- **目的**: 作为基线对比

### 实验B：数据增强实验
- **模型**: 原生ViT-B/16（与A相同）
- **数据增强**: 
  - 强增强（Albumentations或强化torchvision）
  - Mixup (alpha=0.8)
  - CutMix (alpha=1.0)
  - RandomErasing
- **损失函数**: CrossEntropyLoss with Label Smoothing (0.1)
- **目的**: 验证数据增强的有效性

### 实验C：架构改进实验
- **模型**: LocalGlobalViT（局部-全局注意力）
- **数据增强**: 与实验A相同（基础增强）
- **损失函数**: CrossEntropyLoss
- **目的**: 验证架构改进的有效性

## 输出文件

训练完成后，会在 `../checkpoints/improved/` 目录下生成：

### 每个实验的文件：
- `{model_name}_exp{experiment}_best.pth` - 最佳模型权重
- `{model_name}_exp{experiment}_history.json` - 训练历史
- `{model_name}_exp{experiment}_metrics.json` - 评估指标
- `{model_name}_exp{experiment}_loss.png` - 损失曲线
- `{model_name}_exp{experiment}_acc.png` - 准确率曲线
- `{model_name}_exp{experiment}_cm.png` - 混淆矩阵

### 对比分析文件：
- `experiments_comparison.png` - 所有实验的对比图

> **注意**：上述文件是训练运行产物。仓库 `checkpoints/` 目前仅含 `.gitkeep`，**未提交任何 `*_metrics.json` 或权重文件**，所以根 README 表 5-1 / 5-2 的指标不能当作“仓库内可验证的复现结果”。

## 参数说明

### 常用参数：
- `--experiment`: 实验类型 (A/B/C/D)
- `--epochs`: 训练轮数（示例常用 50；配置驱动时默认 150，见 `experiment_config.py`）
- `--batch-size`: 批次大小（默认自动调整）
- `--lr`: 学习率（示例常用 3e-4；配置为 A/B 2e-4、C 1.5e-4、D 3e-4）
- `--pretrained`: 使用ImageNet预训练权重（代码实际加载 `ViT_B_16_Weights.IMAGENET1K_V1`，即 ImageNet-1k）
- `--use-amp`: 使用混合精度训练
- `--metrics`: 计算详细指标（F1, AUC等）
- `--plot`: 生成可视化图表
- `--early-stop`: 启用早停
- `--early-stop-patience`: 早停耐心值（默认10）

### 实验B专用参数：
- `--mixup-alpha`: Mixup参数（默认0.8）
- `--cutmix-alpha`: CutMix参数（默认1.0）

### 实验C专用参数：
- `--keep-ratio`: 局部token保留比例（默认0.25）
- `--local-blocks`: 局部注意力层数（默认2）

## 检查实验状态

查看已训练的实验：

```bash
# 检查文件是否存在
ls ../checkpoints/improved/*exp*.json
```

## 常见问题

### 1. 实验B缺少历史文件
如果实验B只有模型文件但没有历史文件，需要重新训练：

```bash
python train_improved_vit.py --experiment B --pretrained --use-amp --metrics --plot
```

### 2. 中文字体警告
如果看到中文字体警告，不影响功能，图表中的中文可能显示为方块。可以忽略或安装中文字体。

### 3. GPU内存不足
如果遇到OOM错误：
- 减小 `--batch-size`
- 使用 `--no-compile` 禁用torch.compile
- 减小 `--image-size`

## 完整示例

训练所有实验并生成对比：

```bash
# 1. 训练实验A
python train_improved_vit.py --experiment A --pretrained --use-amp --metrics --plot --epochs 50

# 2. 训练实验B
python train_improved_vit.py --experiment B --pretrained --use-amp --metrics --plot --epochs 50 --mixup-alpha 0.8 --cutmix-alpha 1.0

# 3. 训练实验C
python train_improved_vit.py --experiment C --pretrained --use-amp --metrics --plot --epochs 50 --keep-ratio 0.25 --local-blocks 2

# 4. 生成对比分析
python analyze_training_results.py
```

## 可视化功能

### 1. 注意力可视化
```bash
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --image path/to/image.jpg
```

### 2. Grad-CAM可视化
```bash
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --image path/to/image.jpg
```

### 3. 真货假货对比
```bash
python visualization/visualize_comparison.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --real-image path/to/real.jpg --fake-image path/to/fake.jpg
```

### 4. t-SNE可视化
```bash
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --data-root ../假冒 --val-dir test
```
