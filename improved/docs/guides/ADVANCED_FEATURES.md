# 高级功能使用指南（可选功能）

本文档介绍项目中的可选高级功能：EMA、置信度校准、TTA、难例挖掘等。

> **注意**: 这些功能是可选的，基础训练不需要。主要用于进一步优化模型性能。

## 📋 功能列表

1. **EMA (Exponential Moving Average)** - 指数移动平均，提升模型性能
2. **置信度校准 (Confidence Calibration)** - 校准模型输出的置信度
3. **TTA (Test Time Augmentation)** - 测试时增强，提升推理稳定性
4. **难例挖掘 (Hard Example Mining)** - 针对长尾类别和难分类样本
5. **类别平衡采样 (Class Balanced Sampling)** - 处理类别不平衡

## 🚀 快速开始

### 1. EMA训练

EMA在训练时维护模型参数的平滑版本，通常能提升0.5-1%的准确率。

#### 使用方法

```bash
# 训练时启用EMA
python improved/train_improved_vit.py \
    --experiment C \
    --use-ema \
    --ema-decay 0.9999 \
    --pretrained \
    --use-amp
```

#### 代码示例

```python
from improved.ema import EMA

# 创建EMA
ema = EMA(model, decay=0.9999, device=device)

# 训练循环中
for epoch in range(epochs):
    # ... 训练代码 ...
    optimizer.step()
    
    # 更新EMA
    ema.update()

# 保存时使用EMA权重
ema.apply_shadow()  # 应用EMA权重
torch.save(model.state_dict(), 'model_ema.pth')
ema.restore()  # 恢复原始权重继续训练
```

### 2. 置信度校准

校准模型输出的置信度，使其更准确地反映预测的正确性。

#### 使用方法

```bash
# 训练后自动校准
python improved/train_improved_vit.py \
    --experiment C \
    --calibrate \
    --pretrained
```

校准器会自动保存为 `*_calibrator.pth` 文件。

#### 代码示例

```python
from improved.calibration import TemperatureScaling, calibrate_model

# 方法1：自动校准（推荐）
calibrator = calibrate_model(model, val_loader, device)

# 方法2：手动校准
calibrator = TemperatureScaling()
calibrator.calibrate(val_logits, val_labels)

# 使用校准器
calibrated_logits = calibrator(logits)
calibrated_probs = calibrator.predict_proba(logits)
```

### 3. TTA (测试时增强)

在推理时对输入图像进行多种变换，然后平均预测结果，提升稳定性。

#### Web应用中使用

```bash
# 启动Web服务
python web/app.py

# 前端请求时添加参数
# POST /api/predict
# FormData: image=xxx.jpg, use_tta=true
```

#### 代码示例

```python
from improved.tta import TTA

# 创建TTA预测器
tta = TTA(
    model, 
    device, 
    use_flip=True,      # 水平翻转
    use_rotation=False, # 旋转（可选）
    use_color_jitter=False  # 颜色抖动（可选）
)

# 使用TTA预测
logits, probs = tta.predict(image_tensor)
pred_class = logits.argmax(dim=1).item()
confidence = probs[0, pred_class].item()
```

### 4. 难例挖掘

自动识别和重点关注难分类样本，提升模型在困难样本上的性能。

#### 代码示例

```python
from improved.hard_example_mining import HardExampleMiner

# 创建难例挖掘器
miner = HardExampleMiner(model, device, top_k=100, threshold=0.5)

# 找到难例
hard_examples = miner.find_hard_examples(train_loader)

# 使用难例进行额外训练
for idx in hard_examples:
    # 重点训练这些样本
    pass
```

### 5. 类别平衡采样

针对长尾分布，为少数类别分配更高采样权重。

#### 代码示例

```python
from improved.hard_example_mining import ClassBalancedSampler
from torch.utils.data import DataLoader

# 创建平衡采样器
sampler = ClassBalancedSampler(train_dataset)

# 使用采样器创建DataLoader
weighted_sampler = sampler.get_sampler()
train_loader = DataLoader(
    train_dataset, 
    batch_size=32, 
    sampler=weighted_sampler
)
```

## 📊 完整训练示例

### 使用所有高级功能训练模型

```bash
python improved/train_improved_vit.py \
    --experiment C \
    --pretrained \
    --use-amp \
    --use-ema \
    --ema-decay 0.9999 \
    --calibrate \
    --metrics \
    --plot \
    --early-stop
```

### 训练后使用TTA推理

```python
import torch
from improved.model_local_vit import LocalGlobalViT
from improved.tta import TTA
from improved.calibration import TemperatureScaling

# 加载模型
checkpoint = torch.load('checkpoints/improved/local_global_vit_expC_best.pth')
model = LocalGlobalViT(...)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# 加载校准器（如果存在）
calibrator = None
if 'calibrator' in checkpoint:
    calibrator = TemperatureScaling()
    calibrator.load_state_dict(checkpoint['calibrator'])

# 创建TTA预测器
tta = TTA(model, device, use_flip=True)

# 预测
logits, probs = tta.predict(image_tensor)
```

## 🎯 性能提升预期

根据文献和实验，这些功能的预期提升：

| 功能 | 预期提升 | 适用场景 |
|------|----------|----------|
| EMA | +0.5-1% | 所有场景 |
| 置信度校准 | 提升ECE指标 | 需要可靠置信度 |
| TTA | +0.5-2% | 推理时可用 |
| 难例挖掘 | +1-3% | 长尾分布 |
| 类别平衡采样 | +2-5% | 类别不平衡严重 |

## 📝 注意事项

1. **EMA**: 
   - 会增加少量内存开销（保存影子参数）
   - 训练速度几乎不受影响
   - 建议decay设置为0.999-0.9999

2. **置信度校准**:
   - 需要单独的校准集（或使用验证集）
   - 校准后置信度更准确，但准确率不变
   - 校准器需要和模型一起保存和加载

3. **TTA**:
   - 会增加推理时间（N倍，N=变换数量）
   - 通常使用2-5种变换即可
   - 适合对准确率要求高的场景

4. **难例挖掘**:
   - 需要额外的计算开销
   - 适合类别不平衡或困难样本多的场景
   - 可以结合Focal Loss使用

5. **类别平衡采样**:
   - 会增加训练时间（需要replacement采样）
   - 适合类别分布严重不平衡的场景
   - 可以结合class_weights使用

## 🔧 演示脚本

运行演示脚本查看各功能的使用：

```bash
# 演示所有功能
python improved/advanced_features_demo.py --demo all

# 演示特定功能
python improved/advanced_features_demo.py --demo ema
python improved/advanced_features_demo.py --demo calibration
python improved/advanced_features_demo.py --demo tta
```

## 📚 参考文献

- EMA: [Mean teachers are better role models](https://arxiv.org/abs/1703.01780)
- Temperature Scaling: [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- TTA: [Test-Time Augmentation](https://arxiv.org/abs/1711.00165)
- Hard Example Mining: [Training Region-based Object Detectors with Online Hard Example Mining](https://arxiv.org/abs/1604.03540)



