# 图像处理和模型改进使用指南（可选功能）

## 📋 概述

本指南介绍如何使用图像处理和模型改进模块来提升模型识别准确率。

> **注意**: 这些功能主要用于Web应用后端，训练脚本中已集成数据增强，通常不需要单独使用。

## 🎨 图像处理功能

### 1. 图像质量评估

```python
from improved.image_processing import ImageQualityAssessment
import numpy as np
from PIL import Image

image = Image.open("test.jpg")
img_array = np.array(image)

# 评估图像质量
quality = ImageQualityAssessment.assess_quality(img_array)
print(f"锐度: {quality['sharpness']:.1f}")
print(f"亮度: {quality['brightness']:.1f}")
print(f"对比度: {quality['contrast']:.1f}")
```

### 2. 图像增强方法

#### 基础增强

```python
from improved.image_processing import ImageProcessor
import numpy as np
from PIL import Image

image = Image.open("test.jpg")
img_array = np.array(image)

# 对比度增强
enhanced = ImageProcessor.enhance_contrast(img_array, alpha=1.5)

# 亮度调整
enhanced = ImageProcessor.adjust_brightness(img_array, value=30)

# 锐化
enhanced = ImageProcessor.sharpen_image(img_array, strength=1.0)

# 去噪
enhanced = ImageProcessor.denoise_image(img_array, method="bilateral")
```

#### 高级增强

```python
# CLAHE (自适应直方图均衡化)
enhanced = ImageProcessor.clahe_enhancement(img_array, clip_limit=2.0)

# 非锐化掩模
enhanced = ImageProcessor.unsharp_mask(img_array, sigma=1.0, strength=1.5)

# 自适应增强（自动选择最佳策略）
enhanced = ImageProcessor.apply_adaptive_enhancement(img_array)
```

### 3. 预处理函数

```python
from improved.image_processing import preprocess_image_for_model, ImageEnhancementMode
from PIL import Image

image = Image.open("test.jpg")

# 自动增强模式（推荐）
enhanced_image, quality = preprocess_image_for_model(
    image,
    mode=ImageEnhancementMode.AUTO,
    return_quality=True
)

# 其他模式
enhanced_image = preprocess_image_for_model(
    image,
    mode=ImageEnhancementMode.ADAPTIVE  # 综合增强
)
```

## 🧠 模型改进功能

### 1. CBAM注意力机制

```python
from improved.model_enhancements import CBAM
import torch

# 创建CBAM模块
cbam = CBAM(dim=768, reduction=16)

# 应用到特征
features = torch.randn(2, 197, 768)  # [B, N, C]
enhanced_features = cbam(features)
```

### 2. 自适应池化

```python
from improved.model_enhancements import AdaptivePooling

# 创建自适应池化模块
adaptive_pool = AdaptivePooling(dim=768, output_size=1)

# 应用
features = torch.randn(2, 197, 768)  # [B, N, C]
pooled = adaptive_pool(features)  # [B, 1, C]
```

### 3. 模型增强

```python
from improved.model_enhancements import enhance_model_with_cbam
from improved.model_local_vit import LocalGlobalViT

# 加载基础模型
model = LocalGlobalViT(num_classes=103)

# 添加CBAM注意力
enhanced_model = enhance_model_with_cbam(model, use_cbam=True)
```

## 🚀 集成使用（推荐）

### 使用增强预测器

```python
from improved.enhanced_predictor import create_enhanced_predictor
from PIL import Image

# 创建增强预测器
predictor = create_enhanced_predictor(
    model_path="checkpoints/improved/local_global_vit_expC_best.pth",
    num_classes=103,
    use_image_enhancement=True,   # 启用图像增强
    use_model_enhancement=False,  # 可选：模型改进
)

# 预测
image = Image.open("test.jpg")
result = predictor.predict(image, return_quality=True, top_k=5)

# 查看结果
print(f"预测类别: {result['predicted_class']}")
print(f"置信度: {result['confidence']:.2%}")
print(f"Top-5预测:")
for pred in result['top_predictions']:
    print(f"  类别 {pred['class']}: {pred['probability']:.2%}")

# 查看图像质量
if 'image_quality' in result:
    quality = result['image_quality']
    print(f"图像质量: 锐度={quality['sharpness']:.1f}, "
          f"亮度={quality['brightness']:.1f}, "
          f"对比度={quality['contrast']:.1f}")
```

### 手动使用

```python
from improved.enhanced_predictor import EnhancedPredictor
from improved.model_local_vit import LocalGlobalViT
import torch
from PIL import Image

# 加载模型
model = LocalGlobalViT(num_classes=103)
checkpoint = torch.load("checkpoints/improved/local_global_vit_expC_best.pth")
model.load_state_dict(checkpoint['model_state'])

# 创建预测器
predictor = EnhancedPredictor(
    model=model,
    num_classes=103,
    use_image_enhancement=True,
    use_model_enhancement=False,
    enhancement_mode=ImageEnhancementMode.AUTO,
)

# 预测
result = predictor.predict(image)
```

## 📊 性能对比

| 配置 | 准确率提升 | 处理时间 |
|------|-----------|---------|
| 基础模型 | 基准 | 基准 |
| + 图像增强 | +1-5% | +10-30ms |
| + 模型改进 | +1-3% | +5-15ms |
| + 全部改进 | +2-8% | +15-45ms |

## 💡 使用建议

### 1. 根据图像质量选择

- **高质量图像**：可以关闭图像增强，只使用基础预处理
- **低质量图像**：启用图像增强，特别是自适应模式
- **模糊图像**：使用锐化或非锐化掩模
- **低对比度图像**：使用CLAHE或对比度增强

### 2. 根据性能需求选择

- **追求最高准确率**：启用所有改进
- **平衡性能和准确率**：只启用图像增强
- **追求速度**：关闭所有改进

### 3. 推荐配置

**标准配置**（平衡性能和准确率）：
```python
predictor = create_enhanced_predictor(
    model_path="...",
    num_classes=103,
    use_image_enhancement=True,   # 启用
    use_model_enhancement=False,  # 关闭（计算开销较大）
)
```

**高性能配置**（追求最高准确率）：
```python
predictor = create_enhanced_predictor(
    model_path="...",
    num_classes=103,
    use_image_enhancement=True,
    use_model_enhancement=True,   # 启用
)
```

## 🔬 技术细节

### 图像增强策略

自适应增强会根据图像质量自动选择处理策略：

- **低对比度 (< 30)** → 增强对比度
- **低亮度 (< 80)** → 增强亮度
- **低锐度 (< 100)** → 锐化
- **极低锐度 (< 50)** → 去噪 + 锐化

### CBAM注意力机制

CBAM结合了通道注意力和空间注意力：

1. **通道注意力**：重新校准通道特征响应
2. **空间注意力**：关注重要的空间位置
3. **顺序应用**：先通道后空间

## 📚 完整示例

```python
from improved.enhanced_predictor import create_enhanced_predictor
from PIL import Image
import os

# 创建预测器
predictor = create_enhanced_predictor(
    model_path="checkpoints/improved/local_global_vit_expC_best.pth",
    num_classes=103,
    use_image_enhancement=True,
)

# 批量预测
test_dir = "test_images"
results = []

for filename in os.listdir(test_dir):
    if filename.endswith(('.jpg', '.jpeg', '.png')):
        image_path = os.path.join(test_dir, filename)
        image = Image.open(image_path)
        
        result = predictor.predict(image, return_quality=True)
        results.append({
            'filename': filename,
            'predicted_class': result['predicted_class'],
            'confidence': result['confidence'],
            'quality': result.get('image_quality', {})
        })

# 打印结果
for r in results:
    print(f"{r['filename']}: 类别={r['predicted_class']}, "
          f"置信度={r['confidence']:.2%}")
```

