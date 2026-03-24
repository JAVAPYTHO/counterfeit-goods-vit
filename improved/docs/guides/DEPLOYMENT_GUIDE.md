# 模型部署指南

本文档介绍如何使用模型部署工具和Web API服务。

---

## 一、模型部署（ONNX导出、量化）

### 1.1 安装依赖

```bash
pip install onnx onnxruntime torch torchvision
```

### 1.2 ONNX导出

#### 基本导出
```bash
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --export-onnx \
    --output-dir deployed_models
```

#### 导出动态轴模型（支持不同batch size）
```bash
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --export-onnx \
    --dynamic-axes \
    --output-dir deployed_models
```

#### 导出并测试性能
```bash
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --export-onnx \
    --benchmark \
    --output-dir deployed_models
```

### 1.3 模型量化

#### 动态INT8量化
```bash
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --quantize-dynamic \
    --benchmark \
    --output-dir deployed_models
```

**预期效果：**
- 模型大小减少：~50%
- 推理速度提升：2-4倍
- 准确率下降：<1%

#### 静态INT8量化（需要校准数据）
```python
from improved.model_deployment import ModelDeployment
from torch.utils.data import DataLoader
from torchvision import datasets

# 加载模型
deployer = ModelDeployment(
    model_path="checkpoints/improved/local_global_vit_expC_best.pth",
    num_classes=104,
    device="cpu",
)

# 准备校准数据
calibration_dataset = datasets.ImageFolder(
    "假冒/train",
    transform=build_transforms(224, is_train=False)
)
calibration_loader = DataLoader(calibration_dataset, batch_size=32, shuffle=False)

# 静态量化
quantized_model = deployer.quantize_static_int8(
    calibration_data_loader=calibration_loader,
    output_path="deployed_models/model_quantized_static.pth"
)
```

### 1.4 性能基准测试

```bash
python improved/model_deployment.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --benchmark \
    --device cuda  # 或 cpu
```

**输出示例：**
```
[√] 性能测试完成:
  - 平均推理时间: 15.23 ms
  - FPS: 65.67
  - 参数量: 86,123,456
  - 模型大小: 328.45 MB
```

---

## 二、Web API服务

### 2.1 安装依赖

```bash
pip install flask flask-cors pillow
```

### 2.2 启动服务

#### 基本启动
```bash
python improved/web_api.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --host 0.0.0.0 \
    --port 5000
```

#### 使用TTA（测试时增强）
```bash
python improved/web_api.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --use-tta \
    --host 0.0.0.0 \
    --port 5000
```

#### 使用置信度校准
```bash
python improved/web_api.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --use-calibration \
    --calibration-path checkpoints/improved/calibrator.pth \
    --host 0.0.0.0 \
    --port 5000
```

#### 使用GPU
```bash
python improved/web_api.py \
    --model-path checkpoints/improved/local_global_vit_expC_best.pth \
    --num-classes 104 \
    --device cuda \
    --host 0.0.0.0 \
    --port 5000
```

### 2.3 API接口说明

#### 1. 健康检查
```bash
curl http://localhost:5000/health
```

**响应：**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "model_loaded": true
}
```

#### 2. 单张图片预测

**方式1：Base64编码**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "top_k": 5
  }'
```

**方式2：图片路径**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/image.jpg",
    "top_k": 5
  }'
```

**响应：**
```json
{
  "success": true,
  "result": {
    "predicted_class": 42,
    "confidence": 0.95,
    "top_predictions": [
      {"class": 42, "probability": 0.95},
      {"class": 15, "probability": 0.03},
      {"class": 78, "probability": 0.01},
      ...
    ]
  }
}
```

#### 3. 批量预测
```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "images": [
      "data:image/jpeg;base64,...",
      "data:image/jpeg;base64,..."
    ],
    "top_k": 5
  }'
```

**响应：**
```json
{
  "success": true,
  "results": [
    {"predicted_class": 42, "confidence": 0.95, ...},
    {"predicted_class": 15, "confidence": 0.88, ...}
  ],
  "count": 2
}
```

#### 4. 真货/假货对比
```bash
curl -X POST http://localhost:5000/compare \
  -H "Content-Type: application/json" \
  -d '{
    "real_image_path": "/path/to/real.jpg",
    "fake_image_path": "/path/to/fake.jpg"
  }'
```

**响应：**
```json
{
  "success": true,
  "result": {
    "real": {
      "predicted_class": 42,
      "confidence": 0.95,
      ...
    },
    "fake": {
      "predicted_class": 15,
      "confidence": 0.88,
      ...
    },
    "difference": {
      "class_diff": true,
      "confidence_diff": 0.07
    }
  }
}
```

#### 5. 获取模型信息
```bash
curl http://localhost:5000/model_info
```

**响应：**
```json
{
  "num_classes": 104,
  "device": "cpu",
  "use_tta": false,
  "use_calibration": false
}
```

### 2.4 Python客户端示例

```python
import requests
import base64
from PIL import Image
import io

# 读取图片并转换为base64
def image_to_base64(image_path):
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

# 预测
image_base64 = image_to_base64('test_image.jpg')
response = requests.post(
    'http://localhost:5000/predict',
    json={
        'image': f'data:image/jpeg;base64,{image_base64}',
        'top_k': 5
    }
)

result = response.json()
print(f"预测类别: {result['result']['predicted_class']}")
print(f"置信度: {result['result']['confidence']:.2%}")
```

### 2.5 JavaScript客户端示例

```javascript
// 读取图片文件
function imageToBase64(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
    });
}

// 预测
async function predict(imageFile) {
    const imageBase64 = await imageToBase64(imageFile);
    
    const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            image: imageBase64,
            top_k: 5
        })
    });
    
    const result = await response.json();
    console.log('预测类别:', result.result.predicted_class);
    console.log('置信度:', result.result.confidence);
    return result;
}
```

---

## 三、生产环境部署

### 3.1 使用Gunicorn（推荐）

```bash
pip install gunicorn

gunicorn -w 4 -b 0.0.0.0:5000 improved.web_api:app
```

### 3.2 使用Docker

**Dockerfile:**
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制代码
COPY improved/ ./improved/
COPY checkpoints/ ./checkpoints/

# 暴露端口
EXPOSE 5000

# 启动服务
CMD ["python", "improved/web_api.py", \
     "--model-path", "checkpoints/improved/local_global_vit_expC_best.pth", \
     "--num-classes", "104", \
     "--host", "0.0.0.0", \
     "--port", "5000"]
```

**构建和运行：**
```bash
docker build -t product-verification-api .
docker run -p 5000:5000 product-verification-api
```

### 3.3 Nginx反向代理

**nginx.conf:**
```nginx
upstream api_backend {
    server 127.0.0.1:5000;
}

server {
    listen 80;
    server_name api.example.com;

    location / {
        proxy_pass http://api_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

---

## 四、性能优化建议

### 4.1 模型优化
- ✅ 使用量化模型（INT8）
- ✅ 使用ONNX Runtime（更快）
- ✅ 使用TensorRT（NVIDIA GPU）

### 4.2 服务优化
- ✅ 使用多进程（Gunicorn workers）
- ✅ 启用模型缓存
- ✅ 使用异步处理（Flask + Celery）

### 4.3 部署优化
- ✅ 使用CDN加速
- ✅ 启用HTTP/2
- ✅ 使用负载均衡

---

## 五、常见问题

### Q1: ONNX导出失败？
**A:** 检查模型是否包含不支持的操作，尝试降低opset_version。

### Q2: 量化后准确率下降？
**A:** 这是正常现象，通常下降<1%。可以使用校准数据做静态量化。

### Q3: API响应慢？
**A:** 
- 使用GPU加速（--device cuda）
- 使用量化模型
- 增加Gunicorn workers数量

### Q4: 内存不足？
**A:**
- 使用量化模型
- 减小batch size
- 使用CPU模式（如果GPU内存不足）

---

生成时间：2024年











