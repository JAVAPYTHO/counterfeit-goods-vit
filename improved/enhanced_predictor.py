"""
增强预测器：集成图像处理和模型改进
提供端到端的性能提升方案
"""
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Union
from PIL import Image
import numpy as np
import os

from improved.models.image_processing import (
    preprocess_image_for_model,
    ImageEnhancementMode,
    ImageQualityAssessment
)
from improved.models.model_enhancements import enhance_model_with_cbam
from torchvision import transforms


class EnhancedPredictor:
    """
    增强预测器：结合图像处理和模型改进
    
    特点：
    1. 自动图像质量评估和增强
    2. 模型架构改进（可选）
    3. 端到端优化
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        num_classes: int,
        use_image_enhancement: bool = True,
        use_model_enhancement: bool = False,
        enhancement_mode: ImageEnhancementMode = ImageEnhancementMode.AUTO,
        device: Optional[torch.device] = None,
    ):
        """
        初始化增强预测器
        
        Args:
            model: 基础模型
            num_classes: 类别数
            use_image_enhancement: 是否使用图像增强
            use_model_enhancement: 是否使用模型改进
            enhancement_mode: 图像增强模式
            device: 设备
        """
        self.device = device or next(model.parameters()).device
        self.num_classes = num_classes
        self.use_image_enhancement = use_image_enhancement
        self.enhancement_mode = enhancement_mode
        
        # 模型改进
        if use_model_enhancement:
            self.model = enhance_model_with_cbam(model, use_cbam=True)
        else:
            self.model = model
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 图像预处理（标准ImageNet预处理）
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """
        预处理图像
        
        Args:
            image: PIL图像
        
        Returns:
            预处理后的tensor
        """
        # 图像增强（如果启用）
        if self.use_image_enhancement:
            enhanced = preprocess_image_for_model(
                image,
                mode=self.enhancement_mode,
                return_quality=False
            )
            # preprocess_image_for_model 在 return_quality=False 时可能返回 Image，
            # 在 return_quality=True 时返回 (Image, quality)。这里兼容两种返回形态。
            if isinstance(enhanced, tuple):
                image = enhanced[0]
            else:
                image = enhanced
        
        # 标准预处理
        tensor = self.transform(image)
        return tensor.unsqueeze(0).to(self.device)
    
    def predict(
        self,
        image: Union[Image.Image, str],
        return_quality: bool = False,
        top_k: int = 5
    ) -> Dict:
        """
        预测
        
        Args:
            image: PIL图像或图像路径
            return_quality: 是否返回图像质量信息
            top_k: 返回top-k预测结果
        
        Returns:
            预测结果字典
        """
        # 加载图像
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # 质量评估（如果需要）
        quality = None
        if return_quality:
            img_array = np.array(image)
            quality = ImageQualityAssessment.assess_quality(img_array)
        
        # 预处理
        tensor = self.preprocess_image(image)
        
        # 推理
        with torch.no_grad():
            output = self.model(tensor)
        
        # 处理输出
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        
        # 计算概率
        probs = F.softmax(logits, dim=1)
        pred_class = logits.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
        
        # Top-k预测
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, self.num_classes))
        top_predictions = [
            {"class": idx.item(), "probability": prob.item()}
            for idx, prob in zip(top_indices, top_probs)
        ]
        
        # 构建结果
        result = {
            "predicted_class": pred_class,
            "confidence": confidence,
            "top_predictions": top_predictions,
        }
        
        if return_quality:
            result["image_quality"] = quality
        
        return result


def create_enhanced_predictor(
    model_path: str,
    num_classes: int,
    use_image_enhancement: bool = True,
    use_model_enhancement: bool = False,
    device: Optional[torch.device] = None,
    model_type: Optional[str] = None,
) -> EnhancedPredictor:
    """
    创建增强预测器（便捷函数）
    
    Args:
        model_path: 模型路径
        num_classes: 类别数
        use_image_enhancement: 是否使用图像增强
        use_model_enhancement: 是否使用模型改进
        device: 设备
        model_type: 模型类型（'local_global_vit', 'resnet50', 'efficientnet', 'vit'）
    
    Returns:
        增强预测器实例
    """
    import torch
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 根据模型类型加载不同的模型架构
    if model_type == 'local_global_vit' or model_type is None:
        # 默认使用LocalGlobalViT
        from improved.models.model_local_vit import LocalGlobalViT
        model = LocalGlobalViT(num_classes=num_classes, pretrained=False)
    elif model_type == 'resnet50':
        from torchvision.models import resnet50
        model = resnet50(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    elif model_type == 'efficientnet':
        from torchvision.models import efficientnet_b0
        model = efficientnet_b0(pretrained=False)
        model.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=0.2, inplace=True),
            torch.nn.Linear(model.classifier[1].in_features, num_classes)
        )
    elif model_type == 'vit':
        from torchvision.models import vit_b_16
        model = vit_b_16(pretrained=False)
        model.heads = torch.nn.Sequential(torch.nn.Linear(model.heads[0].in_features, num_classes))
    else:
        # 默认使用LocalGlobalViT
        from improved.models.model_local_vit import LocalGlobalViT
        model = LocalGlobalViT(num_classes=num_classes, pretrained=False)
    
    # 加载权重
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'], strict=False)
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
    else:
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 创建预测器
    predictor = EnhancedPredictor(
        model=model,
        num_classes=num_classes,
        use_image_enhancement=use_image_enhancement,
        use_model_enhancement=use_model_enhancement,
        enhancement_mode=ImageEnhancementMode.AUTO,
        device=device,
    )
    
    return predictor

