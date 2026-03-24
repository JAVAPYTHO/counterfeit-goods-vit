"""
测试时增强（Test Time Augmentation, TTA）
在推理时对输入图像进行多种变换，然后平均预测结果
"""
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from typing import List, Optional, Tuple
import numpy as np


class TTA:
    """测试时增强（Test Time Augmentation）"""
    
    def __init__(self, model, device, use_flip: bool = True, 
                 use_rotation: bool = False, use_color_jitter: bool = False):
        """
        Args:
            model: 模型
            device: 设备
            use_flip: 是否使用水平翻转
            use_rotation: 是否使用旋转（±5度）
            use_color_jitter: 是否使用颜色抖动（轻微）
        """
        self.model = model
        self.device = device
        self.use_flip = use_flip
        self.use_rotation = use_rotation
        self.use_color_jitter = use_color_jitter
        
        self.transforms = self._build_transforms()
    
    def _build_transforms(self) -> List[transforms.Compose]:
        """构建TTA变换列表"""
        tta_transforms = []
        
        # 原始图像（无变换）
        tta_transforms.append(transforms.Compose([]))
        
        # 水平翻转
        if self.use_flip:
            tta_transforms.append(transforms.Compose([
                transforms.RandomHorizontalFlip(p=1.0)
            ]))
        
        # 轻微旋转
        if self.use_rotation:
            tta_transforms.append(transforms.Compose([
                transforms.RandomRotation(degrees=5)
            ]))
            tta_transforms.append(transforms.Compose([
                transforms.RandomRotation(degrees=-5)
            ]))
        
        # 轻微颜色抖动
        if self.use_color_jitter:
            tta_transforms.append(transforms.Compose([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
            ]))
        
        return tta_transforms
    
    def predict(self, image: torch.Tensor, base_transform: Optional[transforms.Compose] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用TTA进行预测
        
        Args:
            image: 输入图像（PIL Image或numpy array）
            base_transform: 基础变换（resize, normalize等）
        
        Returns:
            (logits, probs): 平均后的logits和概率
        """
        self.model.eval()
        
        # 如果输入是PIL Image，转换为tensor
        if not isinstance(image, torch.Tensor):
            from PIL import Image
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            if base_transform is None:
                # 默认变换
                base_transform = transforms.Compose([
                    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                      std=[0.229, 0.224, 0.225]),
                ])
            image_tensor = base_transform(image).unsqueeze(0)
        else:
            image_tensor = image
        
        all_logits = []
        
        with torch.no_grad():
            # 对每种变换进行预测
            for tta_transform in self.transforms:
                if len(tta_transform.transforms) == 0:
                    # 原始图像
                    transformed_image = image_tensor
                else:
                    # 应用TTA变换（需要先转换为PIL）
                    from PIL import Image
                    import torchvision.transforms.functional as TF
                    
                    # 反归一化以便应用变换
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    denormalized = image_tensor * std + mean
                    denormalized = torch.clamp(denormalized, 0, 1)
                    
                    # 转换为PIL
                    pil_image = TF.to_pil_image(denormalized.squeeze(0))
                    
                    # 应用TTA变换
                    transformed_pil = tta_transform(pil_image)
                    
                    # 转换回tensor并归一化
                    transformed_image = TF.to_tensor(transformed_pil)
                    transformed_image = TF.normalize(transformed_image, 
                                                    mean=[0.485, 0.456, 0.406],
                                                    std=[0.229, 0.224, 0.225])
                    transformed_image = transformed_image.unsqueeze(0)
                
                transformed_image = transformed_image.to(self.device)
                
                # 预测
                output = self.model(transformed_image)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                
                all_logits.append(logits.cpu())
        
        # 平均所有预测
        avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)
        avg_probs = F.softmax(avg_logits, dim=1)
        
        return avg_logits, avg_probs
    
    def predict_proba(self, image: torch.Tensor, base_transform: Optional[transforms.Compose] = None) -> torch.Tensor:
        """返回TTA后的概率"""
        _, probs = self.predict(image, base_transform)
        return probs


def create_tta_predictor(model, device, use_flip: bool = True, 
                        use_rotation: bool = False, use_color_jitter: bool = False) -> TTA:
    """创建TTA预测器的便捷函数"""
    return TTA(model, device, use_flip, use_rotation, use_color_jitter)



