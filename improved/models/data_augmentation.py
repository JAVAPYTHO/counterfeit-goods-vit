"""
数据增强模块：使用Albumentations实现Mixup、CutMix等增强
"""
import numpy as np
from PIL import Image
import torch
from typing import Tuple, Optional, Any
from torchvision.transforms import InterpolationMode

# 可选依赖：Albumentations
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    A = None  # type: ignore
    ToTensorV2 = None  # type: ignore


def build_albumentations_train_transform(image_size: int, use_mixup: bool = False, 
                                        use_cutmix: bool = False) -> Optional[Any]:
    """
    构建Albumentations训练增强管道
    
    Args:
        image_size: 图像尺寸
        use_mixup: 是否使用Mixup（在DataLoader外实现）
        use_cutmix: 是否使用CutMix（在DataLoader外实现）
    
    Returns:
        Albumentations Compose对象，如果albumentations未安装则返回None
    """
    if not HAS_ALBUMENTATIONS:
        return None
    
    transform_list = [
        A.Resize(int(image_size * 1.15), int(image_size * 1.15), interpolation=1),  # BICUBIC
        A.RandomResizedCrop(image_size, image_size, scale=(0.8, 1.0), ratio=(0.75, 1.33), interpolation=1),  # type: ignore
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),  # type: ignore
            A.GaussianBlur(blur_limit=(3, 3), p=0.5),
        ], p=0.3),  # type: ignore
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    
    return A.Compose(transform_list)


def build_albumentations_val_transform(image_size: int) -> Optional[Any]:
    """构建验证集transform"""
    if not HAS_ALBUMENTATIONS:
        return None
    
    return A.Compose([
        A.Resize(image_size + 32, image_size + 32, interpolation=1),
        A.CenterCrop(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Mixup数据增强
    
    Args:
        x: 输入数据 [B, C, H, W]
        y: 标签 [B]
        alpha: Mixup参数
    Returns:
        mixed_x: 混合后的数据
        y_a: 标签A
        y_b: 标签B
        lam: 混合系数
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    CutMix数据增强
    
    Args:
        x: 输入数据 [B, C, H, W]
        y: 标签 [B]
        alpha: CutMix参数
    Returns:
        mixed_x: 混合后的数据
        y_a: 标签A
        y_b: 标签B
        lam: 混合系数（调整后的）
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # 计算裁剪区域
    W, H = x.size(3), x.size(2)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    # 随机位置
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    # 边界处理
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # 执行CutMix（创建副本避免修改原张量）
    mixed_x = x.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    
    # 调整lambda（根据实际裁剪面积）
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


