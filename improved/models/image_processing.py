"""
数字图像处理模块：提供图像质量评估和增强功能
用于提升模型识别准确率
"""
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Optional, Tuple
from enum import Enum


class ImageEnhancementMode(Enum):
    """图像增强模式"""
    NONE = "none"
    AUTO = "auto"
    CONTRAST = "contrast"
    BRIGHTNESS = "brightness"
    SHARPEN = "sharpen"
    DENOISE = "denoise"
    EDGE_ENHANCE = "edge_enhance"
    ADAPTIVE = "adaptive"


class ImageQualityAssessment:
    """图像质量评估"""
    
    @staticmethod
    def calculate_sharpness(image: np.ndarray) -> float:
        """计算图像锐度（拉普拉斯方差）"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())
    
    @staticmethod
    def calculate_brightness(image: np.ndarray) -> float:
        """计算图像平均亮度"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        return float(np.mean(gray))
    
    @staticmethod
    def calculate_contrast(image: np.ndarray) -> float:
        """计算图像对比度（标准差）"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        return float(np.std(gray))
    
    @staticmethod
    def assess_quality(image: np.ndarray) -> Dict[str, float]:
        """综合质量评估"""
        return {
            "sharpness": ImageQualityAssessment.calculate_sharpness(image),
            "brightness": ImageQualityAssessment.calculate_brightness(image),
            "contrast": ImageQualityAssessment.calculate_contrast(image),
        }


class ImageProcessor:
    """图像处理器"""
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, alpha: float = 1.5, beta: int = 0) -> np.ndarray:
        """对比度增强"""
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return enhanced
    
    @staticmethod
    def adjust_brightness(image: np.ndarray, value: int = 30) -> np.ndarray:
        """亮度调整 (-100 到 +100)"""
        # 将 value 从 [-100, 100] 映射到 HSV 的 V 通道调整
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        # value 范围 -100 到 100，映射到 -255 到 255
        adjustment = int(value * 2.55)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + adjustment, 0, 255)
        enhanced = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return enhanced
    
    @staticmethod
    def magnify_image(image: np.ndarray, factor: float = 1.5) -> np.ndarray:
        """图像放大 (0.5x - 10.0x)"""
        if factor == 1.0:
            return image
        height, width = image.shape[:2]
        new_width = int(width * factor)
        new_height = int(height * factor)
        # 使用 INTER_CUBIC 进行高质量放大
        if factor > 1.0:
            enhanced = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        else:
            # 缩小使用 INTER_AREA 效果更好
            enhanced = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return enhanced
    
    @staticmethod
    def adjust_clarity(image: np.ndarray, clarity_percent: int = 95) -> np.ndarray:
        """调整清晰度 (60% - 99%)
        
        Args:
            clarity_percent: 清晰度百分比，越高越清晰（锐化），越低越模糊（去噪）
        """
        # 将清晰度百分比转换为锐化/模糊强度
        # 95% -> 强锐化, 60% -> 强模糊
        if clarity_percent >= 90:
            # 高清晰度：锐化
            strength = (clarity_percent - 90) / 9.0  # 0-1 映射
            enhanced = ImageProcessor.sharpen_image(image, strength=strength * 2.0 + 0.5)
        elif clarity_percent <= 70:
            # 低清晰度：模糊/去噪
            blur_strength = (70 - clarity_percent) / 10.0  # 0-1 映射
            kernel_size = int(blur_strength * 10) + 3
            if kernel_size % 2 == 0:
                kernel_size += 1
            enhanced = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        else:
            # 中等清晰度：轻微处理
            enhanced = ImageProcessor.sharpen_image(image, strength=0.3)
        return enhanced
    
    @staticmethod
    def process_image_with_params(
        image: np.ndarray,
        magnification: float = 1.0,
        clarity: int = 95,
        contrast: float = 1.0,
        brightness: int = 0
    ) -> np.ndarray:
        """综合图像处理
        
        Args:
            image: 输入图像 (numpy array, RGB)
            magnification: 放大倍数 (0.5 - 10.0)
            clarity: 清晰度 (60 - 99)
            contrast: 对比度倍数 (0.5 - 3.0)
            brightness: 亮度调整 (-100 - 100)
        
        Returns:
            处理后的图像
        """
        # 处理顺序：放大 -> 清晰度 -> 对比度 -> 亮度
        result = image.copy()
        
        # 1. 放大
        if magnification != 1.0:
            result = ImageProcessor.magnify_image(result, magnification)
        
        # 2. 清晰度调整
        if clarity != 95:
            result = ImageProcessor.adjust_clarity(result, clarity)
        
        # 3. 对比度调整
        if contrast != 1.0:
            result = ImageProcessor.enhance_contrast(result, alpha=contrast, beta=0)
        
        # 4. 亮度调整
        if brightness != 0:
            result = ImageProcessor.adjust_brightness(result, brightness)
        
        return result
    
    @staticmethod
    def sharpen_image(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """图像锐化"""
        kernel = np.array([
            [0, -strength, 0],
            [-strength, 1 + 4 * strength, -strength],
            [0, -strength, 0]
        ])
        enhanced = cv2.filter2D(image, -1, kernel)
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        return enhanced
    
    @staticmethod
    def denoise_image(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
        """图像去噪"""
        if method == "bilateral":
            enhanced = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
        elif method == "gaussian":
            enhanced = cv2.GaussianBlur(image, (5, 5), 0)
        elif method == "nlm":
            enhanced = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        else:
            enhanced = image
        return enhanced
    
    @staticmethod
    def edge_enhance(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """边缘增强"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2)
        edges = (edges / edges.max() * 255).astype(np.uint8)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB) if len(image.shape) == 3 else edges
        enhanced = cv2.addWeighted(image, 1.0, edges, strength, 0)
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    @staticmethod
    def apply_adaptive_enhancement(image: np.ndarray) -> np.ndarray:
        """自适应增强：根据图像质量自动选择处理策略"""
        quality = ImageQualityAssessment.assess_quality(image)
        
        enhanced = image.copy()
        
        # 低对比度 -> 增强对比度
        if quality["contrast"] < 30:
            enhanced = ImageProcessor.enhance_contrast(enhanced, alpha=1.5)
        
        # 低亮度 -> 增强亮度
        if quality["brightness"] < 80:
            enhanced = ImageProcessor.adjust_brightness(enhanced, value=30)
        
        # 低锐度 -> 锐化
        if quality["sharpness"] < 100:
            enhanced = ImageProcessor.sharpen_image(enhanced, strength=1.0)
        
        # 去噪（总是应用，但强度根据质量调整）
        if quality["sharpness"] < 50:
            enhanced = ImageProcessor.denoise_image(enhanced, method="bilateral")
        
        return enhanced
    
    @staticmethod
    def clahe_enhancement(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """CLAHE (自适应直方图均衡化)"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        return enhanced
    
    @staticmethod
    def unsharp_mask(image: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
        """非锐化掩模"""
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)


def preprocess_image_for_model(
    image: Image.Image,
    mode: ImageEnhancementMode = ImageEnhancementMode.AUTO,
    return_quality: bool = False
) -> Tuple[Image.Image, Optional[Dict]]:
    """
    为模型预处理图像
    
    Args:
        image: PIL图像
        mode: 增强模式
        return_quality: 是否返回质量评估
    
    Returns:
        处理后的图像和质量信息（可选）
    """
    img_array = np.array(image)
    quality = None
    
    if return_quality:
        quality = ImageQualityAssessment.assess_quality(img_array)
    
    if mode == ImageEnhancementMode.NONE:
        processed = img_array
    elif mode == ImageEnhancementMode.AUTO:
        processed = ImageProcessor.apply_adaptive_enhancement(img_array)
    elif mode == ImageEnhancementMode.CONTRAST:
        processed = ImageProcessor.enhance_contrast(img_array)
    elif mode == ImageEnhancementMode.BRIGHTNESS:
        processed = ImageProcessor.adjust_brightness(img_array)
    elif mode == ImageEnhancementMode.SHARPEN:
        processed = ImageProcessor.sharpen_image(img_array)
    elif mode == ImageEnhancementMode.DENOISE:
        processed = ImageProcessor.denoise_image(img_array)
    elif mode == ImageEnhancementMode.EDGE_ENHANCE:
        processed = ImageProcessor.edge_enhance(img_array)
    elif mode == ImageEnhancementMode.ADAPTIVE:
        # 综合增强：CLAHE + 非锐化掩模
        processed = ImageProcessor.clahe_enhancement(img_array)
        processed = ImageProcessor.unsharp_mask(processed)
    else:
        processed = img_array
    
    processed_image = Image.fromarray(processed)
    
    if return_quality:
        return processed_image, quality
    return processed_image

