"""
基础版真货/假货对比热力图生成工具

- 为 web/backend/app.py 提供 ComparisonHeatmapGenerator 和 create_preprocess_fn 接口
- 内部复用 AdvancedComparisonAnalyzer，避免重复实现复杂逻辑
"""

from typing import Callable, Dict, Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import cv2

from improved.advanced_comparison_analyzer import AdvancedComparisonAnalyzer


def create_preprocess_fn(image_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
    """
    创建与训练阶段兼容的预处理函数。

    Args:
        image_size: 输入尺寸（默认 224）
    Returns:
        一个接受 PIL.Image 并返回归一化 tensor 的函数
    """
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    tfm = transforms.Compose(
        [
            transforms.Resize(image_size + 32, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ]
    )

    def _preprocess(img: Image.Image) -> torch.Tensor:
        return tfm(img)

    return _preprocess


class ComparisonHeatmapGenerator:
    """
    基础对比热力图生成器。

    与后端 app.py 中的使用方式兼容：

        generator = ComparisonHeatmapGenerator(model, target_layer_name=\"backbone.encoder.layers.11\")
        preprocess_fn = create_preprocess_fn(image_size=224)
        results = generator.generate_comparison_heatmap(real_image, fake_image, preprocess_fn, highlight_differences=True)
    """

    def __init__(self, model, target_layer_name: str = "backbone.encoder.layers.11"):
        self.model = model
        self.analyzer = AdvancedComparisonAnalyzer(model, target_layer_name=target_layer_name)

    def generate_comparison_heatmap(
        self,
        real_image: Image.Image,
        fake_image: Image.Image,
        preprocess_fn: Callable[[Image.Image], torch.Tensor],
        highlight_differences: bool = True,
    ) -> Dict:
        """
        生成真货/假货对比热力图。

        Returns:
            dict，至少包含以下键：
            - real_image: np.ndarray
            - fake_image: np.ndarray
            - real_heatmap: np.ndarray
            - fake_heatmap: np.ndarray
            - diff_heatmap: np.ndarray
        """
        results = self.analyzer.generate_detailed_comparison(real_image, fake_image, preprocess_fn)

        return {
            "real_image": results["real_image"],
            "fake_image": results["fake_image"],
            "real_heatmap": results["real_heatmap"],
            "fake_heatmap": results["fake_heatmap"],
            "diff_heatmap": results["diff_heatmap"],
        }

    def overlay_heatmap(self, image, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        将热力图叠加到原图上。

        Args:
            image: np.ndarray 或 PIL.Image
            heatmap: 2D numpy 数组，值域约在 [0, 1]
            alpha: 叠加权重
        Returns:
            叠加后的 RGB uint8 数组
        """
        if isinstance(image, Image.Image):
            img = np.array(image)
        else:
            img = np.array(image)

        h, w = img.shape[:2]
        heat_resized = cv2.resize(heatmap.astype(np.float32), (w, h))
        heat_resized = np.uint8(255 * np.clip(heat_resized, 0, 1))
        color = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)

        overlay = (1 - alpha) * img + alpha * color
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        return overlay

    def create_comparison_visualization(
        self,
        real_image: Image.Image,
        fake_image: Image.Image,
        preprocess_fn: Callable[[Image.Image], torch.Tensor],
        save_path: Optional[str] = None,
    ):
        """
        创建一个简单的对比可视化（左右拼接）。

        Returns:
            np.ndarray 或 None
        """
        results = self.generate_comparison_heatmap(real_image, fake_image, preprocess_fn, highlight_differences=True)

        real_overlay = self.overlay_heatmap(results["real_image"], results["real_heatmap"], alpha=0.5)
        fake_overlay = self.overlay_heatmap(results["fake_image"], results["fake_heatmap"], alpha=0.5)

        # 左右拼接
        comparison = np.concatenate([real_overlay, fake_overlay], axis=1)

        if save_path is not None:
            Image.fromarray(comparison).save(save_path)

        return comparison

