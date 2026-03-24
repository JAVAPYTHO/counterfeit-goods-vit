"""
Grad-CAM可视化：
- 使用梯度加权类激活映射生成注意力热力图
- 展示模型对商品关键区域的关注情况
- 验证是否聚焦真假差异部位

用法示例：
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --images path_real.jpg path_fake.jpg --output-dir ../checkpoints/improved/visualization_results/gradcam
"""
import argparse
import os
import sys
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

try:
    from improved.models.model_local_vit import LocalGlobalViT  # type: ignore
except ModuleNotFoundError:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.dirname(CURRENT_DIR)
    if PARENT_DIR not in sys.path:
        sys.path.insert(0, PARENT_DIR)
    from model_local_vit import LocalGlobalViT


class GradCAM:
    """Grad-CAM实现"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # 注册hook
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def generate_cam(self, input_tensor, target_class=None):
        """生成CAM热力图"""
        self.model.eval()
        
        # 前向传播
        output = self.model(input_tensor)
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        
        if target_class is None:
            target_class = logits.argmax(dim=1)
        
        # 确保 target_class 是标量
        if isinstance(target_class, torch.Tensor):
            target_class = target_class.item() if target_class.numel() == 1 else target_class[0].item()
        
        # 反向传播
        self.model.zero_grad()
        loss = logits[0, target_class]
        loss.backward()
        
        # 计算权重
        gradients = self.gradients[0]  # [C]
        activations = self.activations[0]  # [N, C]
        
        # 全局平均池化梯度
        weights = gradients.mean(dim=0)  # [C]
        
        # 加权求和
        cam = torch.zeros(activations.shape[0], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[:, i]
        
        # ReLU
        cam = F.relu(cam)
        
        # 归一化
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam.detach().cpu().numpy(), logits[0, target_class].item()


class GradCAMVisualizer:
    """
    简化版 Grad-CAM 可视化封装，用于后端 API 调用。
    
    - 与 web/backend/app.py 中的使用方式兼容：
      visualizer = GradCAMVisualizer(model, target_layer="backbone.encoder.layers.11")
      heatmap = visualizer.generate_heatmap(tensor)
    - 返回值为 2D numpy 数组，取值范围约在 [0, 1]，方便直接转成灰度图。
    """

    def __init__(self, model, target_layer: str = "backbone.encoder.layers.11"):
        self.model = model
        self.target_layer = self._get_target_layer(target_layer)
        if self.target_layer is None:
            raise ValueError(f"无法找到目标层: {target_layer}")
        self._gradcam = GradCAM(self.model, self.target_layer)

    def _get_target_layer(self, layer_name: str):
        """根据字符串路径获取子模块，例如 'backbone.encoder.layers.11'"""
        parts = layer_name.split(".")
        layer = self.model
        for part in parts:
            # 支持通过数字对 Sequential/ModuleList 等进行索引，例如 layers.11
            if part.lstrip("-").isdigit():
                try:
                    idx = int(part)
                    layer = layer[idx]  # type: ignore[index]
                    continue
                except Exception:
                    return None
            if hasattr(layer, part):
                layer = getattr(layer, part)
            else:
                return None
        return layer

    def generate_heatmap(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        生成 2D 热力图。

        Args:
            input_tensor: 形状为 (C, H, W) 的预处理后图像 tensor。
        Returns:
            heatmap: 形状约为 (H', W') 的 numpy 数组，值域在 [0, 1]。
        """
        # 兼容输入为 (1, C, H, W) 的情形（EnhancedPredictor.preprocess_image 返回带 batch 维）
        if input_tensor.dim() == 4 and input_tensor.shape[0] == 1:
            input_tensor = input_tensor[0]

        if input_tensor.dim() != 3:
            raise ValueError(f"input_tensor 期望为 (C,H,W) 或 (1,C,H,W)，实际为 {tuple(input_tensor.shape)}")

        # GradCAM.generate_cam 期望输入 batch 维度
        cam_1d, _ = self._gradcam.generate_cam(input_tensor.unsqueeze(0))

        n_tokens = cam_1d.shape[0]
        # 默认假设包含 CLS token 的情形，尝试 grid^2 布局
        grid = int((n_tokens - 1) ** 0.5)
        if grid * grid + 1 == n_tokens:
            cam_tokens = cam_1d[1:]
        else:
            grid = int(n_tokens ** 0.5)
            cam_tokens = cam_1d[: grid * grid]

        if grid <= 0:
            # 回退为 1xN 的简单热力图
            return cam_1d.reshape(1, -1)

        cam_2d = cam_tokens.reshape(grid, grid)

        # 再次归一化，确保数值稳定
        cam_min = cam_2d.min()
        cam_max = cam_2d.max()
        if cam_max > cam_min:
            cam_2d = (cam_2d - cam_min) / (cam_max - cam_min + 1e-8)

        return cam_2d.astype(np.float32)


def build_val_transform(image_size: int, patch_size: int):
    """构建验证集transform，与训练时保持一致"""
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    # 使用与训练时相同的预处理：image_size + 32
    return transforms.Compose([
        transforms.Resize(image_size + 32, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])


def load_image(path: str, tfm) -> Tuple[torch.Tensor, Image.Image]:
    img = Image.open(path).convert("RGB")
    return tfm(img), img


def overlay_cam(img: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """将CAM叠加到原图上"""
    img_np = np.array(img)
    h, w = img_np.shape[:2]
    
    # 调整CAM尺寸
    cam_resized = cv2.resize(cam, (w, h))
    cam_resized = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # 叠加
    overlayed = (1 - alpha) * img_np + alpha * heatmap
    overlayed = np.clip(overlayed, 0, 255).astype(np.uint8)
    
    return overlayed


def visualize_gradcam(model, img_t: torch.Tensor, raw_img: Image.Image, patch_size: int, 
                     save_path: str, target_class: int = None):
    """可视化Grad-CAM"""
    # 选择目标层（ViT的最后一个encoder layer）
    target_layer = model.backbone.encoder.layers[-1]
    
    # 创建GradCAM
    gradcam = GradCAM(model, target_layer)
    
    # 生成CAM
    cam, confidence = gradcam.generate_cam(img_t.unsqueeze(0), target_class)
    
    # token网格尺寸
    n_tokens = cam.shape[0]
    # 计算patch网格尺寸（排除CLS token）
    grid_h = grid_w = int((n_tokens - 1)**0.5) if n_tokens > 196 else int(n_tokens**0.5)
    # 如果包含CLS token，跳过第一个token
    if n_tokens == grid_h * grid_w + 1:
        cam = cam[1:]  # 跳过CLS token
    elif n_tokens != grid_h * grid_w:
        # 如果尺寸不匹配，尝试调整
        grid_h = grid_w = int(n_tokens**0.5)
    cam_2d = cam.reshape(grid_h, grid_w)
    
    # 叠加到原图
    overlayed = overlay_cam(raw_img, cam_2d)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # 原图
    axes[0].imshow(raw_img)
    axes[0].set_title("Original Image", fontsize=12, fontweight="bold")
    axes[0].axis("off")
    
    # CAM热力图
    im1 = axes[1].imshow(cam_2d, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 叠加图
    axes[2].imshow(overlayed)
    axes[2].set_title(f"Overlayed (Conf: {confidence:.2%})", fontsize=12, fontweight="bold")
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(f"{save_path}_gradcam.png", dpi=200, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM可视化")
    parser.add_argument("--ckpt", required=True, help="模型权重路径")
    parser.add_argument("--images", nargs="+", required=True, help="待可视化的图片路径列表")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/model_interpretability/gradcam", help="输出目录")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16, choices=[16, 32])
    parser.add_argument("--encoder-layers", type=int, default=12)
    parser.add_argument("--keep-ratio", type=float, default=0.25)
    parser.add_argument("--local-blocks", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--target-class", type=int, default=None, help="目标类别（None表示使用预测类别）")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[*] 使用设备: {device}")
    print(f"[*] 加载模型: {args.ckpt}")

    # 构建模型
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    
    # 获取类别数
    from improved.visualization.visualize_comparison import load_class_mapping
    idx_to_class = load_class_mapping(args.ckpt)
    if idx_to_class:
        num_classes = len(idx_to_class)
        print(f"[*] 已加载 {len(idx_to_class)} 个类别映射")
    else:
        # 尝试从checkpoint中获取
        if "class_to_idx" in ckpt:
            if isinstance(ckpt["class_to_idx"], dict):
                num_classes = len(ckpt["class_to_idx"])
            else:
                num_classes = ckpt.get("num_classes", 104)  # 默认104类
        else:
            # 从模型state_dict推断
            if "model_state_dict" in ckpt:
                classifier_weight = ckpt["model_state_dict"].get("classifier.weight", None)
                if classifier_weight is not None:
                    num_classes = classifier_weight.shape[0]
                else:
                    num_classes = 104  # 默认104类
            else:
                num_classes = 104  # 默认104类
    
    print(f"[*] 使用类别数: {num_classes}")

    model = LocalGlobalViT(
        num_classes=num_classes,
        pretrained=False,
        patch_size=args.patch_size,
        encoder_layers=args.encoder_layers,
        keep_ratio=args.keep_ratio,
        local_blocks=args.local_blocks,
    ).to(device)
    
    # 兼容不同的模型文件格式
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"], strict=False)
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        # 可能是直接的state_dict
        model.load_state_dict(ckpt, strict=False)
    
    print(f"[*] 模型加载完成")

    tfm = build_val_transform(args.image_size, args.patch_size)

    for img_path in args.images:
        try:
            print(f"\n[*] 处理: {img_path}")
            img_t, raw_img = load_image(img_path, tfm)
            img_t = img_t.to(device)
            fname = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(args.output_dir, fname)
            
            visualize_gradcam(model, img_t, raw_img, args.patch_size, save_path, args.target_class)
            print(f"  ✓ 已保存: {save_path}_gradcam.png")
        except Exception as e:
            print(f"[!] 处理 {img_path} 失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

