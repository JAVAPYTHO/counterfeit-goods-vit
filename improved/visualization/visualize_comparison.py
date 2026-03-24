"""
真货与假货对比可视化脚本
使用Grad-CAM或Attention Rollout技术，并排展示真货和假货的热力图
突出显示模型关注的关键区域（如鞋标、皮质纹理等）

用法示例：
python visualization/visualize_comparison.py \
    --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth \
    --real-image ../假冒/test/real_sample.jpg \
    --fake-image ../假冒/test/fake_sample.jpg \
    --output-dir ../checkpoints/improved/visualization_results/comparison \
    --method gradcam
"""
import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

try:
    from improved.models.model_local_vit import LocalGlobalViT
    from improved.visualization.visualize_gradcam import GradCAM, build_val_transform, load_image, overlay_cam
    from improved.visualization.visualize_attention import visualize_single, load_class_mapping
except ModuleNotFoundError:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.dirname(CURRENT_DIR)
    if PARENT_DIR not in sys.path:
        sys.path.insert(0, PARENT_DIR)
    from improved.models.model_local_vit import LocalGlobalViT
    from improved.visualization.visualize_gradcam import GradCAM, build_val_transform, load_image, overlay_cam
    from improved.visualization.visualize_attention import visualize_single, load_class_mapping


def generate_gradcam_comparison(
    model,
    real_img_t: torch.Tensor,
    real_img: Image.Image,
    fake_img_t: torch.Tensor,
    fake_img: Image.Image,
    patch_size: int,
    save_path: str,
    idx_to_class: Optional[Dict[int, str]] = None,
):
    """生成Grad-CAM对比可视化"""
    # 选择目标层
    target_layer = model.backbone.encoder.layers[-1]
    gradcam = GradCAM(model, target_layer)
    
    # 处理真货
    model.eval()
    with torch.no_grad():
        real_output = model(real_img_t.unsqueeze(0))
        if isinstance(real_output, tuple):
            real_logits = real_output[0]
        else:
            real_logits = real_output
        real_pred = real_logits.argmax(dim=1).item()
        real_probs = F.softmax(real_logits, dim=1)[0]
        real_conf = real_probs[real_pred].item()
    
    real_cam, _ = gradcam.generate_cam(real_img_t.unsqueeze(0), real_pred)
    n_tokens = real_cam.shape[0]
    # 计算patch网格尺寸（排除CLS token）
    grid_h = grid_w = int((n_tokens - 1)**0.5) if n_tokens > 196 else int(n_tokens**0.5)
    # 如果包含CLS token，跳过第一个token
    if n_tokens == grid_h * grid_w + 1:
        real_cam = real_cam[1:]  # 跳过CLS token
    elif n_tokens != grid_h * grid_w:
        # 如果尺寸不匹配，尝试调整
        grid_h = grid_w = int(n_tokens**0.5)
    real_cam_2d = real_cam.reshape(grid_h, grid_w)
    real_overlayed = overlay_cam(real_img, real_cam_2d)
    
    # 处理假货
    with torch.no_grad():
        fake_output = model(fake_img_t.unsqueeze(0))
        if isinstance(fake_output, tuple):
            fake_logits = fake_output[0]
        else:
            fake_logits = fake_output
        fake_pred = fake_logits.argmax(dim=1).item()
        fake_probs = F.softmax(fake_logits, dim=1)[0]
        fake_conf = fake_probs[fake_pred].item()
    
    fake_cam, _ = gradcam.generate_cam(fake_img_t.unsqueeze(0), fake_pred)
    # 如果包含CLS token，跳过第一个token
    if fake_cam.shape[0] == grid_h * grid_w + 1:
        fake_cam = fake_cam[1:]  # 跳过CLS token
    fake_cam_2d = fake_cam.reshape(grid_h, grid_w)
    fake_overlayed = overlay_cam(fake_img, fake_cam_2d)
    
    # 获取类别名称
    def get_class_name(idx):
        if idx_to_class:
            return idx_to_class.get(idx, f"Class {idx}")
        return f"Class {idx}"
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 第一行：真货
    axes[0, 0].imshow(real_img)
    axes[0, 0].set_title("Real Product - Original", fontsize=14, fontweight="bold")
    axes[0, 0].text(
        0.02, 0.98,
        f"Pred: {get_class_name(real_pred)}\nConf: {real_conf:.2%}",
        transform=axes[0, 0].transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8),
    )
    axes[0, 0].axis("off")
    
    axes[0, 1].imshow(real_cam_2d, cmap="jet")
    axes[0, 1].set_title("Real Product - Grad-CAM Heatmap", fontsize=14, fontweight="bold")
    axes[0, 1].axis("off")
    plt.colorbar(plt.cm.ScalarMappable(cmap="jet"), ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    axes[0, 2].imshow(real_overlayed)
    axes[0, 2].set_title("Real Product - Overlay", fontsize=14, fontweight="bold")
    axes[0, 2].axis("off")
    
    # 第二行：假货
    axes[1, 0].imshow(fake_img)
    axes[1, 0].set_title("Fake Product - Original", fontsize=14, fontweight="bold")
    axes[1, 0].text(
        0.02, 0.98,
        f"Pred: {get_class_name(fake_pred)}\nConf: {fake_conf:.2%}",
        transform=axes[1, 0].transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightcoral", alpha=0.8),
    )
    axes[1, 0].axis("off")
    
    axes[1, 1].imshow(fake_cam_2d, cmap="jet")
    axes[1, 1].set_title("Fake Product - Grad-CAM Heatmap", fontsize=14, fontweight="bold")
    axes[1, 1].axis("off")
    plt.colorbar(plt.cm.ScalarMappable(cmap="jet"), ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    axes[1, 2].imshow(fake_overlayed)
    axes[1, 2].set_title("Fake Product - Overlay", fontsize=14, fontweight="bold")
    axes[1, 2].axis("off")
    
    plt.suptitle("Real vs Fake Product - Grad-CAM Comparison", fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(f"{save_path}_gradcam_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    return {
        "real_pred": real_pred,
        "real_conf": real_conf,
        "fake_pred": fake_pred,
        "fake_conf": fake_conf,
    }


def generate_attention_comparison(
    model,
    real_img_t: torch.Tensor,
    real_img: Image.Image,
    fake_img_t: torch.Tensor,
    fake_img: Image.Image,
    patch_size: int,
    save_path: str,
    idx_to_class: Optional[Dict[int, str]] = None,
    cmap: str = "jet",
    alpha: float = 0.45,
):
    """生成Attention对比可视化"""
    # 处理真货
    model.eval()
    with torch.no_grad():
        real_logits, real_extras = model(real_img_t.unsqueeze(0))
        real_local_mask = real_extras["local_mask"][0]
        real_sel_idx = real_extras["local_indices"][0]
        real_vca_attn = real_extras["vca_attn"][0]
        real_probs = F.softmax(real_logits, dim=1)[0]
        real_pred = real_logits.argmax(dim=1).item()
        real_conf = real_probs[real_pred].item()
    
    # 处理假货
    with torch.no_grad():
        fake_logits, fake_extras = model(fake_img_t.unsqueeze(0))
        fake_local_mask = fake_extras["local_mask"][0]
        fake_sel_idx = fake_extras["local_indices"][0]
        fake_vca_attn = fake_extras["vca_attn"][0]
        fake_probs = F.softmax(fake_logits, dim=1)[0]
        fake_pred = fake_logits.argmax(dim=1).item()
        fake_conf = fake_probs[fake_pred].item()
    
    # 转换为热力图
    def mask_to_heatmap(mask, h, w, orig_hw):
        mask = mask.view(1, 1, h, w)
        mask = F.interpolate(mask, size=orig_hw, mode="bilinear", align_corners=False)
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        return mask.squeeze()
    
    n_tokens = real_local_mask.numel()
    grid_h = grid_w = int(n_tokens**0.5)
    
    # 真货热力图
    real_hw = (real_img.height, real_img.width)
    real_attn_full = torch.zeros_like(real_local_mask)
    real_attn_full[real_sel_idx] = real_vca_attn
    real_heat = mask_to_heatmap(real_attn_full, grid_h, grid_w, real_hw)
    
    # 假货热力图
    fake_hw = (fake_img.height, fake_img.width)
    fake_attn_full = torch.zeros_like(fake_local_mask)
    fake_attn_full[fake_sel_idx] = fake_vca_attn
    fake_heat = mask_to_heatmap(fake_attn_full, grid_h, grid_w, fake_hw)
    
    def get_class_name(idx):
        if idx_to_class:
            return idx_to_class.get(idx, f"Class {idx}")
        return f"Class {idx}"
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 第一行：真货
    axes[0, 0].imshow(real_img)
    axes[0, 0].set_title("Real Product - Original", fontsize=14, fontweight="bold")
    axes[0, 0].text(
        0.02, 0.98,
        f"Pred: {get_class_name(real_pred)}\nConf: {real_conf:.2%}",
        transform=axes[0, 0].transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8),
    )
    axes[0, 0].axis("off")
    
    axes[0, 1].imshow(real_img)
    im1 = axes[0, 1].imshow(real_heat.cpu(), cmap=cmap, alpha=alpha)
    axes[0, 1].set_title(f"Real Product - VCA Attention\n(Selected: {len(real_sel_idx)}/{n_tokens} tokens)", fontsize=14, fontweight="bold")
    axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # 真货局部mask
    real_local_heat = mask_to_heatmap(real_local_mask, grid_h, grid_w, real_hw)
    axes[0, 2].imshow(real_img)
    im2 = axes[0, 2].imshow(real_local_heat.cpu(), cmap=cmap, alpha=alpha)
    axes[0, 2].set_title("Real Product - Local Token Selection", fontsize=14, fontweight="bold")
    axes[0, 2].axis("off")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # 第二行：假货
    axes[1, 0].imshow(fake_img)
    axes[1, 0].set_title("Fake Product - Original", fontsize=14, fontweight="bold")
    axes[1, 0].text(
        0.02, 0.98,
        f"Pred: {get_class_name(fake_pred)}\nConf: {fake_conf:.2%}",
        transform=axes[1, 0].transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightcoral", alpha=0.8),
    )
    axes[1, 0].axis("off")
    
    axes[1, 1].imshow(fake_img)
    im3 = axes[1, 1].imshow(fake_heat.cpu(), cmap=cmap, alpha=alpha)
    axes[1, 1].set_title(f"Fake Product - VCA Attention\n(Selected: {len(fake_sel_idx)}/{n_tokens} tokens)", fontsize=14, fontweight="bold")
    axes[1, 1].axis("off")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    # 假货局部mask
    fake_local_heat = mask_to_heatmap(fake_local_mask, grid_h, grid_w, fake_hw)
    axes[1, 2].imshow(fake_img)
    im4 = axes[1, 2].imshow(fake_local_heat.cpu(), cmap=cmap, alpha=alpha)
    axes[1, 2].set_title("Fake Product - Local Token Selection", fontsize=14, fontweight="bold")
    axes[1, 2].axis("off")
    plt.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.04)
    
    plt.suptitle("Real vs Fake Product - Attention Comparison\n(Heatmap shows key regions: logo, texture, etc.)", 
                 fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(f"{save_path}_attention_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    return {
        "real_pred": real_pred,
        "real_conf": real_conf,
        "fake_pred": fake_pred,
        "fake_conf": fake_conf,
        "real_selected": len(real_sel_idx),
        "fake_selected": len(fake_sel_idx),
    }


def main():
    parser = argparse.ArgumentParser(
        description="真货与假货对比可视化（Grad-CAM / Attention）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ckpt", required=True, help="模型权重路径")
    parser.add_argument("--real-image", required=True, help="真货图片路径")
    parser.add_argument("--fake-image", required=True, help="假货图片路径")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/model_interpretability/comparison", help="输出目录")
    parser.add_argument("--method", default="both", choices=["gradcam", "attention", "both"], 
                       help="可视化方法")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16, choices=[16, 32])
    parser.add_argument("--encoder-layers", type=int, default=12)
    parser.add_argument("--keep-ratio", type=float, default=0.25)
    parser.add_argument("--local-blocks", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--cmap", default="jet", choices=["jet", "hot", "viridis", "plasma"])
    parser.add_argument("--alpha", type=float, default=0.45, help="热力图透明度")
    args = parser.parse_args()
    
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"[*] 使用设备: {device}")
    print(f"[*] 加载模型: {args.ckpt}")
    
    # 加载模型
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    
    # 获取类别数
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
    
    # 加载图片
    tfm = build_val_transform(args.image_size, args.patch_size)
    print(f"\n[*] 加载图片...")
    print(f"  真货: {args.real_image}")
    print(f"  假货: {args.fake_image}")
    
    real_img_t, real_img = load_image(args.real_image, tfm)
    fake_img_t, fake_img = load_image(args.fake_image, tfm)
    real_img_t = real_img_t.to(device)
    fake_img_t = fake_img_t.to(device)
    
    save_path = os.path.join(args.output_dir, "real_vs_fake")
    
    # 生成可视化
    results = {}
    
    if args.method in ["gradcam", "both"]:
        print("\n[*] 生成Grad-CAM对比可视化...")
        results["gradcam"] = generate_gradcam_comparison(
            model, real_img_t, real_img, fake_img_t, fake_img,
            args.patch_size, save_path, idx_to_class
        )
        print(f"  ✓ 已保存: {save_path}_gradcam_comparison.png")
    
    if args.method in ["attention", "both"]:
        print("\n[*] 生成Attention对比可视化...")
        results["attention"] = generate_attention_comparison(
            model, real_img_t, real_img, fake_img_t, fake_img,
            args.patch_size, save_path, idx_to_class, args.cmap, args.alpha
        )
        print(f"  ✓ 已保存: {save_path}_attention_comparison.png")
    
    # 打印结果
    print("\n" + "=" * 60)
    print("对比结果汇总:")
    print("=" * 60)
    if "gradcam" in results:
        r = results["gradcam"]
        print(f"\nGrad-CAM结果:")
        print(f"  真货: {idx_to_class.get(r['real_pred'], 'Unknown') if idx_to_class else 'Class ' + str(r['real_pred'])} (置信度: {r['real_conf']:.2%})")
        print(f"  假货: {idx_to_class.get(r['fake_pred'], 'Unknown') if idx_to_class else 'Class ' + str(r['fake_pred'])} (置信度: {r['fake_conf']:.2%})")
    if "attention" in results:
        r = results["attention"]
        print(f"\nAttention结果:")
        print(f"  真货: {idx_to_class.get(r['real_pred'], 'Unknown') if idx_to_class else 'Class ' + str(r['real_pred'])} (置信度: {r['real_conf']:.2%}, 选中tokens: {r['real_selected']})")
        print(f"  假货: {idx_to_class.get(r['fake_pred'], 'Unknown') if idx_to_class else 'Class ' + str(r['fake_pred'])} (置信度: {r['fake_conf']:.2%}, 选中tokens: {r['fake_selected']})")
    print("=" * 60)
    print(f"\n[*] 可视化完成！结果保存在: {args.output_dir}")


if __name__ == "__main__":
    main()


