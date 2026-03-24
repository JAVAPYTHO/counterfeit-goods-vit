"""
原生ViT vs 改进ViT特征图对比可视化
左右对比，用箭头指示差异区域
"""
import argparse
import os
import sys
from typing import Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from improved.models.model_local_vit import LocalGlobalViT
    from improved.train_improved_vit import build_transforms, build_model
except ImportError:
    sys.path.insert(0, CURRENT_DIR)
    from model_local_vit import LocalGlobalViT
    from train_improved_vit import build_transforms, build_model


def extract_features(model, img_t: torch.Tensor, model_type: str = "local_global_vit") -> Dict:
    """提取模型特征"""
    model.eval()
    with torch.no_grad():
        if model_type == "local_global_vit":
            # LocalGlobalViT返回(logits, extras)
            logits, extras = model(img_t)
            features = {
                "cls_token": extras.get("local_feat", None),
                "local_features": extras.get("local_feat", None),
                "vca_attention": extras.get("vca_attn", None),
                "fused_features": extras.get("fused_features", None),
                "logits": logits,
            }
        else:
            # 原生ViT
            tokens = model.forward_tokens(img_t)
            cls_token = tokens[:, 0]
            patch_tokens = tokens[:, 1:]
            features = {
                "cls_token": cls_token,
                "patch_tokens": patch_tokens,
                "logits": model.classifier(cls_token) if hasattr(model, 'classifier') else None,
            }
    return features


def visualize_feature_comparison(
    vit_model,
    improved_model,
    img_t: torch.Tensor,
    raw_img: Image.Image,
    save_path: str,
    patch_size: int = 16,
):
    """可视化原生ViT和改进ViT的特征对比"""
    # 提取特征
    vit_features = extract_features(vit_model, img_t, "vit")
    improved_features = extract_features(improved_model, img_t, "local_global_vit")
    
    # 获取预测结果
    vit_logits = vit_features["logits"]
    improved_logits = improved_features["logits"]
    
    vit_pred = vit_logits.argmax(dim=1).item() if vit_logits is not None else None
    improved_pred = improved_logits.argmax(dim=1).item() if improved_logits is not None else None
    
    vit_conf = F.softmax(vit_logits, dim=1).max().item() if vit_logits is not None else 0.0
    improved_conf = F.softmax(improved_logits, dim=1).max().item() if improved_logits is not None else 0.0
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Native ViT vs Improved ViT Feature Comparison", fontsize=16, fontweight="bold")
    
    # 第一行：原图和预测结果
    axes[0, 0].imshow(raw_img)
    axes[0, 0].set_title(f"Input Image", fontsize=12)
    axes[0, 0].axis("off")
    
    axes[0, 1].text(0.5, 0.5, f"Native ViT\nPred: {vit_pred}\nConf: {vit_conf:.2%}", 
                    ha="center", va="center", fontsize=14, fontweight="bold",
                    bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5))
    axes[0, 1].axis("off")
    
    axes[0, 2].text(0.5, 0.5, f"Improved ViT\nPred: {improved_pred}\nConf: {improved_conf:.2%}", 
                    ha="center", va="center", fontsize=14, fontweight="bold",
                    bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5))
    axes[0, 2].axis("off")
    
    # 第二行：特征对比
    # CLS Token特征对比
    if vit_features["cls_token"] is not None and improved_features["cls_token"] is not None:
        vit_cls = vit_features["cls_token"].cpu().numpy().flatten()
        improved_cls = improved_features["cls_token"].cpu().numpy().flatten()
        
        # 取前100个维度进行可视化
        n_dims = min(100, len(vit_cls))
        x = np.arange(n_dims)
        
        axes[1, 0].plot(x, vit_cls[:n_dims], label="Native ViT", color="blue", alpha=0.7)
        axes[1, 0].plot(x, improved_cls[:n_dims], label="Improved ViT", color="red", alpha=0.7)
        axes[1, 0].set_title("CLS Token Features (First 100 dims)", fontsize=12)
        axes[1, 0].set_xlabel("Feature Dimension")
        axes[1, 0].set_ylabel("Feature Value")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 计算差异
        diff = np.abs(vit_cls[:n_dims] - improved_cls[:n_dims])
        axes[1, 1].bar(x, diff, color="orange", alpha=0.7)
        axes[1, 1].set_title("Feature Difference (|Native - Improved|)", fontsize=12)
        axes[1, 1].set_xlabel("Feature Dimension")
        axes[1, 1].set_ylabel("Difference")
        axes[1, 1].grid(True, alpha=0.3)
    
    # 注意力对比（如果有）
    if improved_features.get("vca_attention") is not None:
        vca_attn = improved_features["vca_attention"].cpu().numpy().flatten()
        axes[1, 2].hist(vca_attn, bins=50, color="purple", alpha=0.7, edgecolor="black")
        axes[1, 2].set_title("VCA Attention Distribution", fontsize=12)
        axes[1, 2].set_xlabel("Attention Weight")
        axes[1, 2].set_ylabel("Frequency")
        axes[1, 2].grid(True, alpha=0.3)
    else:
        axes[1, 2].text(0.5, 0.5, "VCA Attention\nNot Available", 
                        ha="center", va="center", fontsize=12)
        axes[1, 2].axis("off")
    
    plt.tight_layout()
    plt.savefig(f"{save_path}_feature_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"✓ 特征对比图已保存: {save_path}_feature_comparison.png")


def main():
    parser = argparse.ArgumentParser(
        description="原生ViT vs 改进ViT特征图对比可视化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vit-ckpt", required=True, help="原生ViT模型权重路径")
    parser.add_argument("--improved-ckpt", required=True, help="改进ViT模型权重路径")
    parser.add_argument("--images", nargs="+", required=True, help="待可视化的图片路径列表")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/feature_comparison", help="输出目录")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16, choices=[16, 32])
    parser.add_argument("--encoder-layers", type=int, default=12)
    parser.add_argument("--keep-ratio", type=float, default=0.25)
    parser.add_argument("--local-blocks", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"[*] 使用设备: {device}")
    print(f"[*] 加载原生ViT模型: {args.vit_ckpt}")
    print(f"[*] 加载改进ViT模型: {args.improved_ckpt}")
    
    # 加载类别数
    vit_ckpt = torch.load(args.vit_ckpt, map_location=device, weights_only=False)
    improved_ckpt = torch.load(args.improved_ckpt, map_location=device, weights_only=False)
    
    num_classes = 103  # 默认103类
    if "class_to_idx" in vit_ckpt:
        if isinstance(vit_ckpt["class_to_idx"], dict):
            num_classes = len(vit_ckpt["class_to_idx"])
    
    print(f"[*] 使用类别数: {num_classes}")
    
    # 构建原生ViT模型
    from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights
    vit_model = vit_b_16(weights=None)
    vit_model.heads = torch.nn.Linear(vit_model.heads.in_features, num_classes)
    
    # 加载权重
    if "model_state_dict" in vit_ckpt:
        vit_model.load_state_dict(vit_ckpt["model_state_dict"], strict=False)
    elif "state_dict" in vit_ckpt:
        vit_model.load_state_dict(vit_ckpt["state_dict"], strict=False)
    else:
        vit_model.load_state_dict(vit_ckpt, strict=False)
    
    vit_model = vit_model.to(device)
    vit_model.eval()
    
    # 构建改进ViT模型
    improved_model = LocalGlobalViT(
        num_classes=num_classes,
        pretrained=False,
        patch_size=args.patch_size,
        encoder_layers=args.encoder_layers,
        keep_ratio=args.keep_ratio,
        local_blocks=args.local_blocks,
    ).to(device)
    
    # 加载权重
    if "model_state_dict" in improved_ckpt:
        improved_model.load_state_dict(improved_ckpt["model_state_dict"], strict=False)
    elif "model_state" in improved_ckpt:
        improved_model.load_state_dict(improved_ckpt["model_state"], strict=False)
    elif "state_dict" in improved_ckpt:
        improved_model.load_state_dict(improved_ckpt["state_dict"], strict=False)
    else:
        improved_model.load_state_dict(improved_ckpt, strict=False)
    
    improved_model.eval()
    print(f"[*] 模型加载完成")
    
    # 构建数据变换
    tfm = build_transforms(args.image_size, is_train=False)
    
    # 处理每张图片
    for img_path in args.images:
        try:
            print(f"\n[*] 处理图片: {img_path}")
            raw_img = Image.open(img_path).convert("RGB")
            img_t = tfm(raw_img).unsqueeze(0).to(device)
            
            fname = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(args.output_dir, fname)
            
            visualize_feature_comparison(
                vit_model,
                improved_model,
                img_t,
                raw_img,
                save_path,
                args.patch_size,
            )
            
        except Exception as e:
            print(f"[!] 处理 {img_path} 失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
