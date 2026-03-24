"""
注意力权重分布直方图可视化
对比原生ViT和改进ViT的注意力权重分布
"""
import argparse
import os
import sys
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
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
    from improved.train_improved_vit import build_transforms
except ImportError:
    sys.path.insert(0, CURRENT_DIR)
    from model_local_vit import LocalGlobalViT
    from train_improved_vit import build_transforms


def extract_attention_weights(model, img_t: torch.Tensor, model_type: str = "local_global_vit") -> Dict:
    """提取注意力权重"""
    model.eval()
    attention_weights = {}
    
    with torch.no_grad():
        if model_type == "local_global_vit":
            # LocalGlobalViT
            tokens = model.forward_tokens(img_t)
            cls_token = tokens[:, 0]
            patch_tokens = tokens[:, 1:]
            
            # 提取VCA注意力
            _, extras = model(img_t)
            vca_attn = extras.get("vca_attn", None)
            
            # 提取局部注意力（如果有）
            local_attn = None
            if "local_feat" in extras:
                # 尝试从局部特征中提取注意力
                local_feat = extras["local_feat"]
                # 计算局部特征的注意力分布（简化版）
                local_attn = F.softmax(torch.norm(local_feat, dim=-1), dim=1)
            
            attention_weights = {
                "vca_attention": vca_attn.cpu().numpy() if vca_attn is not None else None,
                "local_attention": local_attn.cpu().numpy() if local_attn is not None else None,
                "type": "improved"
            }
        else:
            # 原生ViT - 提取self-attention权重
            # 注意：这需要hook来捕获中间层的注意力
            attention_maps = []
            
            def hook_fn(module, input, output):
                if hasattr(output, 'shape') and len(output.shape) == 3:
                    # 假设是attention output
                    attn = F.softmax(torch.norm(output, dim=-1), dim=1)
                    attention_maps.append(attn.cpu().numpy())
            
            # 注册hook到transformer层
            hooks = []
            for layer in model.encoder.layers:
                hook = layer.register_forward_hook(hook_fn)
                hooks.append(hook)
            
            _ = model(img_t)
            
            # 移除hooks
            for hook in hooks:
                hook.remove()
            
            # 平均所有层的注意力
            if attention_maps:
                avg_attn = np.mean(attention_maps, axis=0)
                attention_weights = {
                    "self_attention": avg_attn,
                    "type": "native"
                }
            else:
                # 如果无法提取，使用CLS token的权重作为近似
                tokens = model.forward_tokens(img_t)
                cls_token = tokens[:, 0]
                patch_tokens = tokens[:, 1:]
                # 计算CLS token与patch tokens的相似度作为注意力
                similarity = F.cosine_similarity(cls_token.unsqueeze(1), patch_tokens, dim=-1)
                attention_weights = {
                    "self_attention": F.softmax(similarity, dim=1).cpu().numpy(),
                    "type": "native"
                }
    
    return attention_weights


def visualize_attention_distribution(
    vit_attn: Dict,
    improved_attn: Dict,
    save_path: str,
):
    """可视化注意力权重分布对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Attention Weight Distribution Comparison: Native ViT vs Improved ViT", 
                 fontsize=16, fontweight="bold")
    
    # 提取注意力权重
    vit_attn_vals = None
    improved_attn_vals = None
    
    if vit_attn.get("self_attention") is not None:
        vit_attn_vals = vit_attn["self_attention"].flatten()
    
    if improved_attn.get("vca_attention") is not None:
        improved_attn_vals = improved_attn["vca_attention"].flatten()
    elif improved_attn.get("local_attention") is not None:
        improved_attn_vals = improved_attn["local_attention"].flatten()
    
    # 左上：原生ViT注意力分布直方图
    ax1 = axes[0, 0]
    if vit_attn_vals is not None:
        ax1.hist(vit_attn_vals, bins=50, color="blue", alpha=0.7, edgecolor="black", label="Native ViT")
        ax1.axvline(np.mean(vit_attn_vals), color="darkblue", linestyle="--", linewidth=2, label=f"Mean: {np.mean(vit_attn_vals):.4f}")
        ax1.axvline(np.median(vit_attn_vals), color="navy", linestyle=":", linewidth=2, label=f"Median: {np.median(vit_attn_vals):.4f}")
    else:
        ax1.text(0.5, 0.5, "Native ViT Attention\nNot Available", ha="center", va="center", fontsize=12)
    ax1.set_title("Native ViT Attention Distribution", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Attention Weight", fontsize=12)
    ax1.set_ylabel("Frequency", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 右上：改进ViT注意力分布直方图
    ax2 = axes[0, 1]
    if improved_attn_vals is not None:
        ax2.hist(improved_attn_vals, bins=50, color="red", alpha=0.7, edgecolor="black", label="Improved ViT")
        ax2.axvline(np.mean(improved_attn_vals), color="darkred", linestyle="--", linewidth=2, label=f"Mean: {np.mean(improved_attn_vals):.4f}")
        ax2.axvline(np.median(improved_attn_vals), color="maroon", linestyle=":", linewidth=2, label=f"Median: {np.median(improved_attn_vals):.4f}")
    else:
        ax2.text(0.5, 0.5, "Improved ViT Attention\nNot Available", ha="center", va="center", fontsize=12)
    ax2.set_title("Improved ViT Attention Distribution", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Attention Weight", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 左下：对比直方图（叠加）
    ax3 = axes[1, 0]
    if vit_attn_vals is not None and improved_attn_vals is not None:
        ax3.hist(vit_attn_vals, bins=50, color="blue", alpha=0.5, edgecolor="black", label="Native ViT")
        ax3.hist(improved_attn_vals, bins=50, color="red", alpha=0.5, edgecolor="black", label="Improved ViT")
    else:
        ax3.text(0.5, 0.5, "Attention Data\nNot Available", ha="center", va="center", fontsize=12)
    ax3.set_title("Overlapped Distribution Comparison", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Attention Weight", fontsize=12)
    ax3.set_ylabel("Frequency", fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 右下：统计对比
    ax4 = axes[1, 1]
    if vit_attn_vals is not None and improved_attn_vals is not None:
        stats = {
            "Native ViT": {
                "Mean": np.mean(vit_attn_vals),
                "Std": np.std(vit_attn_vals),
                "Min": np.min(vit_attn_vals),
                "Max": np.max(vit_attn_vals),
                "Median": np.median(vit_attn_vals),
            },
            "Improved ViT": {
                "Mean": np.mean(improved_attn_vals),
                "Std": np.std(improved_attn_vals),
                "Min": np.min(improved_attn_vals),
                "Max": np.max(improved_attn_vals),
                "Median": np.median(improved_attn_vals),
            }
        }
        
        metrics = ["Mean", "Std", "Min", "Max", "Median"]
        native_vals = [stats["Native ViT"][m] for m in metrics]
        improved_vals = [stats["Improved ViT"][m] for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax4.bar(x - width/2, native_vals, width, label="Native ViT", color="blue", alpha=0.7)
        ax4.bar(x + width/2, improved_vals, width, label="Improved ViT", color="red", alpha=0.7)
        ax4.set_xlabel("Statistics", fontsize=12)
        ax4.set_ylabel("Value", fontsize=12)
        ax4.set_title("Statistical Comparison", fontsize=14, fontweight="bold")
        ax4.set_xticks(x)
        ax4.set_xticklabels(metrics)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis="y")
        
        # 添加数值标注
        for i, (nv, iv) in enumerate(zip(native_vals, improved_vals)):
            ax4.text(i - width/2, nv, f"{nv:.4f}", ha="center", va="bottom", fontsize=9)
            ax4.text(i + width/2, iv, f"{iv:.4f}", ha="center", va="bottom", fontsize=9)
    else:
        ax4.text(0.5, 0.5, "Statistics\nNot Available", ha="center", va="center", fontsize=12)
        ax4.axis("off")
    
    plt.tight_layout()
    plt.savefig(f"{save_path}_attention_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"✓ 注意力分布对比图已保存: {save_path}_attention_distribution.png")


def main():
    parser = argparse.ArgumentParser(
        description="注意力权重分布直方图可视化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vit-ckpt", required=True, help="原生ViT模型权重路径")
    parser.add_argument("--improved-ckpt", required=True, help="改进ViT模型权重路径")
    parser.add_argument("--images", nargs="+", required=True, help="待可视化的图片路径列表")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/attention_distribution", help="输出目录")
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
            
            # 提取注意力权重
            vit_attn = extract_attention_weights(vit_model, img_t, "vit")
            improved_attn = extract_attention_weights(improved_model, img_t, "local_global_vit")
            
            # 可视化
            visualize_attention_distribution(vit_attn, improved_attn, save_path)
            
        except Exception as e:
            print(f"[!] 处理 {img_path} 失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
