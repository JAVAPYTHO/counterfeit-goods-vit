"""
增强版可视化脚本：
- 支持 LocalGlobalViT 的局部token选择mask与VCA注意力
- 生成 Attention Rollout 风格热力图并叠加到原图
- 显示预测结果、置信度、类别名称
- 支持并排对比、分离保存等多种可视化模式

用法示例：
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --images path_real.jpg path_fake.jpg --output-dir ../checkpoints/improved/visualization_results/attention
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# 同样兼容两种运行目录
try:
    from improved.models.model_local_vit import LocalGlobalViT  # type: ignore
except ModuleNotFoundError:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.dirname(CURRENT_DIR)
    if PARENT_DIR not in sys.path:
        sys.path.insert(0, PARENT_DIR)
    from model_local_vit import LocalGlobalViT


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


def mask_to_heatmap(mask: torch.Tensor, h: int, w: int, orig_hw: Tuple[int, int]) -> torch.Tensor:
    """将token mask转换为与原图尺寸匹配的热力图"""
    mask = mask.view(1, 1, h, w)
    mask = F.interpolate(mask, size=orig_hw, mode="bilinear", align_corners=False)
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask.squeeze()


def get_class_name(class_idx: int, idx_to_class: Optional[Dict[int, str]]) -> str:
    """根据类别索引获取类别名称"""
    if idx_to_class is None:
        return f"Class {class_idx}"
    return idx_to_class.get(class_idx, f"Class {class_idx}")


class AttentionVisualizer:
    """
    简化版注意力可视化封装，用于后端 API。

    - 与 web/backend/app.py 中的使用方式兼容：
      visualizer = AttentionVisualizer(model)
      attn_maps = visualizer.visualize(tensor)
    - 返回值为多个 2D numpy 数组（例如 [局部mask热力, VCA注意力热力]），
      取值范围约在 [0, 1]，便于直接转为灰度图。
    """

    def __init__(self, model):
        self.model = model
        self.model.eval()

    def visualize(self, img_t: torch.Tensor) -> List[np.ndarray]:
        """
        Args:
            img_t: 预处理后的单张图片 tensor，形状 (C, H, W)
        Returns:
            List[np.ndarray]: 若干个 2D 热力图。
        """
        self.model.eval()
        with torch.no_grad():
            output = self.model(img_t.unsqueeze(0))
            if isinstance(output, tuple):
                logits, extras = output
            else:
                logits, extras = output, {}

        # 期望 LocalGlobalViT 提供这些额外信息
        local_mask = extras.get("local_mask")
        sel_idx = extras.get("local_indices")
        vca_attn = extras.get("vca_attn")

        if local_mask is None or sel_idx is None or vca_attn is None:
            # 回退：返回全 0 热力图
            _, h, w = img_t.shape
            empty = np.zeros((h, w), dtype=np.float32)
            return [empty]

        local_mask = local_mask[0]  # [N]
        sel_idx = sel_idx[0]        # [k]
        vca_attn = vca_attn[0]      # [k]

        n_tokens = local_mask.numel()
        grid_h = grid_w = int(n_tokens ** 0.5)

        # 使用当前特征图尺寸作为目标大小
        _, H, W = img_t.shape
        orig_hw = (H, W)

        # 局部选择 mask 热力
        heat_local = mask_to_heatmap(local_mask, grid_h, grid_w, orig_hw)

        # VCA 注意力映射回全图
        attn_full = torch.zeros_like(local_mask)
        attn_full[sel_idx] = vca_attn
        heat_vca = mask_to_heatmap(attn_full, grid_h, grid_w, orig_hw)

        return [heat_local.cpu().numpy().astype(np.float32),
                heat_vca.cpu().numpy().astype(np.float32)]


def visualize_single(
    model,
    img_t: torch.Tensor,
    raw_img: Image.Image,
    patch_size: int,
    save_path: str,
    idx_to_class: Optional[Dict[int, str]] = None,
    show_pred: bool = True,
    cmap: str = "jet",
    alpha: float = 0.45,
    save_separate: bool = False,
    figsize: Tuple[int, int] = (12, 4),
):
    """
    可视化单张图片的注意力
    
    Args:
        model: 训练好的模型
        img_t: 预处理后的图片tensor
        raw_img: 原始PIL图片
        patch_size: patch大小
        save_path: 保存路径前缀
        idx_to_class: 类别索引到名称的映射
        show_pred: 是否显示预测结果
        cmap: 热力图颜色映射
        alpha: 热力图透明度
        save_separate: 是否单独保存原图和热力图
        figsize: 图片尺寸
    """
    model.eval()
    with torch.no_grad():
        logits, extras = model(img_t.unsqueeze(0))
        local_mask = extras["local_mask"][0]  # [N]
        sel_idx = extras["local_indices"][0]  # [k]
        vca_attn = extras["vca_attn"][0]  # [k]
        
        # 获取预测结果
        probs = F.softmax(logits, dim=1)[0]
        pred_idx = logits.argmax(dim=1).item()
        confidence = probs[pred_idx].item()

    # token网格尺寸
    n_tokens = local_mask.numel()
    grid_h = grid_w = int(n_tokens**0.5)

    # 1) 局部选择mask热力
    orig_hw = (raw_img.height, raw_img.width)  # (H, W)
    heat_local = mask_to_heatmap(local_mask, grid_h, grid_w, orig_hw)

    # 2) VCA注意力：将选中token权重映射回全图
    attn_full = torch.zeros_like(local_mask)
    attn_full[sel_idx] = vca_attn
    heat_vca = mask_to_heatmap(attn_full, grid_h, grid_w, orig_hw)

    # 统计信息
    n_selected = sel_idx.numel()
    total_tokens = local_mask.numel()
    selection_ratio = n_selected / total_tokens
    max_attn = vca_attn.max().item()
    mean_attn = vca_attn.mean().item()

    # 创建并排可视化
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 原图
    axes[0].imshow(raw_img)
    axes[0].set_title("Original Image", fontsize=12, fontweight="bold")
    if show_pred:
        pred_name = get_class_name(pred_idx, idx_to_class)
        axes[0].text(
            0.02, 0.98,
            f"Pred: {pred_name}\nConf: {confidence:.2%}",
            transform=axes[0].transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    axes[0].axis("off")

    # 局部mask热力图
    axes[1].imshow(raw_img)
    im1 = axes[1].imshow(heat_local.cpu(), cmap=cmap, alpha=alpha)
    axes[1].set_title(f"Local Token Selection\n({n_selected}/{total_tokens} tokens, {selection_ratio:.1%})", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # VCA注意力热力图
    axes[2].imshow(raw_img)
    im2 = axes[2].imshow(heat_vca.cpu(), cmap=cmap, alpha=alpha)
    axes[2].set_title(f"VCA Attention\n(Max: {max_attn:.3f}, Mean: {mean_attn:.3f})", fontsize=12, fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(f"{save_path}_combined.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 单独保存每个可视化（如果需要）
    if save_separate:
        # 原图
        plt.figure(figsize=(6, 6))
        plt.imshow(raw_img)
        if show_pred:
            plt.title(f"Pred: {get_class_name(pred_idx, idx_to_class)} | Conf: {confidence:.2%}", fontsize=14)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"{save_path}_original.png", dpi=200, bbox_inches="tight")
        plt.close()

        # 局部mask
        plt.figure(figsize=(6, 6))
        plt.imshow(raw_img)
        plt.imshow(heat_local.cpu(), cmap=cmap, alpha=alpha)
        plt.title(f"Local Token Selection ({n_selected}/{total_tokens})", fontsize=14)
        plt.axis("off")
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(f"{save_path}_local_mask.png", dpi=200, bbox_inches="tight")
        plt.close()

        # VCA注意力
        plt.figure(figsize=(6, 6))
        plt.imshow(raw_img)
        plt.imshow(heat_vca.cpu(), cmap=cmap, alpha=alpha)
        plt.title(f"VCA Attention (Max: {max_attn:.3f})", fontsize=14)
        plt.axis("off")
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(f"{save_path}_vca_attn.png", dpi=200, bbox_inches="tight")
        plt.close()

    return {
        "pred_idx": pred_idx,
        "pred_name": get_class_name(pred_idx, idx_to_class),
        "confidence": confidence,
        "n_selected": n_selected,
        "total_tokens": total_tokens,
        "max_attn": max_attn,
        "mean_attn": mean_attn,
    }


def load_class_mapping(ckpt_path: str) -> Optional[Dict[int, str]]:
    """从checkpoint或同目录的class_to_idx.json加载类别映射"""
    ckpt_dir = os.path.dirname(ckpt_path)
    class_json = os.path.join(ckpt_dir, "class_to_idx.json")
    
    if os.path.exists(class_json):
        with open(class_json, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)
        # 反转映射：idx -> class_name
        return {v: k for k, v in class_to_idx.items()}
    
    # 尝试从checkpoint中读取
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        class_to_idx = ckpt.get("class_to_idx")
        if isinstance(class_to_idx, dict):
            return {v: k for k, v in class_to_idx.items()}
    except:
        pass
    
    return None


def main():
    parser = argparse.ArgumentParser(
        description="增强版Attention可视化 (LocalGlobalViT)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ckpt", required=True, help="训练好的权重路径 (*.pth)")
    parser.add_argument("--images", nargs="+", required=True, help="待可视化的图片路径列表")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/model_interpretability/attention", help="输出目录")
    parser.add_argument("--image-size", type=int, default=224, help="图片尺寸")
    parser.add_argument("--patch-size", type=int, default=16, choices=[16, 32], help="ViT patch大小")
    parser.add_argument("--encoder-layers", type=int, default=12, help="Transformer层数")
    parser.add_argument("--keep-ratio", type=float, default=0.25, help="局部token保留比例")
    parser.add_argument("--local-blocks", type=int, default=2, help="局部注意力层数")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="设备选择")
    parser.add_argument("--cmap", default="jet", choices=["jet", "hot", "viridis", "plasma"], help="热力图颜色映射")
    parser.add_argument("--alpha", type=float, default=0.45, help="热力图透明度 (0-1)")
    parser.add_argument("--no-pred", action="store_true", help="不显示预测结果")
    parser.add_argument("--save-separate", action="store_true", help="单独保存每个可视化（原图、mask、注意力）")
    parser.add_argument("--figsize", type=int, nargs=2, default=[12, 4], metavar=("W", "H"), help="图片尺寸 (宽 高)")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[*] 使用设备: {device}")
    print(f"[*] 加载模型权重: {args.ckpt}")

    # 构建模型并加载权重
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    
    # 加载类别映射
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

    results = []
    for img_path in args.images:
        try:
            print(f"\n[*] 处理图片: {img_path}")
            img_t, raw_img = load_image(img_path, tfm)
            img_t = img_t.to(device)
            fname = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(args.output_dir, fname)
            
            result = visualize_single(
                model,
                img_t,
                raw_img,
                args.patch_size,
                save_path,
                idx_to_class=idx_to_class,
                show_pred=not args.no_pred,
                cmap=args.cmap,
                alpha=args.alpha,
                save_separate=args.save_separate,
                figsize=tuple(args.figsize),
            )
            results.append((img_path, result))
            
            print(f"  ✓ 预测: {result['pred_name']} (置信度: {result['confidence']:.2%})")
            print(f"  ✓ 已保存: {save_path}_combined.png")
            if args.save_separate:
                print(f"  ✓ 已保存分离版本: {save_path}_original.png, {save_path}_local_mask.png, {save_path}_vca_attn.png")
        except Exception as e:
            print(f"[!] 处理 {img_path} 失败: {e}")
            import traceback
            traceback.print_exc()

    # 打印汇总信息
    if results:
        print("\n" + "=" * 60)
        print("可视化汇总:")
        print("=" * 60)
        for img_path, result in results:
            print(f"\n图片: {os.path.basename(img_path)}")
            print(f"  预测类别: {result['pred_name']}")
            print(f"  置信度: {result['confidence']:.2%}")
            print(f"  选中token: {result['n_selected']}/{result['total_tokens']} ({result['n_selected']/result['total_tokens']:.1%})")
            print(f"  VCA注意力: 最大={result['max_attn']:.3f}, 平均={result['mean_attn']:.3f}")
        print("=" * 60)


if __name__ == "__main__":
    main()

