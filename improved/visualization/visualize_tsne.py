"""
t-SNE特征分布可视化：
- 提取模型特征（CLS token或融合特征）
- 使用t-SNE降维到2D
- 可视化真假商品特征的聚类效果

用法示例：
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expC_best.pth --data-root ../假冒 --val-dir test --output-dir ../checkpoints/improved/visualization_results/tsne
"""
import argparse
import json
import os
import sys
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

try:
    from improved.models.model_local_vit import LocalGlobalViT  # type: ignore
except ModuleNotFoundError:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.dirname(CURRENT_DIR)
    if PARENT_DIR not in sys.path:
        sys.path.insert(0, PARENT_DIR)
    from model_local_vit import LocalGlobalViT


def extract_features(model, loader, device, use_cls_only: bool = False):
    """提取模型特征"""
    model.eval()
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            if use_cls_only:
                # 只使用CLS token
                tokens = model.forward_tokens(images)
                feats = tokens[:, 0].cpu().numpy()  # [B, C]
            else:
                # 使用融合特征（CLS + 局部 + 对比）
                tokens = model.forward_tokens(images)
                cls_token = tokens[:, 0]
                patch_tokens = tokens[:, 1:]
                
                selected, _, _ = model.selector(patch_tokens)
                local_feat = selected
                for blk in model.local_layers:
                    local_feat = blk(local_feat)
                local_pooled = local_feat.mean(dim=1)
                
                contrast_feat, _ = model.vca(cls_token, local_feat)
                fused = torch.cat([cls_token, local_pooled, contrast_feat], dim=-1)
                feats = fused.cpu().numpy()  # [B, 3*C]
            
            features_list.append(feats)
            labels_list.append(labels.cpu().numpy())
    
    features = np.vstack(features_list)
    labels = np.hstack(labels_list)
    return features, labels


def load_class_mapping(ckpt_path: str) -> Optional[Dict[int, str]]:
    """加载类别映射"""
    ckpt_dir = os.path.dirname(ckpt_path)
    class_json = os.path.join(ckpt_dir, "class_to_idx.json")
    
    if os.path.exists(class_json):
        with open(class_json, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)
        return {v: k for k, v in class_to_idx.items()}
    
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        class_to_idx = ckpt.get("class_to_idx")
        if isinstance(class_to_idx, dict):
            return {v: k for k, v in class_to_idx.items()}
    except:
        pass
    
    return None


def main():
    parser = argparse.ArgumentParser(description="t-SNE特征分布可视化")
    parser.add_argument("--ckpt", required=True, help="模型权重路径")
    parser.add_argument("--data-root", required=True, help="数据集根目录")
    parser.add_argument("--val-dir", default="test", help="验证/测试子目录")
    parser.add_argument("--output-dir", default="../checkpoints/improved/visualization_results/model_interpretability/tsne", help="输出目录")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16, choices=[16, 32])
    parser.add_argument("--encoder-layers", type=int, default=12)
    parser.add_argument("--keep-ratio", type=float, default=0.25)
    parser.add_argument("--local-blocks", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--use-cls-only", action="store_true", help="只使用CLS token特征（否则使用融合特征）")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE困惑度")
    parser.add_argument("--n-samples", type=int, default=1000, help="采样数量（0表示全部）")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[*] 使用设备: {device}")
    print(f"[*] 加载模型: {args.ckpt}")

    # 构建模型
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

    # 数据加载
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    val_tfms = transforms.Compose([
        transforms.Resize(args.image_size + 32, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    
    val_dataset = datasets.ImageFolder(os.path.join(args.data_root, args.val_dir), transform=val_tfms)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"[*] 提取特征...")
    features, labels = extract_features(model, val_loader, device, use_cls_only=args.use_cls_only)
    print(f"[*] 特征形状: {features.shape}, 标签数量: {len(labels)}")

    # 采样（如果指定）
    if args.n_samples > 0 and len(labels) > args.n_samples:
        np.random.seed(args.random_seed)
        indices = np.random.choice(len(labels), args.n_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        print(f"[*] 采样到 {args.n_samples} 个样本")

    # t-SNE降维
    print(f"[*] 执行t-SNE降维（困惑度={args.perplexity}）...")
    tsne = TSNE(n_components=2, perplexity=args.perplexity, random_state=args.random_seed, verbose=1)
    features_2d = tsne.fit_transform(features)

    # 可视化
    plt.figure(figsize=(12, 8))
    
    # 按类别绘制
    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        class_name = idx_to_class.get(int(label), f"Class {label}") if idx_to_class else f"Class {label}"
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[i]], label=class_name, alpha=0.6, s=20)
    
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.title(f"Feature Distribution Visualization (t-SNE, perplexity={args.perplexity})", fontsize=14, fontweight="bold")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    feat_type = "cls_only" if args.use_cls_only else "fused"
    save_path = os.path.join(args.output_dir, f"tsne_{feat_type}_p{args.perplexity}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"[*] 已保存: {save_path}")
    plt.close()

    # 真假商品对比（如果是二分类或可以区分真假）
    if idx_to_class:
        true_labels = [k for k, v in idx_to_class.items() if v.startswith("True")]
        false_labels = [k for k, v in idx_to_class.items() if v.startswith("False")]
        
        if true_labels and false_labels:
            plt.figure(figsize=(10, 8))
            
            # 真品
            true_mask = np.isin(labels, true_labels)
            plt.scatter(features_2d[true_mask, 0], features_2d[true_mask, 1], 
                       c="green", label="Real Products (True)", alpha=0.6, s=30, marker="o")
            
            # 假货
            false_mask = np.isin(labels, false_labels)
            plt.scatter(features_2d[false_mask, 0], features_2d[false_mask, 1], 
                       c="red", label="Fake Products (False)", alpha=0.6, s=30, marker="s")
            
            plt.xlabel("t-SNE Dimension 1", fontsize=12)
            plt.ylabel("t-SNE Dimension 2", fontsize=12)
            plt.title("Real vs Fake Product Feature Distribution Comparison", fontsize=14, fontweight="bold")
            plt.legend(fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            save_path_contrast = os.path.join(args.output_dir, f"tsne_true_false_contrast_p{args.perplexity}.png")
            plt.savefig(save_path_contrast, dpi=200, bbox_inches="tight")
            print(f"[*] 已保存对比图: {save_path_contrast}")
            plt.close()


if __name__ == "__main__":
    main()


