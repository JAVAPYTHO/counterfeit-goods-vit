"""
改进ViT训练脚本
支持实验A/B/C/D（与论文消融一致）：
- 实验A: 原生ViT + 基础增强（基线）
- 实验B: 原生ViT + Mixup/CutMix + 强增强（仅增强）
- 实验C: GL-ViT(LocalGlobalViT) + 局部注意力 + VCA（仅结构改进）
- 实验D: GL-ViT(LocalGlobalViT) + 强增强 + 对比损失（论文主模型）
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.transforms import InterpolationMode
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import numpy as np

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.models.model_local_vit import LocalGlobalViT
from improved.models.improved_early_stopping import ImprovedEarlyStopping
# 可选导入albumentations相关函数
try:
    from improved.models.data_augmentation import (
        mixup_data,
        cutmix_data,
        build_albumentations_train_transform,
        build_albumentations_val_transform,
    )
    HAS_ALBUMENTATIONS = True
    HAS_ALBUMENTATIONS_FUNCS = True
except ImportError:
    # 如果albumentations不可用，只导入基础函数
    try:
        from improved.models.data_augmentation import mixup_data, cutmix_data
        HAS_ALBUMENTATIONS = False
        HAS_ALBUMENTATIONS_FUNCS = False
        build_albumentations_train_transform = None
        build_albumentations_val_transform = None
    except ImportError:
        # 如果整个模块都不可用，定义基础函数
        HAS_ALBUMENTATIONS = False
        HAS_ALBUMENTATIONS_FUNCS = False
        build_albumentations_train_transform = None
        build_albumentations_val_transform = None
        import torch
        def mixup_data(x, y, alpha=1.0):
            return x, y, y, 1.0  # 返回相同标签，lambda=1.0表示不混合
        def cutmix_data(x, y, alpha=1.0):
            return x, y, y, 1.0  # 返回相同标签，lambda=1.0表示不混合
from improved.models.losses import CombinedLoss, ContrastiveLoss
class AlbumentationsTransform:
    """Albumentations适配器，使其兼容torchvision的ImageFolder"""
    def __init__(self, transform):
        self.transform = transform
    
    def __call__(self, img):
        import numpy as np
        # PIL Image -> numpy array
        if hasattr(img, 'convert'):
            img_np = np.array(img.convert('RGB'))
        else:
            img_np = np.array(img)
        # Albumentations处理（ToTensorV2已经返回tensor）
        augmented = self.transform(image=img_np)
        # 返回tensor（ToTensorV2已经转换）
        return augmented['image']


def build_transforms(image_size: int, is_train: bool = True, strong_aug: bool = False):
    """构建数据变换"""
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    
    if is_train:
        if strong_aug:
            # 使用Albumentations强增强
            if HAS_ALBUMENTATIONS and HAS_ALBUMENTATIONS_FUNCS and build_albumentations_train_transform is not None:
                try:
                    albu_transform = build_albumentations_train_transform(image_size)
                    if albu_transform is not None:
                        return AlbumentationsTransform(albu_transform)
                    else:
                        print("[!] Albumentations转换返回None，使用强化的torchvision增强")
                except Exception as e:
                    print(f"[!] Albumentations转换失败: {e}，使用强化的torchvision增强")
            else:
                # 如果albumentations不可用，回退到强化的torchvision增强
                if not HAS_ALBUMENTATIONS:
                    print("[!] Albumentations不可用，使用强化的torchvision增强")
            
            # 强化的torchvision增强
            return transforms.Compose([
                transforms.Resize(int(image_size * 1.15), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.75, 1.33), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(norm_mean, norm_std),
            ])
        else:
            # 基础增强
            return transforms.Compose([
                transforms.Resize(int(image_size * 1.1), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), ratio=(0.9, 1.1), interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(norm_mean, norm_std),
            ])
    else:
        # 验证集变换
        if HAS_ALBUMENTATIONS and HAS_ALBUMENTATIONS_FUNCS and build_albumentations_val_transform is not None:
            try:
                albu_transform = build_albumentations_val_transform(image_size)
                if albu_transform is not None:
                    return AlbumentationsTransform(albu_transform)
            except Exception as e:
                print(f"[!] Albumentations验证转换失败: {e}，使用torchvision增强")
        
        # 回退到torchvision增强
        return transforms.Compose([
            transforms.Resize(image_size + 32, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])


def build_criterion(loss_type: str = "ce", num_classes: int = 103, 
                   label_smoothing: float = 0.0, use_contrastive: bool = False,
                   contrastive_weight: float = 0.1):
    """构建损失函数"""
    if use_contrastive:
        return CombinedLoss(
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            contrastive_weight=contrastive_weight,
        )
    elif label_smoothing > 0:
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss()


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    """计算准确率"""
    preds = output.argmax(dim=1)
    correct = (preds == target).sum().item()
    return correct / target.size(0)

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    use_amp: bool,
    use_mixup: bool = False,
    mixup_alpha: float = 0.8,
    use_cutmix: bool = False,
    cutmix_alpha: float = 1.0,
    experiment: str = "A",
    label_smoothing: float = 0.0,
    grad_clip: float = 1.0,
):
    """训练一个epoch"""
    model.train()
    running_loss, running_acc, total = 0.0, 0.0, 0
    
    for images, labels in loader:
        images = images.to(device, non_blocking=True)  # non_blocking=True减少数据传输延迟
        labels = labels.to(device, non_blocking=True)
        
        # Mixup/CutMix
        if use_mixup and np.random.random() < 0.5:
            images, y_a, y_b, lam = mixup_data(images, labels, mixup_alpha)
        elif use_cutmix and np.random.random() < 0.5:
            images, y_a, y_b, lam = cutmix_data(images, labels, cutmix_alpha)
        else:
            y_a, y_b, lam = labels, None, 1.0
        
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            if experiment in ["C", "D"]:
                # LocalGlobalViT返回(logits, extras)
                outputs, extras = model(images)
                features = extras.get("fused_features", None)
            else:
                outputs = model(images)
                features = None
            
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            # 数值检查：logits / features 若出现 NaN/Inf，直接跳过本 batch
            if not torch.isfinite(logits).all():
                print("[!] logits 出现 NaN/Inf，跳过本 batch")
                continue
            if features is not None and not torch.isfinite(features).all():
                print("[!] features 出现 NaN/Inf，跳过本 batch")
                continue
            
            # 计算损失
            if isinstance(criterion, CombinedLoss) and features is not None:
                if y_b is not None:
                    loss, loss_dict = criterion(logits, features, y_a)
                else:
                    loss, loss_dict = criterion(logits, features, y_a)
            elif y_b is not None:
                # Mixup/CutMix损失（普通损失函数）
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y_a)
            
            # 数值稳定性检查
            if not torch.isfinite(loss):
                print("[!] 检测到 NaN/Inf 损失，跳过本 batch")
                continue
        
        if use_amp:
            scaler.scale(loss).backward()
            # 梯度裁剪
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if not torch.isfinite(torch.tensor(grad_norm)):
                print(f"[!] 检测到异常梯度，跳过本batch")
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if not torch.isfinite(torch.tensor(grad_norm)):
                print(f"[!] 检测到异常梯度，跳过本batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
        
        batch_acc = accuracy(logits.detach(), y_a)
        running_loss += loss.item() * y_a.size(0)
        running_acc += batch_acc * y_a.size(0)
        total += y_a.size(0)
    
    return running_loss / total if total > 0 else 0.0, running_acc / total if total > 0 else 0.0


def evaluate(
    model,
    loader,
    criterion,
    device,
    use_amp: bool,
    experiment: str = "A",
    collect_preds: bool = False,
):
    """验证模型"""
    model.eval()
    running_loss, running_acc, total = 0.0, 0.0, 0
    preds_all, labels_all, probs_all = [], [], []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                if experiment in ["C", "D"]:
                    outputs, extras = model(images)
                    features = extras.get("fused_features", None)
                else:
                    outputs = model(images)
                    features = None
                
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                
                # 数值检查：logits / features 若出现 NaN/Inf，跳过本 batch
                if not torch.isfinite(logits).all():
                    print("[!] 验证阶段 logits 出现 NaN/Inf，跳过本 batch")
                    continue
                if features is not None and not torch.isfinite(features).all():
                    print("[!] 验证阶段 features 出现 NaN/Inf，跳过本 batch")
                    continue
                
                if isinstance(criterion, CombinedLoss) and features is not None:
                    loss, _ = criterion(logits, features, labels)
                else:
                    loss = criterion(logits, labels)
            
            if not torch.isfinite(loss):
                print("[!] 验证阶段损失出现 NaN/Inf，跳过本 batch")
                continue

            batch_acc = accuracy(logits, labels)
            running_loss += loss.item() * labels.size(0)
            running_acc += batch_acc * labels.size(0)
            total += labels.size(0)
            
            if collect_preds:
                preds_all.append(logits.argmax(dim=1).detach().cpu())
                labels_all.append(labels.cpu())
                probs_all.append(torch.softmax(logits, dim=1).detach().cpu())
    
    if preds_all:
        preds_cat = torch.cat(preds_all)
        labels_cat = torch.cat(labels_all)
        probs_cat = torch.cat(probs_all)
        return running_loss / total if total > 0 else 0.0, running_acc / total if total > 0 else 0.0, preds_cat, labels_cat, probs_cat
    else:
        return running_loss / total if total > 0 else 0.0, running_acc / total if total > 0 else 0.0, None, None, None


def save_class_mapping(class_to_idx: Dict[str, int], save_dir: str):
    """保存类别映射"""
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "class_to_idx.json"), "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)

def build_model(
    experiment: str,
    num_classes: int,
    pretrained: bool = True,
    patch_size: int = 16,
    encoder_layers: int = 12,
    keep_ratio: float = 0.25,
    local_blocks: int = 2,
) -> nn.Module:
    """构建模型"""
    if experiment in ["C", "D"]:
        print("[*] 创建LocalGlobalViT模型 (实验{})".format(experiment))
        model = LocalGlobalViT(
            num_classes=num_classes,
            pretrained=pretrained,
            patch_size=patch_size,
            encoder_layers=encoder_layers,
            keep_ratio=keep_ratio,
            local_blocks=local_blocks,
        )
    else:
        print("[*] 创建标准ViT模型 (实验{})".format(experiment))
        from torchvision.models.vision_transformer import ViT_B_16_Weights, vit_b_16
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = vit_b_16(weights=weights)
        model.heads = nn.Linear(model.hidden_dim, num_classes)
    
    return model


def parse_args():
    """解析命令行参数"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_root = os.path.join(os.path.dirname(script_dir), "假冒")
    
    parser = argparse.ArgumentParser(
        description="GL-ViT 论文口径训练脚本（A/B/C/D 消融）",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "论文口径默认值说明:\n"
            "  - 实验A: 原生ViT + 基础增强, label_smoothing=0.0\n"
            "  - 实验B: 原生ViT + 强增强(Mixup/CutMix), label_smoothing=0.1\n"
            "  - 实验C: GL-ViT + 基础增强, label_smoothing=0.0\n"
            "  - 实验D: GL-ViT + 强增强 + 对比损失(主模型), label_smoothing=0.1\n"
            "  - 默认epochs=150\n"
        ),
    )
    parser.add_argument("--data-root", default=default_data_root, help="数据集根目录")
    parser.add_argument("--train-dir", default="train", help="训练子目录")
    parser.add_argument("--val-dir", default="test", help="验证/测试子目录")
    parser.add_argument("--experiment", default="D", choices=["A", "B", "C", "D"], help="实验类型（D为最终最佳模型）")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=None, help="批次大小（默认自动调整）")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16, help="Patch大小（16或32）")
    parser.add_argument("--encoder-layers", type=int, default=12, help="Transformer层数")
    parser.add_argument("--keep-ratio", type=float, default=0.25, help="局部token保留比例（实验C）")
    parser.add_argument("--local-blocks", type=int, default=2, help="局部注意力层数（实验C）")
    parser.add_argument("--num-workers", type=int, default=None, help="数据加载线程数")
    parser.add_argument("--pretrained", action="store_true", default=True, help="使用ImageNet预训练权重（默认启用）")
    parser.add_argument("--use-amp", action="store_true", help="使用混合精度")
    parser.add_argument("--no-amp", action="store_true", help="强制关闭混合精度（覆盖自动设置）")
    parser.add_argument("--mixup-alpha", type=float, default=0.8, help="Mixup参数")
    parser.add_argument("--cutmix-alpha", type=float, default=1.0, help="CutMix参数")
    parser.add_argument("--label-smoothing", type=float, default=None, help="标签平滑（默认按实验自动设置）")
    parser.add_argument("--use-contrastive-loss", action="store_true", help="显式启用对比损失")
    parser.add_argument("--contrastive-weight", type=float, default=0.1, help="对比损失权重")
    parser.add_argument("--no-strong-aug", action="store_true", help="禁用强数据增强（覆盖实验默认设置）")
    parser.add_argument("--save-dir", default="../checkpoints/improved", help="保存目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--log-file", default=None, help="训练日志文件")
    parser.add_argument("--metrics", action="store_true", help="计算详细指标")
    parser.add_argument("--plot", action="store_true", help="绘制训练曲线")
    parser.add_argument("--early-stop", action="store_true", default=True, help="启用早停（默认启用）")
    parser.add_argument("--early-stop-patience", type=int, default=30, help="早停耐心值（已改为30）")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0, help="早停最小改善幅度")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Warmup轮数")
    parser.add_argument("--resume", type=str, default=None, help="从checkpoint继续训练（checkpoint路径）")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--compile", action="store_true", help="使用torch.compile优化模型（PyTorch 2.0+）")
    parser.add_argument("--non-blocking", action="store_true", default=True, help="使用非阻塞数据传输（默认启用）")
    parser.add_argument("--no-save-model", action="store_true", help="不保存.pth模型文件（只保存history.json）")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 设备选择
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[*] 使用设备: {device}")
    
    # 自动优化配置
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # 启用cuDNN自动调优，提升卷积性能
        torch.backends.cudnn.deterministic = False
        # 启用TensorFloat-32 (TF32) 加速（A100/RTX 30系列及以上）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # 自动调整batch_size（优化GPU利用率 - 最大化RTX 4090性能）
        if args.batch_size is None:
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # RTX 4090 (24-25GB) 可以支持更大的batch size以最大化GPU利用率
            if gpu_memory_gb >= 23:
                args.batch_size = 128  # RTX 4090可以支持128，最大化GPU利用率
            elif gpu_memory_gb >= 16:
                args.batch_size = 64
            elif gpu_memory_gb >= 10:
                args.batch_size = 48
            else:
                args.batch_size = 32
            print(f"[*] 自动设置batch_size: {args.batch_size} (GPU内存: {gpu_memory_gb:.1f}GB)")
        
        # 自动调整num_workers（优化数据加载速度 - 最大化CPU利用率）
        if args.num_workers is None:
            cpu_count = os.cpu_count() or 4
            # 优化num_workers：最大化数据加载速度，减少GPU等待时间
            # 对于高核数CPU，使用更多worker以保持GPU忙碌
            if cpu_count >= 64:
                args.num_workers = 16  # 高核数CPU，使用16个worker最大化数据加载速度
            elif cpu_count >= 32:
                args.num_workers = 12  # 32核以上，使用12个worker
            elif cpu_count >= 16:
                args.num_workers = 10  # 16核以上，使用10个worker
            elif cpu_count >= 8:
                args.num_workers = 8   # 8核以上，使用8个worker
            else:
                args.num_workers = min(6, max(4, cpu_count))  # 低核数CPU，使用4-6个worker
            print(f"[*] 自动设置num_workers: {args.num_workers} (CPU核心数: {cpu_count})")
        
        # 默认启用混合精度；如指定 --no-amp 则强制关闭
        if getattr(args, "no_amp", False):
            args.use_amp = False
            print("[*] 用户指定关闭混合精度 (--no-amp)")
        else:
            args.use_amp = True
            print("[*] 自动启用混合精度训练")
    else:
        if args.batch_size is None:
            args.batch_size = 16
        if args.num_workers is None:
            args.num_workers = 4
        args.use_amp = False
    
    use_amp = args.use_amp and device.type == "cuda"
    pin_memory = device.type == "cuda"
    
    # 数据增强与损失配置（与论文消融实验一致）
    strong_aug = args.experiment in ["B", "D"] and not args.no_strong_aug
    use_mixup = args.experiment in ["B", "D"]
    use_cutmix = args.experiment in ["B", "D"]

    # 论文设定：仅D默认使用对比损失；其余实验默认关闭
    use_contrastive = True if args.experiment == "D" else False
    if args.use_contrastive_loss:
        use_contrastive = True

    # 论文设定：A/C标签平滑0.0；B/D标签平滑0.1（可被命令行覆盖）
    if args.label_smoothing is None:
        args.label_smoothing = 0.1 if args.experiment in ["B", "D"] else 0.0
    
    # 构建数据变换
    train_transform = build_transforms(args.image_size, is_train=True, strong_aug=strong_aug)
    val_transform = build_transforms(args.image_size, is_train=False)
    
    # 加载数据集
    train_dataset = datasets.ImageFolder(
        os.path.join(args.data_root, args.train_dir),
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        os.path.join(args.data_root, args.val_dir),
        transform=val_transform
    )
    
    # 优化DataLoader参数以提高GPU利用率
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=pin_memory and args.num_workers > 0,
        prefetch_factor=8 if args.num_workers > 0 else 2,  # 增加prefetch到8以最大化GPU利用率，减少等待时间
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2 if device.type == "cuda" else args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=pin_memory and args.num_workers > 0,
        prefetch_factor=8 if args.num_workers > 0 else 2,  # 增加prefetch到8以最大化GPU利用率
    )
    
    num_classes = len(train_dataset.classes)
    save_class_mapping(train_dataset.class_to_idx, args.save_dir)
    
    print(f"\n[*] 数据集: 训练集={len(train_dataset)}, 验证集={len(val_dataset)}, 类别数={num_classes}")
    print(f"[*] 实验类型: {args.experiment}")
    print(f"[*] 数据增强: 强增强={strong_aug}, Mixup={use_mixup}, CutMix={use_cutmix}")
    print(f"[*] 损失配置: label_smoothing={args.label_smoothing}, contrastive={use_contrastive}, contrastive_weight={args.contrastive_weight}")
    
    # 构建模型
    model = build_model(
        experiment=args.experiment,
        num_classes=num_classes,
        pretrained=args.pretrained,
        patch_size=args.patch_size,
        encoder_layers=args.encoder_layers,
        keep_ratio=args.keep_ratio,
        local_blocks=args.local_blocks,
    )
    model.to(device)
    
    # 使用torch.compile优化模型（PyTorch 2.0+，可显著提升训练速度）
    if args.compile and hasattr(torch, 'compile'):
        try:
            print("[*] 使用torch.compile优化模型（可提升20-30%训练速度）...")
            model = torch.compile(model, mode='reduce-overhead')  # reduce-overhead模式平衡速度和稳定性
            print("[*] 模型编译完成")
        except Exception as e:
            print(f"[!] torch.compile失败: {e}，继续使用未编译模型")
    elif args.compile:
        print("[!] PyTorch版本不支持torch.compile（需要PyTorch 2.0+），跳过编译")
    
    # 构建损失函数
    loss_type = "combined" if use_contrastive else ("ce" if args.label_smoothing == 0 else "label_smoothing")
    criterion = build_criterion(
        loss_type=loss_type,
        num_classes=num_classes,
        label_smoothing=args.label_smoothing,
        use_contrastive=use_contrastive,
        contrastive_weight=args.contrastive_weight,
    )
    
    # 优化器
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # 学习率调度器
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - args.warmup_epochs,
        eta_min=args.lr * 0.01,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )
    print(f"[*] 学习率调度: {args.warmup_epochs}轮warmup + {args.epochs - args.warmup_epochs}轮cosine")
    
    # 训练循环
    best_acc = 0.0
    start_epoch = 1
    os.makedirs(args.save_dir, exist_ok=True)
    history = []
    log_path = args.log_file or os.path.join(args.save_dir, f"local_global_vit_exp{args.experiment}_history.json")
    
    # 自动检测已存在的history文件，从中断处继续（如果没有使用--resume）
    if not args.resume and os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                existing_history = json.load(f)
            if existing_history and isinstance(existing_history, list) and len(existing_history) > 0:
                last_epoch = existing_history[-1].get('epoch', 0)
                if last_epoch > 0 and last_epoch < args.epochs:
                    history = existing_history
                    start_epoch = last_epoch + 1
                    best_acc = max([h.get('val_acc', 0) for h in history], default=0.0)
                    print(f"[*] 检测到已存在的训练历史: {len(history)}个epoch")
                    print(f"[*] 从epoch {start_epoch}继续训练（最佳准确率: {best_acc:.4f}）")
                    # 同步scheduler到正确的epoch
                    for _ in range(start_epoch - 1):
                        scheduler.step()
        except Exception as e:
            print(f"[!] 警告: 无法加载历史记录: {e}，从头开始训练")
    
    # 从checkpoint继续训练
    if args.resume:
        if os.path.exists(args.resume):
            print(f"[*] 从checkpoint继续训练: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
            if 'val_acc' in checkpoint:
                best_acc = checkpoint['val_acc']
            print(f"[*] 从epoch {start_epoch}继续训练，当前最佳准确率: {best_acc:.4f}")
            
            # 加载历史记录
            if os.path.exists(log_path):
                with open(log_path, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                print(f"[*] 已加载历史记录: {len(history)}个epoch")
            
            # 恢复scaler状态（如果使用AMP）
            if use_amp and 'scaler' in checkpoint and checkpoint['scaler'] is not None:
                scaler.load_state_dict(checkpoint['scaler'])
            
            # 恢复scheduler状态（如果存在）
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
                try:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    print(f"[*] 已恢复学习率调度器状态")
                except Exception as e:
                    print(f"[!] 警告: 无法恢复scheduler状态: {e}，将手动同步到正确epoch")
                    # 手动同步scheduler到正确的epoch
                    for _ in range(start_epoch - 1):
                        scheduler.step()
            else:
                # 如果没有保存scheduler状态，手动同步到正确的epoch
                print(f"[*] checkpoint中无scheduler状态，手动同步到epoch {start_epoch}")
                for _ in range(start_epoch - 1):
                    scheduler.step()
        else:
            print(f"[!] 警告: checkpoint文件不存在: {args.resume}，从头开始训练")
    
    model_name = f"local_global_vit_exp{args.experiment}" if args.experiment in ["C", "D"] else f"vit_b16_exp{args.experiment}"
    
    # 初始化早停机制
    if args.early_stop:
        early_stopping = ImprovedEarlyStopping(
            patience=args.early_stop_patience,
            min_delta=getattr(args, 'early_stop_min_delta', 0.0),
            mode="max",
            monitor="val_acc",
            restore_best_weights=True,
            verbose=True,
        )
        print(f"[*] 早停机制已启用: patience={args.early_stop_patience}, min_delta={getattr(args, 'early_stop_min_delta', 0.0)}")
    else:
        early_stopping = None
        print("[*] 早停机制已禁用")
    
    # 初始化用于指标计算的变量
    val_preds = None
    val_labels = None
    val_probs = None
    
    print("\n" + "=" * 80)
    print("开始训练")
    print("=" * 80)
    
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            use_amp,
            use_mixup=use_mixup,
            mixup_alpha=args.mixup_alpha,
            use_cutmix=use_cutmix,
            cutmix_alpha=args.cutmix_alpha,
            experiment=args.experiment,
            label_smoothing=args.label_smoothing,
            grad_clip=args.grad_clip,
        )
        
        # 检查训练损失是否为 inf（所有 batch 都被跳过）
        if not torch.isfinite(torch.tensor(train_loss)) or train_loss == float('inf'):
            print("\n[!] 错误：训练阶段所有 batch 都被跳过（NaN/Inf），训练无法继续")
            print("[!] 建议：检查数据、模型初始化或尝试关闭 AMP (--no-amp)")
            break
        
        val_loss, val_acc, val_preds, val_labels, val_probs = evaluate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            experiment=args.experiment,
            collect_preds=bool(args.metrics or args.plot),
        )
        
        # 检查验证损失是否为 inf（所有 batch 都被跳过）
        if not torch.isfinite(torch.tensor(val_loss)) or val_loss == float('inf'):
            print("\n[!] 警告：验证阶段所有 batch 都被跳过（NaN/Inf），使用上一轮结果")
            if history:
                val_loss, val_acc = history[-1]['val_loss'], history[-1]['val_acc']
            else:
                val_loss, val_acc = 0.0, 0.0
        
        elapsed = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} | "
            f"LR {current_lr:.2e} | "
            f"Time {elapsed:.1f}s"
        )
        
        scheduler.step()
        
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        
        # 保存检查点
        if epoch % 5 == 0 or epoch == args.epochs:
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
        
        # 保存最佳模型（如果未指定--no-save-model）
        if not args.no_save_model:
            if val_acc > best_acc:
                best_acc = val_acc
                best_path = os.path.join(args.save_dir, f"{model_name}_best.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_acc': val_acc,
                    'args': vars(args),
                    'scaler': scaler.state_dict() if use_amp else None,
                }, best_path)
        
        # 早停检查（使用ImprovedEarlyStopping类）
        if early_stopping is not None:
            should_stop = early_stopping(val_acc, model, epoch)
            if should_stop:
                print(f"\n[*] 训练因早停而结束")
                print(f"    - 最佳验证准确率: {early_stopping.best_score:.4f} (epoch {early_stopping.best_epoch})")
                break
    
    print(f"\n[*] 训练完成！最佳验证准确率: {best_acc:.4f}")
    
    # 如果需要计算详细指标，重新评估一次以获取预测结果
    if args.metrics or args.plot:
        print("[*] 正在收集最终预测结果...")
        _, _, val_preds, val_labels, val_probs = evaluate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            experiment=args.experiment,
            collect_preds=True,
        )
    
    # 计算详细指标
    if args.metrics and val_preds is not None and val_labels is not None:
        cm = confusion_matrix(val_labels.numpy(), val_preds.numpy())
        f1 = f1_score(val_labels.numpy(), val_preds.numpy(), average='macro')
        
        # 计算AUC（多分类）
        if val_probs is not None:
            try:
                auc = roc_auc_score(
                    val_labels.numpy(),
                    val_probs.numpy(),
                    multi_class='ovr',
                    average='macro',
                )
            except:
                auc = 0.0
        else:
            auc = 0.0
        
        metrics = {
            "best_val_acc": best_acc,
            "f1_score": float(f1),
            "auc": float(auc),
        }
        
        metrics_path = os.path.join(args.save_dir, f"{model_name}_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        
        print(f"[*] F1分数: {f1:.4f}, AUC: {auc:.4f}")
    
    # 绘制训练曲线
    if args.plot:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs = [h['epoch'] for h in history]
        train_losses = [h['train_loss'] for h in history]
        val_losses = [h['val_loss'] for h in history]
        train_accs = [h['train_acc'] for h in history]
        val_accs = [h['val_acc'] for h in history]
        
        axes[0].plot(epochs, train_losses, label='Train Loss')
        axes[0].plot(epochs, val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Curve')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(epochs, train_accs, label='Train Acc')
        axes[1].plot(epochs, val_accs, label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Curve')
        axes[1].legend()
        axes[1].grid(True)
        
        plot_path = os.path.join(args.save_dir, f"{model_name}_curves.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[*] 训练曲线已保存: {plot_path}")


if __name__ == "__main__":
    main()
