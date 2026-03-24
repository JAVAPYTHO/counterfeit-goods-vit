"""
学习率查找器（LR Finder）
基于fastai的LR Range Test方法
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.train_improved_vit import build_transforms
from improved.models.model_local_vit import LocalGlobalViT
from improved.experiment_config import ExperimentConfig, get_default_configs


class LRFinder:
    """学习率查找器"""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        start_lr: float = 1e-7,
        end_lr: float = 10.0,
        num_iter: int = 100,
        smooth_f: float = 0.05,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.num_iter = num_iter
        self.smooth_f = smooth_f
        
        self.lrs = []
        self.losses = []
        self.best_lr = None
        
    def _reset_optimizer(self, lr: float):
        """重置优化器的学习率"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def _smooth_loss(self, loss: float) -> float:
        """平滑损失值"""
        if len(self.losses) == 0:
            return loss
        return self.smooth_f * loss + (1 - self.smooth_f) * self.losses[-1]
    
    def find(
        self,
        train_loader: DataLoader,
        use_amp: bool = True,
        skip_start: int = 10,
        skip_end: int = 5,
    ) -> Tuple[float, float]:
        """
        查找最优学习率
        
        Returns:
            (best_lr, min_loss): 最佳学习率和最小损失
        """
        self.model.train()
        
        # 保存初始状态
        initial_state = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        
        # 生成学习率序列（指数增长）
        lr_mult = (self.end_lr / self.start_lr) ** (1.0 / self.num_iter)
        current_lr = self.start_lr
        
        print(f"[*] 开始LR Range Test")
        print(f"[*] 学习率范围: {self.start_lr:.2e} -> {self.end_lr:.2e}")
        print(f"[*] 迭代次数: {self.num_iter}")
        print("=" * 80)
        
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        iterator = iter(train_loader)
        
        for i in range(self.num_iter):
            # 更新学习率
            self._reset_optimizer(current_lr)
            self.lrs.append(current_lr)
            
            # 获取一个batch
            try:
                images, labels = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                images, labels = next(iterator)
            
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # 前向传播
            self.optimizer.zero_grad()
            if use_amp and scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs
                    loss = self.criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
            else:
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()
            
            # 记录损失
            loss_val = loss.item()
            smoothed_loss = self._smooth_loss(loss_val)
            self.losses.append(smoothed_loss)
            
            # 更新学习率
            current_lr *= lr_mult
            
            # 打印进度
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{self.num_iter}] LR: {self.lrs[-1]:.2e}, Loss: {smoothed_loss:.4f}")
            
            # 如果损失爆炸，提前停止
            if smoothed_loss > 10 * (self.losses[0] if len(self.losses) > 0 else 1.0):
                print(f"\n[!] 损失爆炸，提前停止 (iter {i+1})")
                break
        
        # 恢复初始状态
        self.model.load_state_dict(initial_state['model'])
        self.optimizer.load_state_dict(initial_state['optimizer'])
        
        # 找到最佳学习率（损失下降最快的点）
        if len(self.losses) > skip_start + skip_end:
            # 跳过开头和结尾的不稳定部分
            valid_losses = self.losses[skip_start:-skip_end]
            valid_lrs = self.lrs[skip_start:-skip_end]
            
            # 计算损失梯度（负梯度最大的点）
            losses_grad = np.gradient(valid_losses)
            best_idx = np.argmin(losses_grad)  # 损失下降最快
            self.best_lr = valid_lrs[best_idx]
            min_loss = valid_losses[best_idx]
        else:
            # 如果数据太少，选择损失最小的点
            best_idx = np.argmin(self.losses)
            self.best_lr = self.lrs[best_idx]
            min_loss = self.losses[best_idx]
        
        print("\n" + "=" * 80)
        print(f"[*] LR Range Test完成")
        print(f"[*] 建议学习率: {self.best_lr:.2e}")
        print(f"[*] 最小损失: {min_loss:.4f}")
        print("=" * 80)
        
        return self.best_lr, min_loss
    
    def plot(self, save_path: Optional[str] = None, skip_start: int = 10, skip_end: int = 5):
        """绘制学习率曲线"""
        if len(self.lrs) == 0 or len(self.losses) == 0:
            print("[!] 没有数据可绘制，请先运行find()")
            return
        
        # 跳过不稳定部分
        if len(self.losses) > skip_start + skip_end:
            plot_lrs = self.lrs[skip_start:-skip_end]
            plot_losses = self.losses[skip_start:-skip_end]
        else:
            plot_lrs = self.lrs
            plot_losses = self.losses
        
        plt.figure(figsize=(10, 6))
        plt.plot(plot_lrs, plot_losses)
        plt.xscale('log')
        plt.xlabel('Learning Rate', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('LR Range Test', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # 标记最佳学习率
        if self.best_lr:
            plt.axvline(x=self.best_lr, color='r', linestyle='--', label=f'Best LR: {self.best_lr:.2e}')
            plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"[*] LR曲线已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="学习率查找器")
    parser.add_argument("--config", type=str, default=None, help="实验配置文件路径（YAML）")
    parser.add_argument("--experiment", type=str, default="D", choices=["A", "B", "C", "D"], help="实验类型（D为最终最佳模型）")
    parser.add_argument("--data-root", type=str, default="../假冒", help="数据集根目录")
    parser.add_argument("--train-dir", type=str, default="train", help="训练子目录")
    parser.add_argument("--start-lr", type=float, default=1e-7, help="起始学习率")
    parser.add_argument("--end-lr", type=float, default=10.0, help="结束学习率")
    parser.add_argument("--num-iter", type=int, default=100, help="迭代次数")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    parser.add_argument("--output", type=str, default="../checkpoints/improved/lr_finder.png", help="输出图片路径")
    args = parser.parse_args()
    
    # 加载配置
    if args.config and os.path.exists(args.config):
        config = ExperimentConfig.load_yaml(args.config)
    else:
        configs = get_default_configs()
        config = configs[args.experiment]
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 使用设备: {device}")
    
    # 加载数据
    train_transform = build_transforms(
        config.data.image_size,
        is_train=True,
        strong_aug=config.augmentation.strong_aug
    )
    
    train_dataset = datasets.ImageFolder(
        os.path.join(args.data_root, args.train_dir),
        transform=train_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(4, config.data.num_workers or 4),
        pin_memory=config.data.pin_memory,
    )
    
    num_classes = len(train_dataset.classes)
    print(f"[*] 数据集: {len(train_dataset)} 样本, {num_classes} 类别")
    
    # 构建模型
    if config.model.experiment == "C":
        model = LocalGlobalViT(
            num_classes=num_classes,
            pretrained=config.model.pretrained,
            patch_size=config.model.patch_size,
            encoder_layers=config.model.encoder_layers,
            keep_ratio=config.model.keep_ratio,
            local_blocks=config.model.local_blocks,
        ).to(device)
    else:
        # 使用build_model函数构建基线ViT模型
        from improved.train_improved_vit import build_model
        model = build_model(
            experiment=config.model.experiment,
            num_classes=num_classes,
            pretrained=config.model.pretrained,
            patch_size=config.model.patch_size,
            encoder_layers=config.model.encoder_layers,
            keep_ratio=getattr(config.model, 'keep_ratio', 0.25),
            local_blocks=getattr(config.model, 'local_blocks', 2),
        ).to(device)
    
    # 构建优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), lr=args.start_lr)
    criterion = nn.CrossEntropyLoss()
    
    # 创建LR Finder
    lr_finder = LRFinder(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        start_lr=args.start_lr,
        end_lr=args.end_lr,
        num_iter=args.num_iter,
    )
    
    # 运行查找
    use_amp = device.type == "cuda" and config.training.use_amp
    best_lr, min_loss = lr_finder.find(train_loader, use_amp=use_amp)
    
    # 绘制曲线
    lr_finder.plot(save_path=args.output)
    
    print(f"\n[*] 建议使用学习率: {best_lr:.2e}")
    print(f"[*] 可以尝试的学习率范围: {best_lr/10:.2e} ~ {best_lr:.2e}")


if __name__ == "__main__":
    main()



