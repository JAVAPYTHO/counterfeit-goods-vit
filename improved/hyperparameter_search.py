"""
超参数搜索脚本
支持Optuna和网格搜索两种方式
"""
import argparse
import os
import sys
import json
import time
from typing import Dict, Any, Optional, List
import numpy as np

try:
    import optuna
    from optuna.trial import TrialState
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("[!] Optuna未安装，将使用网格搜索模式")
    print("[!] 安装Optuna: pip install optuna")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.models.model_local_vit import LocalGlobalViT
from improved.train_improved_vit import (
    build_model,
    build_transforms,
    train_one_epoch,
    evaluate,
    build_criterion,
)
from improved.models.losses import CombinedLoss
from improved.experiment_config import ExperimentConfig, get_default_configs


class HyperparameterSearch:
    """超参数搜索类"""
    
    def __init__(self, config: ExperimentConfig, n_trials: int = 50, method: str = "optuna"):
        self.config = config
        self.n_trials = n_trials
        self.method = method
        self.best_trial = None
        self.best_score = -float('inf')
        self.trial_results = []
        
        # 加载数据
        self._load_data()
    
    def _load_data(self):
        """加载数据集"""
        train_transform = build_transforms(
            self.config.data.image_size,
            is_train=True,
            strong_aug=self.config.augmentation.strong_aug
        )
        val_transform = build_transforms(
            self.config.data.image_size,
            is_train=False
        )
        
        train_dataset = datasets.ImageFolder(
            os.path.join(self.config.data.data_root, self.config.data.train_dir),
            transform=train_transform
        )
        val_dataset = datasets.ImageFolder(
            os.path.join(self.config.data.data_root, self.config.data.val_dir),
            transform=val_transform
        )
        
        # 使用较小的batch_size用于快速搜索
        search_batch_size = min(16, self.config.training.batch_size or 32)
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=search_batch_size,
            shuffle=True,
            num_workers=min(4, self.config.data.num_workers or 4),
            pin_memory=self.config.data.pin_memory,
            drop_last=True
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=search_batch_size,
            shuffle=False,
            num_workers=min(4, self.config.data.num_workers or 4),
            pin_memory=self.config.data.pin_memory
        )
        
        self.num_classes = len(train_dataset.classes)
        print(f"[*] 数据集加载完成: 训练集={len(train_dataset)}, 验证集={len(val_dataset)}, 类别数={self.num_classes}")
    
    def _build_model(self, trial_params: Dict[str, Any]) -> nn.Module:
        """构建模型"""
        exp = self.config.model.experiment
        
        if exp == "C":
            model = LocalGlobalViT(
                num_classes=self.num_classes,
                pretrained=self.config.model.pretrained,
                patch_size=trial_params.get("patch_size", self.config.model.patch_size),
                encoder_layers=trial_params.get("encoder_layers", self.config.model.encoder_layers),
                keep_ratio=trial_params.get("keep_ratio", self.config.model.keep_ratio),
                local_blocks=trial_params.get("local_blocks", self.config.model.local_blocks),
            )
        else:
            model = build_model(
                experiment=exp,
                num_classes=self.num_classes,
                pretrained=self.config.model.pretrained,
                patch_size=trial_params.get("patch_size", self.config.model.patch_size),
                encoder_layers=trial_params.get("encoder_layers", self.config.model.encoder_layers),
            )
        
        return model
    
    def _build_criterion(self, trial_params: Dict[str, Any]) -> nn.Module:
        """构建损失函数"""
        loss_type = trial_params.get("loss_type", self.config.loss.loss_type)
        label_smoothing = trial_params.get("label_smoothing", self.config.loss.label_smoothing)
        use_contrastive = self.config.loss.use_contrastive and self.config.model.experiment == "C"
        contrastive_weight = trial_params.get("contrastive_weight", self.config.loss.contrastive_weight)
        
        return build_criterion(
            loss_type=loss_type,
            num_classes=self.num_classes,
            label_smoothing=label_smoothing,
            use_contrastive=use_contrastive,
            contrastive_weight=contrastive_weight,
        )
    
    def _suggest_hyperparameters(self, trial) -> Dict[str, Any]:
        """Optuna建议超参数"""
        params = {}
        
        # 学习率
        params["lr"] = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        
        # 权重衰减
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        
        # Batch size（离散值）
        params["batch_size"] = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
        
        # 学习率调度器参数
        params["warmup_epochs"] = trial.suggest_int("warmup_epochs", 0, 10)
        
        # 数据增强参数（实验B/C）
        if self.config.model.experiment in ["B", "C"]:
            params["mixup_alpha"] = trial.suggest_float("mixup_alpha", 0.1, 1.0)
            params["cutmix_alpha"] = trial.suggest_float("cutmix_alpha", 0.1, 1.0)
        
        # 损失函数参数
        if self.config.model.experiment == "C":
            params["contrastive_weight"] = trial.suggest_float("contrastive_weight", 0.01, 0.5)
            params["keep_ratio"] = trial.suggest_float("keep_ratio", 0.1, 0.5)
        
        # 标签平滑
        params["label_smoothing"] = trial.suggest_float("label_smoothing", 0.0, 0.3)
        
        return params
    
    def _objective(self, trial) -> float:
        """Optuna目标函数"""
        if not OPTUNA_AVAILABLE:
            raise RuntimeError("Optuna未安装")
        import optuna
        
        # 建议超参数
        trial_params = self._suggest_hyperparameters(trial)
        
        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 构建模型
        model = self._build_model(trial_params).to(device)
        
        # 构建损失函数
        criterion = self._build_criterion(trial_params)
        
        # 构建优化器
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=trial_params["lr"],
            weight_decay=trial_params["weight_decay"]
        )
        
        # 快速训练（用于搜索）
        max_epochs = min(10, self.config.training.epochs)  # 搜索时只用10个epoch
        use_amp = device.type == "cuda" and self.config.training.use_amp
        
        # 创建scaler用于混合精度训练
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
        
        best_val_acc = 0.0
        
        for epoch in range(1, max_epochs + 1):
            # 训练
            train_loss, train_acc = train_one_epoch(
                model, self.train_loader, criterion, optimizer, device, scaler,
                use_amp=use_amp,
                use_mixup=self.config.augmentation.mixup,
                mixup_alpha=trial_params.get("mixup_alpha", self.config.augmentation.mixup_alpha),
                use_cutmix=self.config.augmentation.cutmix,
                cutmix_alpha=trial_params.get("cutmix_alpha", self.config.augmentation.cutmix_alpha),
                experiment=self.config.model.experiment,
            )
            
            # 验证
            val_loss, val_acc, val_preds, val_labels, val_probs = evaluate(
                model, self.val_loader, criterion, device, use_amp,
                experiment=self.config.model.experiment,
                collect_preds=False
            )
            
            best_val_acc = max(best_val_acc, val_acc)
            
            # 报告中间结果（用于剪枝）
            trial.report(val_acc, epoch)
            
            # 剪枝：如果当前trial明显不如之前的，提前终止
            if trial.should_prune():
                if OPTUNA_AVAILABLE:
                    raise optuna.TrialPruned()
                else:
                    break
        
        return best_val_acc
    
    def run_optuna_search(self, study_name: str = "hparam_search") -> Dict[str, Any]:
        """运行Optuna搜索"""
        if not OPTUNA_AVAILABLE:
            raise RuntimeError("Optuna未安装，无法运行Optuna搜索")
        
        import optuna
        
        # 创建study
        study = optuna.create_study(
            direction="maximize",
            study_name=study_name,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        )
        
        print(f"[*] 开始Optuna超参数搜索，试验次数: {self.n_trials}")
        print("=" * 80)
        
        study.optimize(self._objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # 获取最佳结果
        self.best_trial = study.best_trial
        self.best_score = study.best_value
        
        print("\n" + "=" * 80)
        print("超参数搜索完成！")
        print("=" * 80)
        print(f"最佳验证准确率: {self.best_score:.4f}")
        print(f"\n最佳超参数:")
        if self.best_trial and hasattr(self.best_trial, 'params'):
            for key, value in self.best_trial.params.items():
                print(f"  {key}: {value}")
        
        return {
            "best_score": self.best_score,
            "best_params": self.best_trial.params,
            "n_trials": len(study.trials),
            "study_name": study_name,
        }
    
    def run_grid_search(self, search_space: Dict[str, List[Any]]) -> Dict[str, Any]:
        """运行网格搜索"""
        import itertools
        
        print(f"[*] 开始网格搜索")
        print("=" * 80)
        
        # 生成所有组合
        keys = list(search_space.keys())
        values = list(search_space.values())
        combinations = list(itertools.product(*values))
        
        print(f"[*] 总共 {len(combinations)} 个组合需要测试")
        
        best_score = -float('inf')
        best_params = None
        
        for i, combo in enumerate(combinations, 1):
            trial_params = dict(zip(keys, combo))
            
            print(f"\n[{i}/{len(combinations)}] 测试参数: {trial_params}")
            
            # 快速评估
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = self._build_model(trial_params).to(device)
            criterion = self._build_criterion(trial_params)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=trial_params.get("lr", self.config.training.lr),
                weight_decay=trial_params.get("weight_decay", self.config.training.weight_decay)
            )
            
            # 快速训练3个epoch
            use_amp = device.type == "cuda"
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
            
            for epoch in range(1, 4):
                train_one_epoch(
                    model, self.train_loader, criterion, optimizer, device, scaler,
                    use_amp=use_amp,
                    use_mixup=self.config.augmentation.mixup,
                    mixup_alpha=trial_params.get("mixup_alpha", self.config.augmentation.mixup_alpha),
                    use_cutmix=self.config.augmentation.cutmix,
                    cutmix_alpha=trial_params.get("cutmix_alpha", self.config.augmentation.cutmix_alpha),
                    experiment=self.config.model.experiment,
                )
            
            val_loss, val_acc, _, _, _ = evaluate(
                model, self.val_loader, criterion, device, use_amp,
                experiment=self.config.model.experiment,
                collect_preds=False
            )
            
            self.trial_results.append({
                "params": trial_params,
                "val_acc": val_acc,
            })
            
            if val_acc > best_score:
                best_score = val_acc
                best_params = trial_params
                print(f"  [√] 当前最佳: {val_acc:.4f}")
        
        self.best_score = best_score
        self.best_params = best_params
        
        print("\n" + "=" * 80)
        print("网格搜索完成！")
        print("=" * 80)
        print(f"最佳验证准确率: {best_score:.4f}")
        print(f"\n最佳超参数:")
        if best_params:
            for key, value in best_params.items():
                print(f"  {key}: {value}")
        
        return {
            "best_score": best_score,
            "best_params": best_params,
            "n_trials": len(combinations),
        }
    
    def save_results(self, filepath: str):
        """保存搜索结果"""
        best_params = {}
        if hasattr(self, "best_params") and self.best_params is not None:
            best_params = self.best_params
        elif self.best_trial and hasattr(self.best_trial, 'params'):
            best_params = self.best_trial.params
        
        results = {
            "best_score": self.best_score,
            "best_params": best_params,
            "trial_results": self.trial_results,
            "config": self.config.to_dict(),
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n[*] 搜索结果已保存: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="超参数搜索")
    parser.add_argument("--config", type=str, default=None, help="实验配置文件路径（YAML）")
    parser.add_argument("--experiment", type=str, default="D", choices=["A", "B", "C", "D"], help="实验类型（D为最终最佳模型）")
    parser.add_argument("--method", type=str, default="optuna", choices=["optuna", "grid"], help="搜索方法")
    parser.add_argument("--n-trials", type=int, default=50, help="Optuna试验次数")
    parser.add_argument("--output", type=str, default="../checkpoints/improved/hparam_search_results.json", help="结果保存路径")
    args = parser.parse_args()
    
    # 加载配置
    if args.config and os.path.exists(args.config):
        config = ExperimentConfig.load_yaml(args.config)
    else:
        configs = get_default_configs()
        config = configs[args.experiment]
    
    print(f"[*] 使用实验配置: {config.name}")
    print(f"[*] 搜索方法: {args.method}")
    
    # 创建搜索器
    searcher = HyperparameterSearch(config, n_trials=args.n_trials, method=args.method)
    
    # 运行搜索
    if args.method == "optuna":
        if not OPTUNA_AVAILABLE:
            print("[!] Optuna未安装，切换到网格搜索")
            args.method = "grid"
    
    if args.method == "optuna":
        results = searcher.run_optuna_search()
        searcher.best_params = results["best_params"]
    else:
        # 网格搜索空间
        search_space = {
            "lr": [1e-4, 3e-4, 1e-3],
            "weight_decay": [1e-5, 1e-4, 1e-3],
            "batch_size": [32, 64],
        }
        if config.model.experiment in ["B", "C"]:
            search_space["mixup_alpha"] = [0.5, 0.8, 1.0]
            search_space["cutmix_alpha"] = [0.5, 1.0]
        if config.model.experiment == "C":
            search_space["contrastive_weight"] = [0.05, 0.1, 0.2]
        
        results = searcher.run_grid_search(search_space)
    
    # 保存结果
    searcher.save_results(args.output)
    
    print(f"\n[*] 搜索完成！最佳参数已保存到: {args.output}")


if __name__ == "__main__":
    main()



