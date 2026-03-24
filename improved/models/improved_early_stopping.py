"""
改进的早停机制
支持min_delta、restore_best_weights、监控多个指标等
"""
import os
import torch
import numpy as np
from typing import Optional, Dict, List, Callable


class ImprovedEarlyStopping:
    """改进的早停机制"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "max",
        monitor: str = "val_acc",
        restore_best_weights: bool = True,
        verbose: bool = True,
    ):
        """
        Args:
            patience: 耐心值，多少个epoch没有改善就停止
            min_delta: 最小改善幅度，小于此值不算改善
            mode: "max" 或 "min"，监控指标是越大越好还是越小越好
            monitor: 监控的指标名称（如 "val_acc", "val_loss"）
            restore_best_weights: 是否在早停时恢复最佳权重
            verbose: 是否打印详细信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.monitor = monitor
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.best_weights = None
        self.early_stop = False
        self.best_epoch = 0
        
        # 记录历史
        self.history: List[Dict] = []
    
    def __call__(self, score: float, model: torch.nn.Module, epoch: int) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前监控指标的分数
            model: 模型
            epoch: 当前epoch
        
        Returns:
            是否应该早停
        """
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(model, epoch)
            return False
        
        # 判断是否改善
        if self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            self._save_checkpoint(model, epoch)
            if self.verbose:
                print(f"[*] 监控指标改善: {self.monitor} = {score:.4f} (最佳: {self.best_score:.4f})")
        else:
            self.counter += 1
            if self.verbose:
                print(f"[*] 监控指标未改善: {self.monitor} = {score:.4f} (最佳: {self.best_score:.4f}, 耐心: {self.counter}/{self.patience})")
        
        # 记录历史
        self.history.append({
            "epoch": epoch,
            "score": score,
            "best_score": self.best_score,
            "counter": self.counter,
        })
        
        # 检查是否早停
        if self.counter >= self.patience:
            self.early_stop = True
            if self.verbose:
                print(f"\n[*] 早停触发！")
                print(f"    - 最佳 {self.monitor}: {self.best_score:.4f} (epoch {self.best_epoch})")
                print(f"    - 当前 {self.monitor}: {score:.4f} (epoch {epoch})")
                print(f"    - 耐心值: {self.patience}")
            
            if self.restore_best_weights and self.best_weights is not None:
                if self.verbose:
                    print(f"[*] 恢复最佳权重 (epoch {self.best_epoch})...")
                model.load_state_dict(self.best_weights)
        
        return self.early_stop
    
    def _save_checkpoint(self, model: torch.nn.Module, epoch: int):
        """保存检查点"""
        if self.restore_best_weights:
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    def get_best_score(self) -> Optional[float]:
        """获取最佳分数"""
        return self.best_score
    
    def get_best_epoch(self) -> int:
        """获取最佳epoch"""
        return self.best_epoch


class MultiMetricEarlyStopping:
    """多指标早停机制（同时监控多个指标）"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitors: Optional[Dict[str, str]] = None,  # {"val_acc": "max", "val_loss": "min"}
        restore_best_weights: bool = True,
        verbose: bool = True,
    ):
        """
        Args:
            patience: 耐心值
            min_delta: 最小改善幅度
            monitors: 监控指标字典，格式为 {指标名: "max"/"min"}
            restore_best_weights: 是否恢复最佳权重
            verbose: 是否打印详细信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.monitors = monitors or {"val_acc": "max", "val_loss": "min"}
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        
        self.counter = 0
        self.best_scores: Dict[str, Optional[float]] = {name: None for name in self.monitors.keys()}
        self.best_weights = None
        self.early_stop = False
        self.best_epoch = 0
        
        self.history: List[Dict] = []
    
    def __call__(self, metrics: Dict[str, float], model: torch.nn.Module, epoch: int) -> bool:
        """
        检查是否应该早停
        
        Args:
            metrics: 指标字典，格式为 {指标名: 分数}
            model: 模型
            epoch: 当前epoch
        
        Returns:
            是否应该早停
        """
        improved = False
        
        # 检查每个监控指标
        for name, mode in self.monitors.items():
            if name not in metrics:
                continue
            
            score = metrics[name]
            
            if self.best_scores[name] is None:
                self.best_scores[name] = score
                improved = True
            else:
                best_score = self.best_scores[name]
                if best_score is not None:
                    if mode == "max":
                        if score > (best_score + self.min_delta):
                            self.best_scores[name] = score
                            improved = True
                    else:
                        if score < (best_score - self.min_delta):
                            self.best_scores[name] = score
                            improved = True
        
        if improved:
            self.best_epoch = epoch
            self.counter = 0
            self._save_checkpoint(model, epoch)
            if self.verbose:
                print(f"[*] 指标改善 (epoch {epoch}):")
                for name, score in metrics.items():
                    if name in self.best_scores:
                        print(f"    - {name}: {score:.4f} (最佳: {self.best_scores[name]:.4f})")
        else:
            self.counter += 1
            if self.verbose:
                print(f"[*] 指标未改善 (耐心: {self.counter}/{self.patience})")
        
        # 记录历史
        self.history.append({
            "epoch": epoch,
            "metrics": metrics.copy(),
            "best_scores": self.best_scores.copy(),
            "counter": self.counter,
        })
        
        # 检查是否早停
        if self.counter >= self.patience:
            self.early_stop = True
            if self.verbose:
                print(f"\n[*] 早停触发！")
                print(f"    - 最佳epoch: {self.best_epoch}")
                for name in self.monitors.keys():
                    best_score = self.best_scores[name]
                    if best_score is not None:
                        print(f"    - 最佳 {name}: {best_score:.4f}")
                    else:
                        print(f"    - 最佳 {name}: N/A")
            
            if self.restore_best_weights and self.best_weights is not None:
                if self.verbose:
                    print(f"[*] 恢复最佳权重 (epoch {self.best_epoch})...")
                model.load_state_dict(self.best_weights)
        
        return self.early_stop
    
    def _save_checkpoint(self, model: torch.nn.Module, epoch: int):
        """保存检查点"""
        if self.restore_best_weights:
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    def get_best_scores(self) -> Dict[str, Optional[float]]:
        """获取最佳分数"""
        return self.best_scores.copy()
    
    def get_best_epoch(self) -> int:
        """获取最佳epoch"""
        return self.best_epoch

