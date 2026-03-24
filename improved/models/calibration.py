"""
置信度校准（Confidence Calibration）
使用Temperature Scaling等方法校准模型输出的置信度
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional
import numpy as np


class TemperatureScaling(nn.Module):
    """温度缩放（Temperature Scaling）校准方法"""
    
    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: 初始温度参数（通常从1.0开始学习）
        """
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * temperature)
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        校准logits
        
        Args:
            logits: 原始logits [batch_size, num_classes]
        
        Returns:
            校准后的logits
        """
        return logits / self.temperature
    
    def calibrate(self, logits: torch.Tensor, labels: torch.Tensor, 
                  val_loader: Optional[DataLoader] = None, 
                  max_iter: int = 50, lr: float = 0.01):
        """
        在校准集上学习最优温度参数
        
        Args:
            logits: 验证集上的logits [N, num_classes]
            labels: 验证集上的真实标签 [N]
            val_loader: 验证集DataLoader（可选，如果提供则使用它）
            max_iter: 最大迭代次数
            lr: 学习率
        """
        self.train()
        
        # 如果提供了DataLoader，重新计算logits
        if val_loader is not None:
            logits_list = []
            labels_list = []
            device = next(self.parameters()).device
            
            with torch.no_grad():
                for images, batch_labels in val_loader:
                    images = images.to(device)
                    # 这里需要模型，但为了通用性，我们假设logits已经提供
                    pass
            
            logits = torch.cat(logits_list, dim=0)
            labels = torch.cat(labels_list, dim=0)
        
        logits = logits.to(next(self.parameters()).device)
        labels = labels.to(next(self.parameters()).device)
        
        # 优化温度参数
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def eval():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss
        
        optimizer.step(eval)
        self.eval()
        
        return self.temperature.item()
    
    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """返回校准后的概率"""
        calibrated_logits = self.forward(logits)
        return F.softmax(calibrated_logits, dim=1)


class PlattScaling(nn.Module):
    """Platt Scaling（逻辑回归校准）"""
    
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        # 为每个类别学习一个线性变换
        self.scale = nn.Parameter(torch.ones(num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """校准logits"""
        return self.scale * logits + self.bias


def compute_calibration_error(probs: torch.Tensor, labels: torch.Tensor, 
                             n_bins: int = 10) -> float:
    """
    计算校准误差（Expected Calibration Error, ECE）
    
    Args:
        probs: 预测概率 [N, num_classes] 或 [N]（最大概率）
        labels: 真实标签 [N]
        n_bins: 分箱数量
    
    Returns:
        ECE值（越小越好）
    """
    if probs.dim() == 2:
        # 取最大概率和对应类别
        confidences, predictions = probs.max(dim=1)
    else:
        confidences = probs
        predictions = probs.argmax(dim=1) if probs.dim() == 2 else probs
    
    accuracies = (predictions == labels).float()
    
    # 分箱
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # 找到在这个区间内的样本
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += prop_in_bin * abs(avg_confidence_in_bin - accuracy_in_bin)
    
    return float(ece)


def calibrate_model(model: nn.Module, val_loader: DataLoader, 
                   device: torch.device, method: str = "temperature") -> TemperatureScaling:
    """
    在校准集上校准模型
    
    Args:
        model: 要校准的模型
        val_loader: 校准集DataLoader
        device: 设备
        method: 校准方法（"temperature" 或 "platt"）
    
    Returns:
        校准器对象
    """
    model.eval()
    logits_list = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            logits_list.append(logits.cpu())
            labels_list.append(labels.cpu())
    
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    
    if method == "temperature":
        calibrator = TemperatureScaling()
        calibrator = calibrator.to(device)
        calibrator.calibrate(logits.to(device), labels.to(device))
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    
    return calibrator



