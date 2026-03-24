"""
指数移动平均（EMA）实现
用于训练时维护模型参数的平滑版本，通常能提升模型性能
"""
import torch
import torch.nn as nn
from copy import deepcopy
from typing import Optional


class EMA:
    """指数移动平均（Exponential Moving Average）"""
    
    def __init__(self, model: nn.Module, decay: float = 0.9999, device: Optional[torch.device] = None):
        """
        Args:
            model: 要应用EMA的模型
            decay: EMA衰减系数（0-1之间，越大更新越慢）
            device: 设备
        """
        self.model = model
        self.decay = decay
        self.device = device or next(model.parameters()).device
        
        # 创建EMA参数的影子副本
        self.shadow = {}
        self.backup = {}
        
        # 初始化EMA参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                # EMA更新公式: shadow = decay * shadow + (1 - decay) * param
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        """将EMA参数应用到模型"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                # 备份原始参数
                self.backup[name] = param.data.clone()
                # 应用EMA参数
                param.data = self.shadow[name].clone()
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
        self.backup = {}
    
    def state_dict(self):
        """返回EMA状态字典（用于保存）"""
        return {
            'shadow': self.shadow,
            'decay': self.decay,
        }
    
    def load_state_dict(self, state_dict):
        """加载EMA状态字典"""
        self.shadow = state_dict['shadow']
        self.decay = state_dict.get('decay', self.decay)


def create_ema_model(model: nn.Module, decay: float = 0.9999) -> EMA:
    """创建EMA模型的便捷函数"""
    return EMA(model, decay=decay)



