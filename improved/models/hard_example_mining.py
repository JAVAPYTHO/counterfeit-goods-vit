"""
难例挖掘（Hard Example Mining）
针对长尾类别和难分类样本的处理策略
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional
import numpy as np
from collections import Counter


class HardExampleMiner:
    """难例挖掘器"""
    
    def __init__(self, model: nn.Module, device: torch.device, 
                 top_k: int = 100, threshold: float = 0.5):
        """
        Args:
            model: 模型
            device: 设备
            top_k: 保留的难例数量
            threshold: 难例阈值（置信度低于此值的视为难例）
        """
        self.model = model
        self.device = device
        self.top_k = top_k
        self.threshold = threshold
    
    def find_hard_examples(self, dataloader: DataLoader) -> List[int]:
        """
        在数据集中找到难例
        
        Returns:
            难例索引列表
        """
        self.model.eval()
        hard_examples = []
        losses = []
        
        with torch.no_grad():
            for idx, (images, labels) in enumerate(dataloader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                
                # 计算损失
                loss = F.cross_entropy(logits, labels, reduction='none')
                probs = F.softmax(logits, dim=1)
                confidences = probs.max(dim=1)[0]
                
                # 找到难例（高损失或低置信度）
                batch_size = images.size(0)
                actual_batch_size = dataloader.batch_size if dataloader.batch_size is not None else batch_size
                for i, (l, conf) in enumerate(zip(loss, confidences)):
                    if l.item() > self.threshold or conf.item() < self.threshold:
                        # 计算全局索引：考虑实际批次大小（最后一个批次可能小于batch_size）
                        global_idx = idx * actual_batch_size + i
                        hard_examples.append(global_idx)
                        losses.append(l.item())
        
        # 按损失排序，保留top_k个最难的
        if len(hard_examples) > self.top_k:
            sorted_indices = np.argsort(losses)[::-1][:self.top_k]
            hard_examples = [hard_examples[i] for i in sorted_indices]
        
        return hard_examples


class FocalLossWithMining(nn.Module):
    """结合难例挖掘的Focal Loss"""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, 
                 mining_ratio: float = 0.3):
        """
        Args:
            alpha: Focal Loss的alpha参数
            gamma: Focal Loss的gamma参数
            mining_ratio: 难例挖掘比例（保留多少比例的难例）
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.mining_ratio = mining_ratio
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算Focal Loss（自动进行难例挖掘）"""
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        # 难例挖掘：只保留损失最大的样本
        if self.mining_ratio < 1.0:
            num_keep = int(len(focal_loss) * self.mining_ratio)
            if num_keep < len(focal_loss):
                _, indices = focal_loss.topk(num_keep)
                focal_loss = focal_loss[indices]
        
        return focal_loss.mean()


class ClassBalancedSampler:
    """类别平衡采样器（针对长尾分布）"""
    
    def __init__(self, dataset: Dataset, num_samples: Optional[int] = None):
        """
        Args:
            dataset: 数据集（需要是ImageFolder类型）
            num_samples: 每个epoch的样本数（None表示使用原始数量）
        """
        self.dataset = dataset
        self.num_samples = num_samples
        
        # 统计每个类别的样本数
        if hasattr(dataset, 'targets'):
            self.targets = dataset.targets  # type: ignore
        else:
            # 如果是ImageFolder，需要手动统计
            self.targets = []
            i = 0
            try:
                # 尝试获取长度
                if hasattr(dataset, '__len__'):
                    dataset_len = len(dataset)  # type: ignore
                    self.targets = [dataset[i][1] for i in range(dataset_len)]
                else:
                    # 如果无法获取长度，逐个访问
                    while True:
                        try:
                            _, label = dataset[i]
                            self.targets.append(label)
                            i += 1
                        except (IndexError, KeyError):
                            break
            except (TypeError, AttributeError):
                # 如果无法获取长度，尝试其他方法
                i = 0
                try:
                    while True:
                        _, label = dataset[i]
                        self.targets.append(label)
                        i += 1
                except (IndexError, KeyError):
                    pass
        
        self.class_counts = Counter(self.targets)
        self.num_classes = len(self.class_counts)
        
        # 计算每个类别的权重（样本数越少，权重越大）
        total_samples = sum(self.class_counts.values())
        self.class_weights = {
            cls: total_samples / (self.num_classes * count)
            for cls, count in self.class_counts.items()
        }
    
    def get_weights(self) -> List[float]:
        """获取每个样本的权重"""
        weights = [self.class_weights[target] for target in self.targets]
        return weights
    
    def get_sampler(self):
        """获取WeightedRandomSampler"""
        from torch.utils.data import WeightedRandomSampler
        
        weights = self.get_weights()
        num_samples = self.num_samples or len(weights)
        
        return WeightedRandomSampler(
            weights=weights,
            num_samples=num_samples,
            replacement=True
        )


def compute_class_weights(dataset: Dataset) -> torch.Tensor:
    """
    计算类别权重（用于加权损失函数）
    
    Returns:
        类别权重tensor [num_classes]
    """
    if hasattr(dataset, 'targets'):
        targets = dataset.targets  # type: ignore
    else:
        # 如果是ImageFolder，需要手动统计
        targets = []
        i = 0
        try:
            # 尝试获取长度
            if hasattr(dataset, '__len__'):
                dataset_len = len(dataset)  # type: ignore
                targets = [dataset[i][1] for i in range(dataset_len)]
            else:
                # 如果无法获取长度，逐个访问
                while True:
                    try:
                        _, label = dataset[i]
                        targets.append(label)
                        i += 1
                    except (IndexError, KeyError):
                        break
        except (TypeError, AttributeError):
            # 如果无法获取长度，尝试其他方法
            i = 0
            try:
                while True:
                    _, label = dataset[i]
                    targets.append(label)
                    i += 1
            except (IndexError, KeyError):
                pass
    
    class_counts = Counter(targets)
    num_classes = len(class_counts)
    total_samples = len(targets)
    
    # 计算权重：总样本数 / (类别数 * 该类样本数)
    weights = torch.zeros(num_classes)
    for cls, count in class_counts.items():
        weights[cls] = total_samples / (num_classes * count)
    
    return weights



