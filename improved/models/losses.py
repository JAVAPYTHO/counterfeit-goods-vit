"""
损失函数模块：
- 对比损失函数（Contrastive Loss）用于拉大类间距
- Focal Loss用于处理类别不平衡
- 参考Local-Global-VIT的训练方案
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class ContrastiveLoss(nn.Module):
    """
    对比损失函数：拉大类间距
    通过最大化不同类别特征之间的距离，最小化同类特征之间的距离
    """
    
    def __init__(self, margin: float = 1.0, temperature: float = 0.07):
        """
        Args:
            margin: 边界值，用于控制类间距离
            temperature: 温度参数，用于缩放相似度
        """
        super().__init__()
        self.margin = margin
        self.temperature = temperature
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, C] 特征向量
            labels: [B] 标签
        Returns:
            loss: 对比损失值
        """
        batch_size = features.size(0)
        
        # 数值检查：若输入存在 NaN/Inf，直接返回0损失，避免传播异常
        if not torch.isfinite(features).all():
            print("[!] ContrastiveLoss 接收到 NaN/Inf 特征，返回0损失")
            return features.new_tensor(0.0)
        if not torch.isfinite(labels).all():
            print("[!] ContrastiveLoss 接收到 NaN/Inf 标签，返回0损失")
            return features.new_tensor(0.0)
        
        # 归一化特征
        features = F.normalize(features, p=2, dim=1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.t())  # [B, B]
        similarity_matrix = similarity_matrix / self.temperature
        
        # 创建标签mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.t()).float()  # [B, B]
        
        # 分离正样本对和负样本对
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        
        # 计算exp
        exp_logits = torch.exp(logits)
        
        # 正样本对：同类
        pos_mask = mask - torch.eye(batch_size, device=mask.device)
        pos_similarity = (pos_mask * similarity_matrix).sum(dim=1) / (pos_mask.sum(dim=1) + 1e-8)
        
        # 负样本对：不同类
        neg_mask = 1 - mask
        neg_similarity = (neg_mask * similarity_matrix).sum(dim=1) / (neg_mask.sum(dim=1) + 1e-8)
        
        # 对比损失：使用margin-based形式确保损失非负
        # 目标：最大化同类相似度，最小化不同类相似度
        # 当 pos_similarity > neg_similarity + margin 时，损失为0（已满足要求）
        # 否则，损失 = margin - (pos_similarity - neg_similarity)
        pos_mean = pos_similarity.mean()
        neg_mean = neg_similarity.mean()
        loss = F.relu(self.margin - (pos_mean - neg_mean))
        
        return loss


class CombinedLoss(nn.Module):
    """
    组合损失：交叉熵 + 对比损失
    """
    
    def __init__(
        self,
        num_classes: int,
        contrastive_weight: float = 0.1,
        label_smoothing: float = 0.0,
        margin: float = 1.0,
        temperature: float = 0.07,
    ):
        """
        Args:
            num_classes: 类别数
            contrastive_weight: 对比损失权重
            label_smoothing: 标签平滑参数
            margin: 对比损失的margin
            temperature: 对比损失的温度参数
        """
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.contrastive_loss = ContrastiveLoss(margin=margin, temperature=temperature)
        self.contrastive_weight = contrastive_weight
    
    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            logits: [B, num_classes] 分类logits
            features: [B, C] 特征向量
            labels: [B] 标签
        Returns:
            total_loss: 总损失
            loss_dict: 损失分解
        """
        # 交叉熵损失
        ce_loss = self.ce_loss(logits, labels)
        
        # 对比损失
        contrastive_loss = self.contrastive_loss(features, labels)
        
        # 组合损失
        total_loss = ce_loss + self.contrastive_weight * contrastive_loss
        
        loss_dict = {
            "ce_loss": ce_loss.item(),
            "contrastive_loss": contrastive_loss.item(),
            "total_loss": total_loss.item(),
        }
        
        return total_loss, loss_dict

