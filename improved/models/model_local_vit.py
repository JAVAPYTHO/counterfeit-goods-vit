import math
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
from torchvision.models.vision_transformer import ViT_B_16_Weights, vit_b_16


class LocalTokenSelector(nn.Module):
    """依据可学习的分数选取最显著的局部补丁，返回索引便于可视化。"""

    def __init__(self, dim: int, keep_ratio: float = 0.25, min_keep: int = 16):
        super().__init__()
        self.keep_ratio = keep_ratio
        self.min_keep = min_keep
        self.score = nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # tokens: [B, N, C] (不含CLS)
        scores = self.score(tokens).squeeze(-1)  # [B, N]
        k = max(self.min_keep, int(tokens.shape[1] * self.keep_ratio))
        k = min(k, tokens.shape[1])
        topk = scores.topk(k, dim=1).indices  # [B, k]

        # 按top-k索引收集局部token
        batch_indices = torch.arange(tokens.size(0), device=tokens.device).unsqueeze(-1)
        selected = tokens[batch_indices, topk]  # [B, k, C]

        # 生成稀疏mask以便可视化
        mask = torch.zeros_like(scores)
        mask.scatter_(1, topk, 1.0)
        return selected, mask, topk


class LocalAttentionBlock(nn.Module):
    """简化的局部注意力 + 前馈层。"""

    def __init__(self, dim: int, num_heads: int = 4, drop: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=drop, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 4, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)  # 自注意力
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class VisualContrastAttention(nn.Module):
    """以CLS为query，对局部token执行对比注意力，强化差异特征。"""

    def __init__(self, dim: int, num_heads: int = 4, drop: float = 0.1):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.dropout = nn.Dropout(drop)
        self.norm = nn.LayerNorm(dim)

    def forward(self, global_feat: torch.Tensor, local_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # global_feat: [B, C], local_tokens: [B, k, C]
        B, k, C = local_tokens.shape
        q = self.q_proj(global_feat).reshape(B, self.num_heads, self.head_dim)
        k_proj = self.k_proj(local_tokens).reshape(B, k, self.num_heads, self.head_dim).transpose(1, 2)  # [B, h, k, d]
        v_proj = self.v_proj(local_tokens).reshape(B, k, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.einsum("bhd,bhkd->bhk", q, k_proj) * self.scale  # [B, h, k]
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bhk,bhkd->bhd", attn, v_proj).reshape(B, C)  # [B, C]
        out = self.out(out)

        # 对比特征：强化与全局差异
        contrast = self.norm(out - global_feat)
        return contrast, attn.mean(dim=1)  # 返回平均注意力便于可视化


class LocalGlobalViT(nn.Module):
    """
    基于ViT骨干的全局-局部融合模型：
    - ViT抽取全局token
    - 局部token选择 + 局部注意力堆叠
    - 视觉对比注意力 (VCA) 强化差异
    - CLS + 局部池化 + VCA 融合后分类
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        patch_size: int = 16,
        encoder_layers: int = 12,
        keep_ratio: float = 0.25,
        min_keep: int = 16,
        local_blocks: int = 2,
        local_heads: int = 4,
        vca_heads: int = 4,
        drop: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        # 使用标准 ImageNet 预训练权重，默认输入 224，更省显存
        if patch_size == 32:
            from torchvision.models.vision_transformer import ViT_B_32_Weights, vit_b_32

            weights = ViT_B_32_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = vit_b_32(weights=weights)
        else:
            weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = vit_b_16(weights=weights)
        self.hidden_dim = backbone.hidden_dim
        backbone.heads = nn.Sequential(nn.Identity())  # 去掉分类头，保持Sequential类型

        # 可选裁剪Transformer层数做超参敏感性
        if encoder_layers is not None:
            encoder_layers = max(1, min(len(backbone.encoder.layers), encoder_layers))
            backbone.encoder.layers = backbone.encoder.layers[:encoder_layers]

        self.backbone = backbone

        self.selector = LocalTokenSelector(self.hidden_dim, keep_ratio=keep_ratio, min_keep=min_keep)
        self.local_layers = nn.ModuleList(
            [LocalAttentionBlock(self.hidden_dim, num_heads=local_heads, drop=drop) for _ in range(local_blocks)]
        )
        self.vca = VisualContrastAttention(self.hidden_dim, num_heads=vca_heads, drop=drop)
        self.fusion = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 3),
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
        
        # 用于提取特征（用于对比损失）
        self.feature_dim = self.hidden_dim

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if "encoder.layers" in name:
                    param.requires_grad = False

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        # 复用torchvision内部流程，输出所有tokens
        n = x.shape[0]
        x = self.backbone._process_input(x)
        cls_token = self.backbone.class_token.expand(n, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.backbone.encoder.pos_embedding
        x = self.backbone.encoder.dropout(x)
        x = self.backbone.encoder.layers(x)
        x = self.backbone.encoder.ln(x)
        return x  # [B, 1+N, C]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tokens = self.forward_tokens(x)
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]

        selected, mask, topk_idx = self.selector(patch_tokens)
        local_feat = selected
        for blk in self.local_layers:
            local_feat = blk(local_feat)
        local_pooled = local_feat.mean(dim=1)

        contrast_feat, attn_map = self.vca(cls_token, local_feat)

        fused = torch.cat([cls_token, local_pooled, contrast_feat], dim=-1)
        fused_features = self.fusion(fused)  # 融合后的特征（用于对比损失）
        logits = self.classifier(fused_features)

        extras = {
            "local_mask": mask,
            "local_indices": topk_idx,
            "local_feat": local_feat,
            "vca_attn": attn_map,
            "fused_features": fused_features,  # 添加融合特征，用于对比损失
        }
        return logits, extras

