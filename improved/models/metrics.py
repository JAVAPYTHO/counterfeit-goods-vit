"""
评估指标模块：实现6大评估指标
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数 (F1-Score)
- 特异度 (Specificity)
- AUC (Area Under Curve)
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from typing import Dict, List, Tuple, Optional
import torch


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                     y_proba: Optional[np.ndarray] = None,
                     average: str = "macro") -> Dict[str, float]:
    """
    计算6大评估指标
    
    Args:
        y_true: 真实标签 [N]
        y_pred: 预测标签 [N]
        y_proba: 预测概率 [N, num_classes] (可选，用于AUC)
        average: 平均方式 ('macro', 'micro', 'weighted', 'binary')
    Returns:
        metrics: 指标字典
    """
    metrics = {}
    
    # 1. 准确率
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    
    # 2. 精确率
    try:
        metrics["precision"] = float(precision_score(y_true, y_pred, average=average, zero_division=0))
    except:
        metrics["precision"] = 0.0
    
    # 3. 召回率
    try:
        metrics["recall"] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
    except:
        metrics["recall"] = 0.0
    
    # 4. F1分数
    try:
        metrics["f1"] = float(f1_score(y_true, y_pred, average=average, zero_division=0))
    except:
        metrics["f1"] = 0.0
    
    # 5. 特异度（需要混淆矩阵）
    try:
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["specificity"] = float(tn / (tn + fp + 1e-8))
        else:
            # 多类别：计算每个类别的特异度然后平均
            specificities = []
            for i in range(len(cm)):
                tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
                fp = cm[:, i].sum() - cm[i, i]
                specificities.append(tn / (tn + fp + 1e-8))
            metrics["specificity"] = float(np.mean(specificities))
    except:
        metrics["specificity"] = 0.0
    
    # 6. AUC
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                # 二分类
                metrics["auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                # 多分类
                metrics["auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average=average))
        except:
            metrics["auc"] = 0.0
    else:
        metrics["auc"] = 0.0
    
    return metrics


def calculate_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[int, Dict[str, float]]:
    """
    计算每个类别的详细指标
    
    Returns:
        per_class_metrics: {class_idx: {metric: value}}
    """
    cm = confusion_matrix(y_true, y_pred)
    num_classes = len(cm)
    per_class_metrics = {}
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        per_class_metrics[i] = {
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
        }
    
    return per_class_metrics


def evaluate_model(model, dataloader, device, num_classes: int,
                  use_amp: bool = False) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    评估模型，返回指标、预测结果和概率
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        num_classes: 类别数
        use_amp: 是否使用混合精度
    Returns:
        metrics: 指标字典
        y_true: 真实标签
        y_pred: 预测标签
        y_proba: 预测概率（可选）
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    output = model(images)
            else:
                output = model(images)
            
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_proba = np.concatenate(all_probs)
    
    metrics = calculate_metrics(y_true, y_pred, y_proba)
    
    return metrics, y_true, y_pred, y_proba


