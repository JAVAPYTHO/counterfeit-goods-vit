"""
更新和优化 ablation_results.json
去除不必要的字段，添加必要的指标
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime


def calculate_metrics_from_history(history: List[Dict]) -> Dict:
    """从训练历史计算所有关键指标"""
    if not history:
        return {}
    
    epochs = [h['epoch'] for h in history]
    val_accs = [h['val_acc'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    train_accs = [h['train_acc'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    
    # 基础指标
    best_val_acc = max(val_accs)
    best_epoch = epochs[val_accs.index(best_val_acc)]
    final_val_acc = val_accs[-1]
    best_val_loss = min(val_losses)
    final_val_loss = val_losses[-1]
    best_train_acc = max(train_accs)
    final_train_acc = train_accs[-1]
    
    # 稳定期指标（最后20%的epoch）
    tail_start = int(len(val_accs) * 0.8)
    tail_vals = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs[-1:]
    tail_losses = val_losses[tail_start:] if tail_start < len(val_losses) else val_losses[-1:]
    tail_train_accs = train_accs[tail_start:] if tail_start < len(train_accs) else train_accs[-1:]
    
    stable_val_acc = float(np.mean(tail_vals)) if tail_vals else best_val_acc
    stable_std = float(np.std(tail_vals)) if tail_vals else 0.0
    stable_val_loss = float(np.mean(tail_losses)) if tail_losses else final_val_loss
    stable_train_acc = float(np.mean(tail_train_accs)) if tail_train_accs else best_train_acc
    loss_stable_std = float(np.std(tail_losses)) if tail_losses else 0.0
    
    # 过拟合程度
    overfitting_degree = stable_train_acc - stable_val_acc
    overfitting_final = final_train_acc - final_val_acc
    
    # 收敛速度（达到90%最佳准确率所需的epoch）
    convergence_epoch = None
    if best_val_acc > 0:
        target_acc = best_val_acc * 0.9
        for i, acc in enumerate(val_accs):
            if acc >= target_acc:
                convergence_epoch = epochs[i]
                break
    
    return {
        # 准确率指标
        'stable_val_acc': stable_val_acc,  # 主要指标
        'best_val_acc': best_val_acc,
        'final_val_acc': final_val_acc,
        'stable_train_acc': stable_train_acc,
        'best_train_acc': best_train_acc,
        'final_train_acc': final_train_acc,
        # 损失指标
        'stable_val_loss': stable_val_loss,
        'best_val_loss': best_val_loss,
        'final_val_loss': final_val_loss,
        # 稳定性指标
        'stable_std': stable_std,
        'loss_stable_std': loss_stable_std,
        # 收敛性指标
        'best_epoch': best_epoch,
        'convergence_epoch': convergence_epoch,
        'total_epochs': len(epochs),
        # 过拟合指标
        'overfitting_degree': overfitting_degree,
        'overfitting_final': overfitting_final,
    }


def load_experiment_result(exp_dir: Path, exp_name: str) -> Optional[Dict]:
    """加载单个实验的结果"""
    history_files = list(exp_dir.glob("*_history.json"))
    metrics_files = list(exp_dir.glob("*_metrics.json"))
    
    if not history_files:
        return None
    
    try:
        # 加载训练历史
        with open(history_files[0], 'r', encoding='utf-8') as f:
            history = json.load(f)
        
        # 加载评估指标
        metrics = {}
        if metrics_files:
            with open(metrics_files[0], 'r', encoding='utf-8') as f:
                metrics = json.load(f)
        
        # 计算所有指标
        calculated_metrics = calculate_metrics_from_history(history)
        
        # 合并结果
        result = {
            'name': exp_name,
            'success': True,
            **calculated_metrics,
            'f1_score': metrics.get('f1_score', 0.0),
            'auc': metrics.get('auc', 0.0),
        }
        
        return result
        
    except Exception as e:
        print(f"[!] 加载 {exp_name} 失败: {e}")
        return {
            'name': exp_name,
            'success': False,
            'error': str(e)
        }


def get_simplified_base_config() -> Dict:
    """获取简化的基础配置（只保留关键信息）"""
    return {
        'experiment': 'D',
        'model': {
            'keep_ratio': 0.25,
            'local_blocks': 2,
            'encoder_layers': 12,
            'patch_size': 16,
        },
        'training': {
            'lr': 0.0003,
            'weight_decay': 0.0001,
            'epochs': 150,
            'warmup_epochs': 8,
            'lr_scheduler': 'cosine',
        },
        'augmentation': {
            'strong_aug': True,
            'mixup': True,
            'cutmix': True,
        },
        'loss': {
            'use_contrastive': True,
            'contrastive_weight': 0.1,
            'label_smoothing': 0.1,
        },
    }


def update_ablation_results(ablation_dir: str):
    """更新 ablation_results.json"""
    ablation_path = Path(ablation_dir)
    
    # 预期的实验列表
    expected_experiments = [
        "baseline_full",
        "no_mixup",
        "no_cutmix",
        "no_mixup_cutmix",
        "no_contrastive",
        "keep_ratio_0.1",
        "keep_ratio_0.5",
        "local_blocks_1",
        "local_blocks_3",
        "no_strong_aug",
        "lr_1e-4",
        "lr_1e-3",
    ]
    
    results = []
    for exp_name in expected_experiments:
        exp_dir = ablation_path / exp_name
        if exp_dir.exists():
            result = load_experiment_result(exp_dir, exp_name)
            if result:
                results.append(result)
        else:
            # 实验目录不存在，标记为未运行
            results.append({
                'name': exp_name,
                'success': False,
                'error': 'Experiment directory not found'
            })
    
    # 构建优化的结果文件
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'base_config': get_simplified_base_config(),
        'results': results,
        'summary': {
            'total_experiments': len(expected_experiments),
            'successful': sum(1 for r in results if r.get('success', False)),
            'failed': sum(1 for r in results if not r.get('success', False)),
        }
    }
    
    # 如果有成功的实验，添加排名信息
    successful_results = [r for r in results if r.get('success', False) and 'stable_val_acc' in r]
    if successful_results:
        sorted_results = sorted(successful_results, key=lambda x: x['stable_val_acc'], reverse=True)
        output_data['summary']['best_experiment'] = sorted_results[0]['name']
        output_data['summary']['best_stable_val_acc'] = sorted_results[0]['stable_val_acc']
    
    # 保存结果
    output_path = ablation_path / "ablation_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"[*] 已更新: {output_path}")
    print(f"[*] 成功: {output_data['summary']['successful']}, 失败: {output_data['summary']['failed']}")
    if 'best_experiment' in output_data['summary']:
        print(f"[*] 最佳实验: {output_data['summary']['best_experiment']} "
              f"(稳定准确率: {output_data['summary']['best_stable_val_acc']:.4f})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="更新消融实验结果JSON文件")
    parser.add_argument("--ablation-dir", type=str, 
                       default="../checkpoints/improved/ablation",
                       help="消融实验目录")
    args = parser.parse_args()
    
    update_ablation_results(args.ablation_dir)
