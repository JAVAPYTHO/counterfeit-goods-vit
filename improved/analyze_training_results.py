"""
分析训练结果，对比实验A/B/C/D
"""
import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def load_history(filepath):
    """加载训练历史"""
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def load_metrics(filepath):
    """加载评估指标"""
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def analyze_experiment(exp_name, history_file, metrics_file):
    """分析单个实验"""
    history = load_history(history_file)
    metrics = load_metrics(metrics_file)
    
    if history is None:
        return None
    
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train_loss'] for h in history]
    train_acc = [h['train_acc'] for h in history]
    val_loss = [h['val_loss'] for h in history]
    val_acc = [h['val_acc'] for h in history]
    
    best_val_acc = max(val_acc)
    best_idx = val_acc.index(best_val_acc)
    best_epoch = epochs[best_idx]

    # 计算更稳定的指标
    # 1) 以最佳epoch为中心的窗口平均（平滑掉单点抖动）
    window_k = 2  # 窗口半径，总共最多 2*2+1=5 个点
    start_idx = max(0, best_idx - window_k)
    end_idx = min(len(val_acc), best_idx + window_k + 1)
    best_window_vals = val_acc[start_idx:end_idx]
    best_window_mean = float(np.mean(best_window_vals)) if best_window_vals else best_val_acc

    # 2) 训练后期（最后20% epoch）的平均和标准差，反映收敛期稳定性
    tail_start = int(len(val_acc) * 0.8)
    tail_vals = val_acc[tail_start:] if tail_start < len(val_acc) else val_acc[-1:]
    stable_mean = float(np.mean(tail_vals)) if tail_vals else best_val_acc
    stable_std = float(np.std(tail_vals)) if tail_vals else 0.0
    
    result = {
        'name': exp_name,
        'epochs': len(epochs),
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'final_val_acc': val_acc[-1],
        'final_train_acc': train_acc[-1],
        'final_val_loss': val_loss[-1],
        'final_train_loss': train_loss[-1],
        # 新增更稳定的指标
        'best_window_mean': best_window_mean,   # 最佳点附近窗口平均
        'stable_mean_last_20': stable_mean,     # 最后20% epoch 平均
        'stable_std_last_20': stable_std,       # 最后20% epoch 标准差
        'metrics': metrics,
        'history': {
            'epochs': epochs,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
        }
    }
    
    return result

def plot_comparison(results, save_path):
    """绘制对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 验证准确率对比
    ax1 = axes[0, 0]
    for result in results:
        if result:
            ax1.plot(result['history']['epochs'], result['history']['val_acc'], 
                    label=f"{result['name']} (最佳: {result['best_val_acc']:.2%} @ epoch {result['best_epoch']})",
                    marker='o', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Accuracy')
    ax1.set_title('验证准确率对比')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 训练准确率对比
    ax2 = axes[0, 1]
    for result in results:
        if result:
            ax2.plot(result['history']['epochs'], result['history']['train_acc'], 
                    label=f"{result['name']}",
                    marker='o', markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Training Accuracy')
    ax2.set_title('训练准确率对比')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 验证损失对比
    ax3 = axes[1, 0]
    for result in results:
        if result:
            ax3.plot(result['history']['epochs'], result['history']['val_loss'], 
                    label=f"{result['name']}",
                    marker='o', markersize=3)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Validation Loss')
    ax3.set_title('验证损失对比')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 训练损失对比
    ax4 = axes[1, 1]
    for result in results:
        if result:
            ax4.plot(result['history']['epochs'], result['history']['train_loss'], 
                    label=f"{result['name']}",
                    marker='o', markersize=3)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Training Loss')
    ax4.set_title('训练损失对比')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[*] 对比图已保存: {save_path}")

def main():
    base_dir = Path("../checkpoints/improved")
    
    # 实验A
    exp_a = analyze_experiment(
        "实验A (原生ViT)",
        base_dir / "local_global_vit_expA_history.json",
        base_dir / "vit_b16_expA_metrics.json"
    )
    
    # 实验C
    exp_c = analyze_experiment(
        "实验C (LocalGlobalViT)",
        base_dir / "local_global_vit_expC_history.json",
        base_dir / "local_global_vit_expC_metrics.json"
    )
    
    results = [exp_a, exp_c]
    
    print("=" * 80)
    print("训练结果分析")
    print("=" * 80)
    
    for result in results:
        if result:
            print(f"\n{result['name']}:")
            print(f"  - 训练轮数: {result['epochs']} epochs")
            print(f"  - 最佳验证准确率: {result['best_val_acc']:.4f} ({result['best_val_acc']:.2%}) @ epoch {result['best_epoch']}")
            # 更稳定的评价指标
            print(f"  - 最佳邻域平均准确率(±2 epoch): {result['best_window_mean']:.4f} ({result['best_window_mean']:.2%})")
            print(f"  - 收敛期(最后20%)平均验证准确率: {result['stable_mean_last_20']:.4f} ({result['stable_mean_last_20']:.2%})")
            print(f"  - 收敛期(最后20%)验证准确率标准差: {result['stable_std_last_20']:.4f}")
            print(f"  - 最终验证准确率: {result['final_val_acc']:.4f} ({result['final_val_acc']:.2%})")
            print(f"  - 最终训练准确率: {result['final_train_acc']:.4f} ({result['final_train_acc']:.2%})")
            print(f"  - 最终验证损失: {result['final_val_loss']:.4f}")
            print(f"  - 最终训练损失: {result['final_train_loss']:.4f}")
            if result['metrics']:
                print(f"  - F1分数: {result['metrics'].get('f1_score', 'N/A'):.4f}")
    
    # 对比分析
    if exp_a and exp_c:
        print("\n" + "=" * 80)
        print("对比分析")
        print("=" * 80)
        print(f"实验A最佳准确率: {exp_a['best_val_acc']:.2%} @ epoch {exp_a['best_epoch']}")
        print(f"实验C最佳准确率: {exp_c['best_val_acc']:.2%} @ epoch {exp_c['best_epoch']}")
        print(f"准确率差异: {(exp_a['best_val_acc'] - exp_c['best_val_acc']):.2%}")
        
        print(f"\n实验A训练轮数: {exp_a['epochs']} epochs")
        print(f"实验C训练轮数: {exp_c['epochs']} epochs")
        
        if exp_c['epochs'] < 20:
            print("\n⚠️  实验C训练轮数不足，可能未完全收敛！")
            print("   建议：增加训练轮数，降低学习率，增加早停patience")
        
        if exp_c['best_epoch'] < 5:
            print("\n⚠️  实验C最佳性能出现在早期epoch，可能存在过拟合或不稳定！")
            print("   建议：降低学习率，增加正则化")
    
    # 绘制对比图
    plot_comparison(results, base_dir / "experiments_comparison.png")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()





