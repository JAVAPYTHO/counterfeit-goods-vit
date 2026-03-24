"""
从消融实验的 history.json 生成训练曲线图
"""
import json
import os
import argparse
from typing import Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def calculate_stable_metrics(val_accs: list, train_accs: list, epochs: list, 
                             stable_ratio: float = 0.3) -> Tuple[float, float, float, float, int]:
    """
    计算稳定准确率等指标
    返回: (稳定验证准确率, 稳定验证准确率标准差, 稳定训练准确率, 稳定训练准确率标准差, 稳定起始epoch)
    """
    # 计算稳定阶段：取最后 stable_ratio 比例的epoch
    stable_start_idx = max(int(len(val_accs) * (1 - stable_ratio)), len(val_accs) // 2)
    stable_val_accs = val_accs[stable_start_idx:]
    stable_train_accs = train_accs[stable_start_idx:]
    
    stable_val_acc_mean = float(np.mean(stable_val_accs))
    stable_val_acc_std = float(np.std(stable_val_accs))
    stable_train_acc_mean = float(np.mean(stable_train_accs))
    stable_train_acc_std = float(np.std(stable_train_accs))
    stable_start_epoch = epochs[stable_start_idx]
    
    return stable_val_acc_mean, stable_val_acc_std, stable_train_acc_mean, stable_train_acc_std, stable_start_epoch


def calculate_convergence_epoch(val_accs: list, epochs: list, threshold_ratio: float = 0.95) -> int:
    """
    计算收敛epoch：达到最佳准确率的threshold_ratio比例的epoch
    """
    best_val_acc = max(val_accs)
    threshold = best_val_acc * threshold_ratio
    
    for i, acc in enumerate(val_accs):
        if acc >= threshold:
            return epochs[i]
    return epochs[0]


def plot_history(history_path: str, output_dir: Optional[str] = None):
    """从 history.json 生成训练曲线图"""
    # 读取历史数据
    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    if not history:
        print(f"[!] {history_path} 为空，跳过")
        return
    
    # 提取数据
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    train_accs = [h['train_acc'] for h in history]
    val_accs = [h['val_acc'] for h in history]
    
    # 确定输出目录
    if output_dir is None:
        output_dir = os.path.dirname(history_path) or '.'
    
    # 获取实验名称
    exp_name = os.path.basename(os.path.dirname(history_path))
    model_name = os.path.basename(history_path).replace('_history.json', '')
    
    # 绘制 Loss 曲线
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 计算关键指标
    best_val_acc = max(val_accs)
    best_epoch = epochs[val_accs.index(best_val_acc)]
    final_val_acc = val_accs[-1]
    final_train_acc = train_accs[-1]
    
    # 计算稳定准确率指标（最后30%的epoch）
    stable_val_acc, stable_val_acc_std, stable_train_acc, stable_train_acc_std, stable_start_epoch = \
        calculate_stable_metrics(val_accs, train_accs, epochs, stable_ratio=0.3)
    
    # 计算收敛epoch（达到最佳准确率95%的epoch）
    convergence_epoch = calculate_convergence_epoch(val_accs, epochs, threshold_ratio=0.95)
    
    # 计算过拟合程度（训练准确率与验证准确率的差距，如果使用Mixup/CutMix则忽略）
    overfit_gap = final_train_acc - final_val_acc if final_train_acc > final_val_acc else 0
    
    # 绘制 Loss 曲线
    axes[0].plot(epochs, train_losses, label='Train Loss', linewidth=2, color='#3498db', alpha=0.8)
    axes[0].plot(epochs, val_losses, label='Val Loss', linewidth=2, color='#e74c3c', alpha=0.8)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'Loss Curve - {exp_name}', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10, loc='best')
    axes[0].grid(True, alpha=0.3, linestyle='--')
    
    # 标记最佳点
    best_loss_idx = val_losses.index(min(val_losses))
    axes[0].scatter([epochs[best_loss_idx]], [min(val_losses)], 
                   color='#e74c3c', s=100, zorder=5, marker='*', label='Best Val Loss')
    
    # 绘制 Accuracy 曲线
    # 使用更粗的线条和更鲜明的颜色，让训练准确率曲线更明显
    axes[1].plot(epochs, train_accs, label='Train Acc', linewidth=2.5, color='#2ecc71', alpha=0.9, linestyle='-', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    axes[1].plot(epochs, val_accs, label='Val Acc', linewidth=2.5, color='#e74c3c', alpha=0.9, linestyle='-', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title(f'Accuracy Curve - {exp_name}', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10, loc='best', framealpha=0.9)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].set_ylim([0, 1.0])
    
    # 标记最佳点
    axes[1].scatter([best_epoch], [best_val_acc], 
                   color='#e74c3c', s=150, zorder=5, marker='*', label='Best Val Acc')
    axes[1].annotate(f'Best: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)\nEpoch: {best_epoch}', 
                    xy=(best_epoch, best_val_acc),
                    xytext=(10, 10), textcoords='offset points', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 添加统计信息文本框 - 放在右下角，使用稳定准确率等有说服力的指标
    stats_text = f'Total Epochs: {len(history)}\n'
    stats_text += f'Best Val Acc: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)\n'
    stats_text += f'Stable Val Acc: {stable_val_acc:.4f} ± {stable_val_acc_std:.4f}\n'
    stats_text += f'Stable Train Acc: {stable_train_acc:.4f} ± {stable_train_acc_std:.4f}\n'
    stats_text += f'Best Epoch: {best_epoch}\n'
    stats_text += f'Convergence: Epoch {convergence_epoch}\n'
    stats_text += f'Stable from: Epoch {stable_start_epoch}'
    
    # 放在右下角，避免遮挡曲线
    axes[1].text(0.98, 0.02, stats_text, transform=axes[1].transAxes, fontsize=8,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='gray', pad=0.5))
    
    plt.tight_layout()
    loss_path = os.path.join(output_dir, f"{model_name}_loss.png")
    plt.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] Loss 曲线已保存: {loss_path}")
    
    # 单独绘制 Accuracy 曲线（增强版）
    plt.figure(figsize=(12, 7))
    # 使用更粗的线条、更鲜明的颜色和标记点，让训练准确率曲线更清晰
    plt.plot(epochs, train_accs, label='Train Acc', linewidth=3, color='#2ecc71', alpha=0.9, linestyle='-', marker='o', markersize=4, markevery=max(1, len(epochs)//25))
    plt.plot(epochs, val_accs, label='Val Acc', linewidth=3, color='#e74c3c', alpha=0.9, linestyle='-', marker='s', markersize=4, markevery=max(1, len(epochs)//25))
    
    # 标记最佳点
    plt.scatter([best_epoch], [best_val_acc], 
               color='#e74c3c', s=200, zorder=5, marker='*', 
               label=f'Best: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)')
    
    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=13, fontweight='bold')
    plt.title(f'Accuracy Curve - {exp_name}', fontsize=15, fontweight='bold', pad=20)
    plt.legend(fontsize=12, loc='best', framealpha=0.95, shadow=True, fancybox=True)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    plt.ylim([0, 1.0])
    
    # 添加说明：如果训练准确率明显低于验证准确率，说明使用了Mixup/CutMix
    if final_train_acc < final_val_acc - 0.2:
        note_text = 'Note: Train Acc < Val Acc due to Mixup/CutMix augmentation'
        plt.text(0.5, 0.02, note_text, transform=plt.gca().transAxes, fontsize=9,
                horizontalalignment='center', style='italic', 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 添加统计信息 - 放在右下角，使用稳定准确率等有说服力的指标
    stats_text = f'Total Epochs: {len(history)}\n'
    stats_text += f'Best Val Acc: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)\n'
    stats_text += f'Stable Val Acc: {stable_val_acc:.4f} ± {stable_val_acc_std:.4f}\n'
    stats_text += f'Stable Train Acc: {stable_train_acc:.4f} ± {stable_train_acc_std:.4f}\n'
    stats_text += f'Best Epoch: {best_epoch}\n'
    stats_text += f'Convergence: Epoch {convergence_epoch}\n'
    stats_text += f'Stable from: Epoch {stable_start_epoch}'
    
    # 放在右下角，避免遮挡曲线
    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes, fontsize=9,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='gray', pad=0.5))
    acc_path = os.path.join(output_dir, f"{model_name}_acc.png")
    plt.savefig(acc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] Accuracy 曲线已保存: {acc_path}")


def plot_all_ablation_results(ablation_dir: str):
    """为所有消融实验生成图片"""
    ablation_path = Path(ablation_dir)
    
    if not ablation_path.exists():
        print(f"[!] 目录不存在: {ablation_dir}")
        return
    
    # 查找所有 history.json 文件
    history_files = list(ablation_path.rglob("*_history.json"))
    
    if not history_files:
        print(f"[!] 未找到 history.json 文件")
        return
    
    print(f"[*] 找到 {len(history_files)} 个历史文件")
    
    for history_file in history_files:
        print(f"\n[*] 处理: {history_file}")
        try:
            plot_history(str(history_file))
        except Exception as e:
            print(f"[!] 处理失败: {e}")


def main():
    parser = argparse.ArgumentParser(description="从消融实验 history.json 生成训练曲线图")
    parser.add_argument("--history", type=str, help="单个 history.json 文件路径")
    parser.add_argument("--ablation-dir", type=str, default="../checkpoints/improved/ablation", 
                       help="消融实验目录（会为所有子目录生成图片）")
    args = parser.parse_args()
    
    if args.history:
        # 处理单个文件
        plot_history(args.history)
    else:
        # 处理整个消融目录
        plot_all_ablation_results(args.ablation_dir)


if __name__ == "__main__":
    main()



