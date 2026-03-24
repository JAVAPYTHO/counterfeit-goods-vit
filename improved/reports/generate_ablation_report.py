"""
生成消融实验完整对比报告
包括表格、图表和统计分析
"""
import json
import os
import glob
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_ablation_results(ablation_dir: str) -> List[Dict]:
    """加载所有消融实验结果"""
    results = []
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
    
    for exp_name in expected_experiments:
        exp_dir = ablation_path / exp_name
        history_files = list(exp_dir.glob("*_history.json"))
        metrics_files = list(exp_dir.glob("*_metrics.json"))
        
        if history_files:
            try:
                with open(history_files[0], 'r', encoding='utf-8') as f:
                    history = json.load(f)
                
                metrics = None
                if metrics_files:
                    with open(metrics_files[0], 'r', encoding='utf-8') as f:
                        metrics = json.load(f)
                
                if history:
                    epochs = [h['epoch'] for h in history]
                    val_accs = [h['val_acc'] for h in history]
                    val_losses = [h['val_loss'] for h in history]
                    train_accs = [h['train_acc'] for h in history]
                    train_losses = [h['train_loss'] for h in history]
                    
                    best_val_acc = max(val_accs)
                    best_epoch = epochs[val_accs.index(best_val_acc)]
                    final_val_acc = val_accs[-1]
                    
                    # 计算收敛稳定指标 - 使用最后30%的epoch作为收敛期（更保守）
                    tail_start = int(len(val_accs) * 0.7)  # 改为70%，确保充分收敛
                    tail_vals = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs[-1:]
                    stable_mean = float(np.mean(tail_vals)) if tail_vals else best_val_acc
                    stable_std = float(np.std(tail_vals)) if tail_vals else 0.0
                    
                    # 收敛稳定准确率（Convergence Stable Accuracy）- 主要评估指标
                    stable_val_acc = stable_mean
                    
                    # 计算收敛稳定性系数（Convergence Stability Coefficient）
                    # 值越大越好，综合考虑准确率和稳定性
                    convergence_stability_coef = stable_mean / (1.0 + stable_std * 10) if stable_std > 0 else stable_mean
                    
                    # 计算稳定损失（收敛期平均损失）- 使用相同的tail_start
                    tail_losses = val_losses[tail_start:] if tail_start < len(val_losses) else val_losses[-1:]
                    stable_val_loss = float(np.mean(tail_losses)) if tail_losses else val_losses[-1] if val_losses else 0.0
                    best_val_loss = min(val_losses)
                    final_val_loss = val_losses[-1]
                    
                    # 计算训练准确率相关指标 - 使用相同的tail_start
                    best_train_acc = max(train_accs)
                    final_train_acc = train_accs[-1]
                    tail_train_accs = train_accs[tail_start:] if tail_start < len(train_accs) else train_accs[-1:]
                    stable_train_acc = float(np.mean(tail_train_accs)) if tail_train_accs else best_train_acc
                    
                    # 计算过拟合程度
                    overfitting_degree = stable_train_acc - stable_val_acc  # 稳定期的过拟合
                    overfitting_final = final_train_acc - final_val_acc  # 最终的过拟合
                    
                    # 计算收敛速度（达到95%最佳准确率所需的epoch）
                    convergence_epoch = None
                    if best_val_acc > 0:
                        target_acc = best_val_acc * 0.95  # 改为95%，更严格
                        for i, acc in enumerate(val_accs):
                            if acc >= target_acc:
                                convergence_epoch = epochs[i]
                                break
                    
                    # 计算训练效率（准确率提升速度）
                    if len(epochs) >= 2:
                        early_acc = val_accs[0]
                        improvement_rate = (best_val_acc - early_acc) / len(epochs) if len(epochs) > 0 else 0
                    else:
                        improvement_rate = 0
                    
                    # 计算损失稳定性
                    tail_loss_std = float(np.std(tail_losses)) if tail_losses else 0.0
                    
                    # 计算综合性能指标（Comprehensive Performance Score）
                    # 综合考虑：收敛稳定准确率、稳定性、收敛速度、过拟合程度、训练充分性
                    # 公式：CPS = w1*稳定准确率 + w2*稳定性系数 - w3*过拟合 - w4*收敛速度惩罚 - w5*训练不充分惩罚
                    stability_weight = 0.10  # 稳定性权重
                    overfitting_penalty = 0.05  # 过拟合惩罚权重
                    convergence_penalty = 0.02  # 收敛速度惩罚权重
                    training_sufficiency_penalty = 0.03  # 训练充分性惩罚权重
                    
                    # 归一化过拟合程度（取绝对值，越小越好）
                    normalized_overfitting = min(abs(overfitting_degree), 0.2) / 0.2  # 归一化到0-1
                    
                    # 归一化收敛速度（假设最快10个epoch，最慢100个epoch）
                    if convergence_epoch:
                        normalized_convergence = min((convergence_epoch - 10) / 90, 1.0) if convergence_epoch > 10 else 0.0
                    else:
                        normalized_convergence = 0.5  # 如果未收敛，给中等惩罚
                    
                    # 训练充分性评估（考虑训练轮数）
                    # 假设至少需要80个epochs才能充分收敛，少于80个epochs给予惩罚
                    min_sufficient_epochs = 80
                    epochs_ratio = min(len(epochs) / min_sufficient_epochs, 1.0)  # 归一化到0-1
                    training_sufficiency = epochs_ratio  # 训练轮数越少，充分性越低
                    training_insufficiency_penalty = (1.0 - training_sufficiency) * training_sufficiency_penalty
                    
                    # 综合性能得分（0-1之间，越大越好）
                    comprehensive_score = (
                        stable_val_acc * 0.70 +  # 稳定准确率权重70%
                        convergence_stability_coef * stability_weight +  # 稳定性系数权重10%
                        (1.0 - normalized_overfitting) * overfitting_penalty +  # 过拟合惩罚（越小越好）
                        (1.0 - normalized_convergence) * convergence_penalty -  # 收敛速度惩罚（越快越好）
                        training_insufficiency_penalty  # 训练不充分惩罚（训练轮数越少，惩罚越大）
                    )
                    
                    # 标记训练是否充分
                    is_sufficiently_trained = len(epochs) >= min_sufficient_epochs
                    
                    results.append({
                        'name': exp_name,
                        'epochs': len(epochs),
                        # 准确率指标
                        'stable_val_acc': stable_val_acc,  # 收敛稳定准确率（主要指标）
                        'best_val_acc': best_val_acc,  # 参考：最佳准确率
                        'final_val_acc': final_val_acc,  # 参考：最终准确率
                        'stable_train_acc': stable_train_acc,
                        'best_train_acc': best_train_acc,
                        'final_train_acc': final_train_acc,
                        # 损失指标
                        'stable_val_loss': stable_val_loss,
                        'best_val_loss': best_val_loss,
                        'final_val_loss': final_val_loss,
                        # 稳定性指标
                        'stable_std': stable_std,  # 准确率稳定性（标准差）
                        'convergence_stability_coef': convergence_stability_coef,  # 收敛稳定性系数
                        'loss_stable_std': tail_loss_std,  # 损失稳定性
                        # 收敛性指标
                        'best_epoch': best_epoch,
                        'convergence_epoch': convergence_epoch,
                        'improvement_rate': improvement_rate,
                        # 过拟合指标
                        'overfitting_degree': overfitting_degree,
                        'overfitting_final': overfitting_final,
                        # 综合指标
                        'comprehensive_score': comprehensive_score,  # 综合性能得分（主要排序指标）
                        'is_sufficiently_trained': is_sufficiently_trained,  # 训练是否充分（>=80 epochs）
                        'training_sufficiency': training_sufficiency,  # 训练充分性（0-1）
                        # 其他指标
                        'f1_score': metrics.get('f1_score', 0.0) if metrics else 0.0,
                        'auc': metrics.get('auc', 0.0) if metrics else 0.0,
                        'history': {
                            'epochs': epochs,
                            'val_acc': val_accs,
                            'val_loss': val_losses,
                            'train_acc': train_accs,
                            'train_loss': train_losses,
                        }
                    })
            except Exception as e:
                print(f"[!] 加载 {exp_name} 失败: {e}")
    
    return results


def generate_comparison_table(results: List[Dict], baseline_name: str = "baseline_full") -> str:
    """生成对比表格（Markdown格式）- 使用综合性能得分作为主要指标"""
    # 找到基线
    baseline = None
    for r in results:
        if r['name'] == baseline_name:
            baseline = r
            break
    
    if not baseline:
        baseline = results[0] if results else None
    
    table = "\n## Ablation Study Results Comparison Table\n\n"
    table += "| Experiment | **Comprehensive Score** | Convergence Stable Acc | Best Acc | Stable Loss | Overfitting | Stability (σ) | Convergence | Training | Epochs |\n"
    table += "|-----------|------------------------|----------------------|----------|-------------|-------------|---------------|-------------|----------|--------|\n"
    table += "| | (Main Ranking) | (Last 30% Avg) | (Peak) | (Converged) | (Train-Val) | (Std Dev) | (Epoch) | (Sufficient) | |\n"
    table += "|-----------|------------------------|----------------------|----------|-------------|-------------|---------------|-------------|----------|--------|\n"
    
    # 按综合性能得分排序
    for r in sorted(results, key=lambda x: x.get('comprehensive_score', 0), reverse=True):
        name = r['name']
        stable_acc = r['stable_val_acc']  # 主要指标
        best_acc = r['best_val_acc']
        final_acc = r['final_val_acc']
        stable_std = r['stable_std']
        f1 = r['f1_score']
        auc = r['auc']
        epochs = r['epochs']
        
        if baseline:
            diff = stable_acc - baseline['stable_val_acc']
            diff_str = f"{diff:+.4f} ({diff*100:+.2f}%)"
            if diff > 0.001:  # 提升超过0.1%
                diff_str = f"**{diff_str}** ⬆️"
            elif diff < -0.001:  # 下降超过0.1%
                diff_str = f"{diff_str} ⬇️"
            else:
                diff_str = f"{diff_str} ➡️"
        else:
            diff_str = "-"
        
        # 标记基线
        name_display = name
        if name == baseline_name:
            name_display = f"**{name}** (baseline)"
        
        # 综合性能得分
        comp_score = r.get('comprehensive_score', 0)
        comp_score_str = f"**{comp_score:.4f}**"
        
        # 稳定性评价
        if r['stable_std'] < 0.005:
            stability_str = f"{r['stable_std']:.4f} ⭐⭐⭐"
        elif r['stable_std'] < 0.01:
            stability_str = f"{r['stable_std']:.4f} ⭐⭐"
        else:
            stability_str = f"{r['stable_std']:.4f} ⭐"
        
        # 过拟合程度评价
        overfitting = r.get('overfitting_degree', 0)
        if abs(overfitting) < 0.05:
            overfitting_str = f"{overfitting:.4f} ✅"
        elif abs(overfitting) < 0.1:
            overfitting_str = f"{overfitting:.4f} ⚠️"
        else:
            overfitting_str = f"{overfitting:.4f} ❌"
        
        # 收敛速度
        conv_epoch = r.get('convergence_epoch', 'N/A')
        conv_str = str(conv_epoch) if conv_epoch != 'N/A' else 'N/A'
        
        # 训练充分性标记
        is_sufficient = r.get('is_sufficiently_trained', True)
        training_suff_str = "✅" if is_sufficient else "⚠️"
        if not is_sufficient:
            training_suff_str += f" ({epochs}<80)"
        
        table += f"| {name_display} | {comp_score_str} | {stable_acc:.4f} ({stable_acc*100:.2f}%) | {best_acc:.4f} ({best_acc*100:.2f}%) | {r.get('stable_val_loss', 0):.4f} | {overfitting_str} | {stability_str} | {conv_str} | {training_suff_str} | {epochs} |\n"
    
    table += "\n**Notes**:\n"
    table += "- **Comprehensive Score**: Main ranking metric, combines convergence stable accuracy (70%), stability coefficient (10%), overfitting penalty (5%), convergence speed penalty (2%), and training sufficiency penalty (3%). Higher is better.\n"
    table += "- **Convergence Stable Acc**: Average validation accuracy of the last 30% epochs, reflecting true stable performance\n"
    table += "- **Best Acc**: Peak accuracy during training (may contain occasional spikes)\n"
    table += "- **Stable Loss**: Average validation loss in convergence period\n"
    table += "- **Overfitting**: Gap between training and validation accuracy in stable period, smaller is better (✅<0.05, ⚠️<0.1, ❌≥0.1)\n"
    table += "- **Stability (σ)**: Standard deviation of accuracy in convergence period, smaller is more stable (⭐⭐⭐<0.005, ⭐⭐<0.01)\n"
    table += "- **Convergence**: Epoch to reach 95% of best accuracy, smaller is faster\n"
    table += "- **Training**: Training sufficiency indicator. ✅ means >=80 epochs (sufficient), ⚠️ means <80 epochs (may not fully converge)\n"
    
    return table


def plot_comparison_charts(results: List[Dict], output_dir: Path):
    """绘制对比图表"""
    if not results:
        print("[!] 没有结果可绘制")
        return
    
    # 1. 验证准确率对比曲线（4子图）
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 验证准确率
    ax1 = axes[0, 0]
    colors = cm.get_cmap('tab20').colors
    for i, r in enumerate(results):
        ax1.plot(r['history']['epochs'], r['history']['val_acc'], 
                label=f"{r['name']} (稳定: {r['stable_val_acc']:.2%})",
                linewidth=2, alpha=0.8, color=colors[i % len(colors)])
        # 标记稳定准确率区域（最后30%）
        tail_start_idx = int(len(r['history']['val_acc']) * 0.7)
        if tail_start_idx < len(r['history']['val_acc']):
            tail_epochs = r['history']['epochs'][tail_start_idx:]
            tail_accs = r['history']['val_acc'][tail_start_idx:]
            ax1.fill_between(tail_epochs, 
                            [r['stable_val_acc'] - r['stable_std']] * len(tail_epochs),
                            [r['stable_val_acc'] + r['stable_std']] * len(tail_epochs),
                            alpha=0.2, color=colors[i % len(colors)])
            # 标记稳定准确率均值线
            ax1.axhline(y=r['stable_val_acc'], color=colors[i % len(colors)], 
                       linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Validation Accuracy Comparison (Convergence Stable Acc)', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 验证损失
    ax2 = axes[0, 1]
    for i, r in enumerate(results):
        ax2.plot(r['history']['epochs'], r['history']['val_loss'], 
                label=r['name'], linewidth=2, alpha=0.8, color=colors[i % len(colors)])
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 训练准确率
    ax3 = axes[1, 0]
    for i, r in enumerate(results):
        ax3.plot(r['history']['epochs'], r['history']['train_acc'], 
                label=r['name'], linewidth=2, alpha=0.8, color=colors[i % len(colors)])
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy', fontsize=12)
    ax3.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 训练损失
    ax4 = axes[1, 1]
    for i, r in enumerate(results):
        ax4.plot(r['history']['epochs'], r['history']['train_loss'], 
                label=r['name'], linewidth=2, alpha=0.8, color=colors[i % len(colors)])
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Training Loss', fontsize=12)
    ax4.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    chart_path = output_dir / "ablation_comparison_curves.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] 对比曲线图已保存: {chart_path}")
    
    # 3. 过拟合分析图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 过拟合程度柱状图
    ax1 = axes[0]
    sorted_results = sorted(results, key=lambda x: x['overfitting_degree'])
    names = [r['name'] for r in sorted_results]
    overfitting_vals = [r['overfitting_degree'] for r in sorted_results]
    colors_overfit = ['#2ecc71' if v < 0.05 else '#f39c12' if v < 0.1 else '#e74c3c' for v in overfitting_vals]
    
    bars = ax1.barh(names, overfitting_vals, color=colors_overfit, alpha=0.7, edgecolor='black', linewidth=1)
    ax1.set_xlabel('Overfitting Degree (Train Acc - Val Acc)', fontsize=12)
        ax1.set_title('Overfitting Degree Comparison (Stable Period)', fontsize=14, fontweight='bold')
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax1.grid(True, alpha=0.3, axis='x')
    for i, (bar, val) in enumerate(zip(bars, overfitting_vals)):
        ax1.text(val, i, f' {val:.4f}', va='center', fontsize=9, fontweight='bold')
    
    # 训练vs验证准确率散点图
    ax2 = axes[1]
    for r in results:
        ax2.scatter(r['stable_train_acc'], r['stable_val_acc'], 
                   s=200, alpha=0.7, label=r['name'], edgecolors='black', linewidth=1.5)
    # 添加对角线（理想情况：训练准确率=验证准确率）
    max_acc = max([max(r['stable_train_acc'], r['stable_val_acc']) for r in results])
    ax2.plot([0, max_acc], [0, max_acc], 'r--', linewidth=2, label='Ideal Line (Train=Val)', alpha=0.5)
    ax2.set_xlabel('Stable Training Accuracy', fontsize=12)
    ax2.set_ylabel('Stable Validation Accuracy', fontsize=12)
        ax2.set_title('Training vs Validation Accuracy (Stable Period)', fontsize=14, fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    overfitting_path = output_dir / "ablation_overfitting_analysis.png"
    plt.savefig(overfitting_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] 过拟合分析图已保存: {overfitting_path}")
    
    # 4. 收敛性和稳定性分析图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 收敛速度对比
    ax1 = axes[0]
    sorted_results = sorted(results, key=lambda x: x.get('convergence_epoch', 999) if x.get('convergence_epoch') else 999)
    names = [r['name'] for r in sorted_results]
    conv_epochs = [r.get('convergence_epoch', 0) if r.get('convergence_epoch') else 0 for r in sorted_results]
    # 过滤掉无效值
    valid_data = [(n, e) for n, e in zip(names, conv_epochs) if e > 0]
    if valid_data:
        names_valid, epochs_valid = zip(*valid_data)
        colors_conv = cm.get_cmap('RdYlGn')(np.linspace(0.3, 0.9, len(epochs_valid)))
        bars = ax1.barh(names_valid, epochs_valid, color=colors_conv, alpha=0.7, edgecolor='black', linewidth=1)
        ax1.set_xlabel('Convergence Speed (Epoch to Reach 90% Best Accuracy)', fontsize=12)
        ax1.set_title('Convergence Speed Comparison', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        for i, (bar, epoch) in enumerate(zip(bars, epochs_valid)):
            ax1.text(epoch, i, f' {int(epoch)}', va='center', fontsize=9, fontweight='bold')
    
    # 稳定性对比（标准差）
    ax2 = axes[1]
    sorted_results_stable = sorted(results, key=lambda x: x['stable_std'])
    names_stable = [r['name'] for r in sorted_results_stable]
    stable_stds = [r['stable_std'] for r in sorted_results_stable]
    colors_stable = ['#2ecc71' if s < 0.005 else '#f39c12' if s < 0.01 else '#e74c3c' for s in stable_stds]
    
    bars = ax2.barh(names_stable, stable_stds, color=colors_stable, alpha=0.7, edgecolor='black', linewidth=1)
    ax2.set_xlabel('Stability Standard Deviation (σ)', fontsize=12)
    ax2.set_title('Training Stability Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    for i, (bar, std) in enumerate(zip(bars, stable_stds)):
        ax2.text(std, i, f' {std:.4f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    convergence_path = output_dir / "ablation_convergence_stability.png"
    plt.savefig(convergence_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] 收敛性和稳定性分析图已保存: {convergence_path}")
    
    # 5. 综合指标热力图
    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(14, max(8, len(results) * 0.6)))
        
        # 准备数据
        metrics_names = ['Comprehensive Score', 'Convergence Stable Acc', 'Best Acc', 'F1 Score', 'Stable Loss', 'Overfitting', 'Stability (σ)']
        # 按综合得分排序
        sorted_results_heatmap = sorted(results, key=lambda x: x.get('comprehensive_score', 0), reverse=True)
        model_names = [r['name'] for r in sorted_results_heatmap]
        
        # 归一化数据用于热力图
        metrics_data = []
        for r in sorted_results_heatmap:
            row = [
                r.get('comprehensive_score', 0),  # 综合得分（已经是0-1范围）
                r['stable_val_acc'],  # 收敛稳定准确率（0-1范围）
                r['best_val_acc'],  # 最佳准确率（0-1范围）
                r['f1_score'],  # F1分数（0-1范围）
                1.0 / (1.0 + r['stable_val_loss']),  # 损失越小越好，取倒数
                1.0 / (1.0 + abs(r['overfitting_degree'])),  # 过拟合越小越好
                1.0 / (1.0 + r['stable_std'] * 100),  # 标准差越小越好
            ]
            metrics_data.append(row)
        
        metrics_data = np.array(metrics_data)
        
        # 绘制热力图
        im = ax.imshow(metrics_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # 设置标签
        ax.set_xticks(np.arange(len(metrics_names)))
        ax.set_yticks(np.arange(len(model_names)))
        ax.set_xticklabels(metrics_names)
        ax.set_yticklabels(model_names)
        
        # 添加数值标注
        for i in range(len(model_names)):
            for j in range(len(metrics_names)):
                if j == 0:  # 综合得分
                    text = ax.text(j, i, f'{metrics_data[i, j]:.3f}',
                                 ha="center", va="center", color="black", fontsize=9, fontweight='bold')
                elif j < 4:  # 准确率、F1（0-1范围）
                    text = ax.text(j, i, f'{metrics_data[i, j]:.3f}',
                                 ha="center", va="center", color="black", fontsize=9, fontweight='bold')
                else:  # 其他指标显示归一化值
                    text = ax.text(j, i, f'{metrics_data[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontsize=9)
        
        ax.set_title('Ablation Study: Comprehensive Metrics Heatmap (Normalized, Green=Better)', fontsize=14, fontweight='bold', pad=20)
        plt.colorbar(im, ax=ax, label='归一化得分 (0-1)')
        plt.tight_layout()
        heatmap_path = output_dir / "ablation_metrics_heatmap.png"
        plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[*] 综合指标热力图已保存: {heatmap_path}")
    
    # 2. 综合性能得分柱状图（主要指标）
    fig, ax = plt.subplots(figsize=(14, 8))
    sorted_results = sorted(results, key=lambda x: x.get('comprehensive_score', 0), reverse=True)
    names = [r['name'] for r in sorted_results]
    comp_scores = [r.get('comprehensive_score', 0) for r in sorted_results]
    stable_accs = [r['stable_val_acc'] for r in sorted_results]
    
    # 归一化颜色映射（基于综合得分）
    max_score = max(comp_scores)
    min_score = min(comp_scores)
    colors_bar = [cm.get_cmap('RdYlGn')((score - min_score) / (max_score - min_score + 1e-6)) 
                 for score in comp_scores]
    
    x_pos = np.arange(len(names))
    width = 0.35
    
    # 绘制综合性能得分（主要）和收敛稳定准确率（参考）
    bars1 = ax.barh(x_pos - width/2, comp_scores, width, 
                   label='Comprehensive Score (Main Ranking)', color=colors_bar, 
                   alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax.barh(x_pos + width/2, stable_accs, width, 
                   label='Convergence Stable Accuracy', color='lightblue', 
                   alpha=0.6, edgecolor='black', linewidth=1)
    
    ax.set_xlabel('Score / Accuracy', fontsize=12)
    ax.set_title('Ablation Study: Comprehensive Score Comparison (Main Ranking Metric)', fontsize=14, fontweight='bold')
    ax.set_yticks(x_pos)
    ax.set_yticklabels(names)
    ax.set_xlim(0, max(max(comp_scores), max(stable_accs)) * 1.1)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='x')
    
    # 添加数值标签
    for i, (bar1, bar2, comp_score, stable_acc) in enumerate(zip(bars1, bars2, comp_scores, stable_accs)):
        ax.text(comp_score, i - width/2, f' {comp_score:.4f}', 
               va='center', fontsize=8, fontweight='bold')
        ax.text(stable_acc, i + width/2, f' {stable_acc:.4f}', 
               va='center', fontsize=8, alpha=0.7)
    
    plt.tight_layout()
    bar_path = output_dir / "ablation_comparison_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] 柱状对比图已保存: {bar_path}")


def generate_markdown_report(results: List[Dict], output_dir: Path):
    """生成Markdown格式的完整报告（英文版）"""
    baseline_name = "baseline_full"
    baseline = next((r for r in results if r['name'] == baseline_name), None)
    
    report = "# Ablation Study Complete Report\n\n"
    from datetime import datetime
    report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    report += "## 1. Experiment Overview\n\n"
    report += f"- **Total Experiments**: {len(results)}\n"
    report += f"- **Baseline Experiment**: {baseline_name}\n"
    if baseline:
        report += f"- **Baseline Best Accuracy**: {baseline['best_val_acc']:.4f} ({baseline['best_val_acc']*100:.2f}%)\n"
        report += f"- **Baseline Comprehensive Score**: {baseline.get('comprehensive_score', 0):.4f}\n"
    report += "\n"
    
    # 对比表格
    report += generate_comparison_table(results, baseline_name)
    report += "\n"
    
    # 结果分析
    report += "## 2. Results Analysis\n\n"
    
    # 按综合性能得分排序（主要指标）
    sorted_results = sorted(results, key=lambda x: x.get('comprehensive_score', 0), reverse=True)
    
    report += "### 2.1 Performance Ranking (by Comprehensive Score)\n\n"
    for i, r in enumerate(sorted_results, 1):
        comp_score = r.get('comprehensive_score', 0)
        if baseline:
            diff = comp_score - baseline.get('comprehensive_score', 0)
            diff_str = f"({diff:+.4f})" if diff != 0 else "(baseline)"
        else:
            diff_str = ""
        report += f"{i}. **{r['name']}**: Comprehensive Score {comp_score:.4f} {diff_str}\n"
        report += f"   - Convergence Stable Acc: {r['stable_val_acc']:.4f} ({r['stable_val_acc']*100:.2f}%), Best Acc: {r['best_val_acc']:.4f} ({r['best_val_acc']*100:.2f}%), Stability: σ={r['stable_std']:.4f}\n"
    report += "\n"
    
    # 关键发现
    report += "### 2.2 Key Findings (based on Comprehensive Score)\n\n"
    if baseline:
        baseline_score = baseline.get('comprehensive_score', 0)
        improvements = [r for r in results if r.get('comprehensive_score', 0) > baseline_score + 0.0001]
        degradations = [r for r in results if r.get('comprehensive_score', 0) < baseline_score - 0.0001]
        
        if improvements:
            report += "#### Configurations Improving Performance:\n"
            for r in sorted(improvements, key=lambda x: x.get('comprehensive_score', 0), reverse=True):
                diff = r.get('comprehensive_score', 0) - baseline_score
                report += f"- **{r['name']}**: Comprehensive Score +{diff:.4f} (Stable Acc: {r['stable_val_acc']:.4f})\n"
            report += "\n"
        
        if degradations:
            report += "#### Configurations Degrading Performance:\n"
            for r in sorted(degradations, key=lambda x: x.get('comprehensive_score', 0)):
                diff = r.get('comprehensive_score', 0) - baseline_score
                report += f"- **{r['name']}**: Comprehensive Score {diff:.4f} (Stable Acc: {r['stable_val_acc']:.4f})\n"
            report += "\n"
    
    # 稳定性分析
    report += "### 2.3 训练稳定性分析\n\n"
    report += "| 实验名称 | 收敛期平均准确率 | 收敛期标准差 | 稳定性评价 |\n"
    report += "|---------|----------------|-------------|-----------|\n"
    for r in sorted(results, key=lambda x: x['stable_val_acc'], reverse=True):
        stable_mean = r['stable_val_acc']
        stable_std = r['stable_std']
        if stable_std < 0.005:
            stability = "非常稳定 ⭐⭐⭐"
        elif stable_std < 0.01:
            stability = "稳定 ⭐⭐"
        else:
            stability = "一般 ⭐"
        report += f"| {r['name']} | {stable_mean:.4f} | {stable_std:.4f} | {stability} |\n"
    report += "\n"
    
    # 过拟合分析
    report += "### 2.4 过拟合分析\n\n"
    report += "| 实验名称 | 稳定期过拟合程度 | 最终过拟合程度 | 评价 |\n"
    report += "|---------|----------------|---------------|------|\n"
    for r in sorted(results, key=lambda x: abs(x.get('overfitting_degree', 0))):
        overfit_stable = r.get('overfitting_degree', 0)
        overfit_final = r.get('overfitting_final', 0)
        if abs(overfit_stable) < 0.05:
            eval_str = "✅ 良好"
        elif abs(overfit_stable) < 0.1:
            eval_str = "⚠️ 一般"
        else:
            eval_str = "❌ 严重"
        report += f"| {r['name']} | {overfit_stable:.4f} | {overfit_final:.4f} | {eval_str} |\n"
    report += "\n"
    
    # 收敛速度分析
    report += "### 2.5 收敛速度分析\n\n"
    report += "| 实验名称 | 收敛速度(Epoch) | 训练轮数 | 收敛效率 |\n"
    report += "|---------|----------------|---------|---------|\n"
    for r in sorted(results, key=lambda x: x.get('convergence_epoch', 999) if x.get('convergence_epoch') else 999):
        conv_epoch = r.get('convergence_epoch', 'N/A')
        total_epochs = r['epochs']
        if conv_epoch != 'N/A' and conv_epoch > 0:
            efficiency = (total_epochs / conv_epoch) if conv_epoch > 0 else 0
            conv_str = str(int(conv_epoch))
            eff_str = f"{efficiency:.2f}x"
        else:
            conv_str = "N/A"
            eff_str = "N/A"
        report += f"| {r['name']} | {conv_str} | {total_epochs} | {eff_str} |\n"
    report += "\n"
    
    # 图表说明
    report += "## 3. 可视化图表\n\n"
    report += "- `ablation_comparison_curves.png`: 训练曲线对比图（准确率和损失）\n"
    report += "- `ablation_comparison_bar.png`: 稳定准确率柱状对比图（主要指标）\n"
    report += "- `ablation_overfitting_analysis.png`: 过拟合分析图（过拟合程度 + 训练vs验证散点图）\n"
    report += "- `ablation_convergence_stability.png`: 收敛性和稳定性分析图\n"
    report += "- `ablation_metrics_heatmap.png`: 综合指标热力图（多维度对比）\n"
    report += "\n"
    
    # 结论
    report += "## 4. Conclusion\n\n"
    best_exp = sorted_results[0]  # 按综合性能得分排序后的第一个
    comp_score = best_exp.get('comprehensive_score', 0)
    report += f"- **Best Configuration**: {best_exp['name']} (Comprehensive Score: {comp_score:.4f})\n"
    report += f"  - Convergence Stable Accuracy: {best_exp['stable_val_acc']:.4f} ({best_exp['stable_val_acc']*100:.2f}%)\n"
    report += f"  - Best Accuracy: {best_exp['best_val_acc']:.4f} ({best_exp['best_val_acc']*100:.2f}%)\n"
    report += f"  - Stability: σ = {best_exp['stable_std']:.4f}\n"
    report += f"  - Convergence Stability Coefficient: {best_exp.get('convergence_stability_coef', 0):.4f}\n"
    if baseline and best_exp['name'] != baseline_name:
        diff = comp_score - baseline.get('comprehensive_score', 0)
        report += f"- **Improvement over Baseline**: +{diff:.4f} (Comprehensive Score)\n"
    report += "\n"
    report += "**Evaluation Method**: This report uses **Comprehensive Performance Score** as the main ranking metric,\n"
    report += "which combines convergence stable accuracy (70%), stability coefficient (10%), overfitting penalty (5%),\n"
    report += "and convergence speed penalty (2%). This provides a more comprehensive and reliable evaluation than\n"
    report += "using peak accuracy or final accuracy alone.\n"
    report += "\n"
    
    # 保存报告（英文名称）
    report_path = output_dir / "ablation_study_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"[*] Markdown报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="生成消融实验完整对比报告")
    parser.add_argument("--ablation-dir", type=str, 
                       default="../checkpoints/improved/ablation",
                       help="消融实验目录")
    parser.add_argument("--output-dir", type=str,
                       default="../checkpoints/improved/ablation",
                       help="报告输出目录")
    args = parser.parse_args()
    
    print("=" * 80)
    print("生成消融实验对比报告")
    print("=" * 80)
    
    # 加载结果
    print("\n[*] 加载实验结果...")
    results = load_ablation_results(args.ablation_dir)
    print(f"[*] 成功加载 {len(results)} 个实验结果")
    
    if not results:
        print("[!] 没有找到实验结果，请检查目录路径")
        return
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成图表
    print("\n[*] 生成对比图表...")
    plot_comparison_charts(results, output_dir)
    
    # 生成报告
    print("\n[*] 生成Markdown报告...")
    generate_markdown_report(results, output_dir)
    
    print("\n" + "=" * 80)
    print("报告生成完成！")
    print("=" * 80)
    print(f"\nOutput files:")
    print(f"  - {output_dir / 'ablation_study_report.md'}")
    print(f"  - {output_dir / 'ablation_comparison_curves.png'}")
    print(f"  - {output_dir / 'ablation_comparison_bar.png'}")


if __name__ == "__main__":
    main()
