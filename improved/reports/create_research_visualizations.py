"""
创建专业的科研可视化图表
包括：热力图、雷达图、性能-效率权衡图、组件贡献分析图等
"""
import json
import os
import sys
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from typing import Dict, List, Tuple
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# 设置中文字体和科研风格
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-paper')  # 科研论文风格
sns.set_palette("husl")

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def load_ablation_results(json_path: str = "../checkpoints/improved/ablation/ablation_stable_metrics.json") -> Dict:
    """加载消融实验结果"""
    if not os.path.exists(json_path):
        print(f"[!] 文件不存在: {json_path}")
        return {}
    
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_heatmap_comparison(results: Dict, save_path: str):
    """
    创建热力图：展示不同配置的性能对比
    """
    # 准备数据
    exp_names = []
    metrics_data = []
    
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    for name, metrics in sorted_results:
        exp_names.append(name.replace('_', ' ').title())
        metrics_data.append([
            metrics.get('stable_mean_last30pct', 0) * 100,
            metrics.get('best_val_acc', 0) * 100,
            metrics.get('stability_coef_30', 0) * 100,
            (1.0 - metrics.get('stable_std_last30pct', 0)) * 100,  # 稳定性（1-标准差）
        ])
    
    metrics_data = np.array(metrics_data)
    
    # 创建热力图
    fig, ax = plt.subplots(figsize=(10, max(8, len(exp_names) * 0.6)))
    
    metric_labels = ['稳定准确率\n(%)', '最佳准确率\n(%)', '稳定性系数\n(×100)', '稳定性\n(1-标准差)']
    
    im = ax.imshow(metrics_data, cmap='RdYlGn', aspect='auto', vmin=85, vmax=100)
    
    # 设置刻度
    ax.set_xticks(np.arange(len(metric_labels)))
    ax.set_yticks(np.arange(len(exp_names)))
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight='bold')
    ax.set_yticklabels(exp_names, fontsize=10)
    
    # 添加数值标注
    for i in range(len(exp_names)):
        for j in range(len(metric_labels)):
            text = ax.text(j, i, f'{metrics_data[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=9, fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('性能指标值', fontsize=12, fontweight='bold')
    
    ax.set_title('消融实验多维度性能热力图', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_radar_chart(results: Dict, save_path: str):
    """
    创建雷达图：多维度性能对比
    """
    # 选择top 5实验
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )[:5]
    
    # 准备数据
    categories = ['稳定准确率', '最佳准确率', '稳定性', '收敛性', '综合性能']
    num_vars = len(categories)
    
    # 计算角度
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(sorted_results)))
    
    for idx, (name, metrics) in enumerate(sorted_results):
        stable_acc = metrics.get('stable_mean_last30pct', 0) * 100
        best_acc = metrics.get('best_val_acc', 0) * 100
        stability = (1.0 - metrics.get('stable_std_last30pct', 0)) * 100
        convergence = metrics.get('stability_coef_30', 0) * 100
        comprehensive = (stable_acc + best_acc + stability + convergence) / 4
        
        values = [stable_acc, best_acc, stability, convergence, comprehensive]
        values += values[:1]  # 闭合
        
        ax.plot(angles, values, 'o-', linewidth=2, label=name.replace('_', ' ').title(), color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax.set_ylim(85, 100)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_yticklabels(['85%', '90%', '95%', '100%'], fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.set_title('Top 5 实验多维度性能雷达图', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_component_contribution(results: Dict, save_path: str):
    """
    创建组件贡献分析图：展示每个组件的贡献度
    """
    if 'baseline_full' not in results:
        print("[!] 未找到baseline_full，跳过此图")
        return
    
    baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
    
    # 分析各组件的贡献
    components = {
        'Mixup': {
            'baseline': baseline_stable,
            'removed': results.get('no_mixup', {}).get('stable_mean_last30pct', 0) * 100,
            'contribution': 0
        },
        'CutMix': {
            'baseline': baseline_stable,
            'removed': results.get('no_cutmix', {}).get('stable_mean_last30pct', 0) * 100,
            'contribution': 0
        },
        '强数据增强': {
            'baseline': baseline_stable,
            'removed': results.get('no_strong_aug', {}).get('stable_mean_last30pct', 0) * 100,
            'contribution': 0
        },
        '对比损失': {
            'baseline': baseline_stable,
            'removed': results.get('no_contrastive', {}).get('stable_mean_last30pct', 0) * 100,
            'contribution': 0
        },
    }
    
    # 计算贡献度（移除后性能变化）
    for comp_name, comp_data in components.items():
        if comp_data['removed'] > 0:
            comp_data['contribution'] = comp_data['removed'] - comp_data['baseline']
    
    # 准备绘图数据
    comp_names = list(components.keys())
    contributions = [components[c]['contribution'] for c in comp_names]
    colors = ['green' if c > 0 else 'red' for c in contributions]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(comp_names, contributions, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for i, (bar, contrib) in enumerate(zip(bars, contributions)):
        width = bar.get_width()
        ax.text(width + (0.1 if contrib > 0 else -0.1), bar.get_y() + bar.get_height()/2,
               f'{contrib:+.2f}%',
               ha='left' if contrib > 0 else 'right', va='center', fontsize=11, fontweight='bold')
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax.set_xlabel('组件贡献度 (%)', fontsize=12, fontweight='bold')
    ax.set_title('组件贡献度分析（移除组件后的性能变化）', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # 添加图例
    green_patch = mpatches.Patch(color='green', label='移除后性能提升（组件可能有害）')
    red_patch = mpatches.Patch(color='red', label='移除后性能下降（组件有效）')
    ax.legend(handles=[red_patch, green_patch], fontsize=10, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_performance_efficiency_tradeoff(results: Dict, save_path: str):
    """
    创建性能-效率权衡图：准确率 vs 稳定性
    """
    exp_names = []
    stable_accs = []
    stabilities = []  # 1 - 标准差
    
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    for name, metrics in sorted_results:
        exp_names.append(name.replace('_', ' ').title())
        stable_accs.append(metrics.get('stable_mean_last30pct', 0) * 100)
        stabilities.append((1.0 - metrics.get('stable_std_last30pct', 0)) * 100)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 标记baseline
    baseline_idx = None
    if 'baseline_full' in results:
        baseline_idx = exp_names.index('Baseline Full')
    
    scatter = ax.scatter(stabilities, stable_accs, s=200, alpha=0.6, 
                         c=range(len(exp_names)), cmap='viridis', 
                         edgecolors='black', linewidth=2)
    
    # 标记baseline
    if baseline_idx is not None:
        ax.scatter(stabilities[baseline_idx], stable_accs[baseline_idx], 
                  s=400, marker='*', color='red', edgecolors='black', 
                  linewidth=2, label='Baseline', zorder=5)
    
    # 添加标签
    for i, name in enumerate(exp_names):
        ax.annotate(name, (stabilities[i], stable_accs[i]), 
                   fontsize=8, alpha=0.8, 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    ax.set_xlabel('稳定性 (1 - 标准差, %)', fontsize=12, fontweight='bold')
    ax.set_ylabel('稳定准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('性能-效率权衡图：准确率 vs 稳定性\n（越靠右上角越好）', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(alpha=0.3, linestyle='--')
    
    if baseline_idx is not None:
        ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_ablation_waterfall(results: Dict, save_path: str):
    """
    创建瀑布图：展示从baseline到最优配置的性能提升路径
    """
    if 'baseline_full' not in results:
        print("[!] 未找到baseline_full，跳过此图")
        return
    
    baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
    
    # 构建提升路径
    improvements = [
        ('Baseline', baseline_stable, 0),
        ('学习率优化\n(lr=1e-4)', results.get('lr_1e-4', {}).get('stable_mean_last30pct', 0) * 100, 
         results.get('lr_1e-4', {}).get('stable_mean_last30pct', 0) * 100 - baseline_stable),
        ('移除强增强', results.get('no_strong_aug', {}).get('stable_mean_last30pct', 0) * 100,
         results.get('no_strong_aug', {}).get('stable_mean_last30pct', 0) * 100 - baseline_stable),
        ('keep_ratio优化', results.get('keep_ratio_0.1', {}).get('stable_mean_last30pct', 0) * 100,
         results.get('keep_ratio_0.1', {}).get('stable_mean_last30pct', 0) * 100 - baseline_stable),
    ]
    
    # 过滤掉无效数据
    improvements = [(name, acc, diff) for name, acc, diff in improvements if acc > 0]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    names = [imp[0] for imp in improvements]
    values = [imp[1] for imp in improvements]
    diffs = [imp[2] for imp in improvements]
    
    # 创建瀑布图
    cumulative = baseline_stable
    colors = ['steelblue' if i == 0 else ('green' if d > 0 else 'red') for i, d in enumerate(diffs)]
    
    for i, (name, value, diff) in enumerate(improvements):
        if i == 0:
            # Baseline bar
            ax.bar(i, value, color=colors[i], alpha=0.7, edgecolor='black', linewidth=2)
            ax.text(i, value/2, f'{value:.2f}%', ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='white')
        else:
            # 连接线
            ax.plot([i-1, i], [cumulative, cumulative], 'k-', linewidth=2, alpha=0.5)
            # 变化bar
            ax.bar(i, diff, bottom=cumulative, color=colors[i], alpha=0.7, 
                  edgecolor='black', linewidth=2)
            # 标签
            label_y = cumulative + diff/2
            ax.text(i, label_y, f'{diff:+.2f}%', ha='center', va='center',
                   fontsize=10, fontweight='bold', color='white' if abs(diff) > 0.5 else 'black')
            # 总值
            ax.text(i, value + 0.5, f'{value:.2f}%', ha='center', va='bottom',
                   fontsize=10, fontweight='bold')
            cumulative = value
    
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=11, fontweight='bold')
    ax.set_ylabel('稳定准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('消融实验性能提升瀑布图', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim([90, 96])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_training_curves_comparison(results: Dict, save_path: str):
    """
    创建训练曲线对比图：展示top 5实验的训练过程
    """
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )[:5]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(sorted_results)))
    
    for idx, (name, metrics) in enumerate(sorted_results):
        # 读取历史文件
        history_file = f"../checkpoints/improved/ablation/{name}/local_global_vit_expD_history.json"
        if not os.path.exists(history_file):
            continue
        
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            if not history:
                continue
            
            epochs = [h['epoch'] for h in history]
            val_accs = [h['val_acc'] * 100 for h in history]
            val_losses = [h['val_loss'] for h in history]
            
            label = name.replace('_', ' ').title()
            axes[0].plot(epochs, val_accs, label=label, color=colors[idx], linewidth=2, alpha=0.8)
            axes[1].plot(epochs, val_losses, label=label, color=colors[idx], linewidth=2, alpha=0.8)
        except:
            continue
    
    axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('验证准确率 (%)', fontsize=12, fontweight='bold')
    axes[0].set_title('Top 5 实验验证准确率曲线对比', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9, loc='best')
    axes[0].grid(alpha=0.3, linestyle='--')
    axes[0].set_ylim([85, 100])
    
    axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('验证损失', fontsize=12, fontweight='bold')
    axes[1].set_title('Top 5 实验验证损失曲线对比', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9, loc='best')
    axes[1].grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_statistical_significance(results: Dict, save_path: str):
    """
    创建统计显著性分析图：展示性能差异的置信区间
    """
    if 'baseline_full' not in results:
        print("[!] 未找到baseline_full，跳过此图")
        return
    
    baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
    baseline_std = results['baseline_full'].get('stable_std_last30pct', 0) * 100
    
    # 选择top 8实验
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )[:8]
    
    exp_names = []
    means = []
    stds = []
    improvements = []
    
    for name, metrics in sorted_results:
        if name == 'baseline_full':
            continue
        exp_names.append(name.replace('_', ' ').title())
        mean = metrics.get('stable_mean_last30pct', 0) * 100
        std = metrics.get('stable_std_last30pct', 0) * 100
        means.append(mean)
        stds.append(std)
        improvements.append(mean - baseline_stable)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(exp_names))
    
    # 绘制误差棒
    bars = ax.barh(y_pos, means, xerr=stds, color='steelblue', alpha=0.7, 
                   edgecolor='black', linewidth=1.5, capsize=5)
    
    # 添加baseline线
    ax.axvline(x=baseline_stable, color='red', linestyle='--', linewidth=2, 
              label=f'Baseline ({baseline_stable:.2f}%)', alpha=0.8)
    
    # 添加数值标签
    for i, (bar, mean, std, imp) in enumerate(zip(bars, means, stds, improvements)):
        width = bar.get_width()
        ax.text(width + std + 0.3, bar.get_y() + bar.get_height()/2,
               f'{mean:.2f}% ({imp:+.2f}%)',
               ha='left', va='center', fontsize=9, fontweight='bold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(exp_names, fontsize=10)
    ax.set_xlabel('稳定准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('统计显著性分析：稳定准确率对比（含误差棒）', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.legend(fontsize=10, loc='lower right')
    ax.set_xlim([90, 96])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_3d_surface(results: Dict, save_path: str):
    """
    创建3D表面图：展示超参数空间
    """
    # 提取keep_ratio和local_blocks相关的实验
    keep_ratio_exps = {}
    local_blocks_exps = {}
    
    for name, metrics in results.items():
        if 'keep_ratio' in name:
            if '0.1' in name:
                keep_ratio_exps[0.1] = metrics.get('stable_mean_last30pct', 0) * 100
            elif '0.5' in name:
                keep_ratio_exps[0.5] = metrics.get('stable_mean_last30pct', 0) * 100
        elif 'local_blocks' in name:
            if '_1' in name:
                local_blocks_exps[1] = metrics.get('stable_mean_last30pct', 0) * 100
            elif '_3' in name:
                local_blocks_exps[3] = metrics.get('stable_mean_last30pct', 0) * 100
    
    if 'baseline_full' in results:
        keep_ratio_exps[0.25] = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
        local_blocks_exps[2] = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
    
    if len(keep_ratio_exps) < 2 or len(local_blocks_exps) < 2:
        print("[!] 数据不足，跳过3D图")
        return
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 准备数据
    keep_ratios = sorted(keep_ratio_exps.keys())
    local_blocks = sorted(local_blocks_exps.keys())
    
    X, Y = np.meshgrid(keep_ratios, local_blocks)
    Z = np.zeros_like(X)
    
    # 填充Z值（简化处理，实际应该用插值）
    for i, kr in enumerate(keep_ratios):
        for j, lb in enumerate(local_blocks):
            if kr in keep_ratio_exps and lb in local_blocks_exps:
                Z[j, i] = (keep_ratio_exps[kr] + local_blocks_exps[lb]) / 2
            elif kr in keep_ratio_exps:
                Z[j, i] = keep_ratio_exps[kr]
            elif lb in local_blocks_exps:
                Z[j, i] = local_blocks_exps[lb]
    
    # 绘制3D表面
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Keep Ratio', fontsize=11, fontweight='bold')
    ax.set_ylabel('Local Blocks', fontsize=11, fontweight='bold')
    ax.set_zlabel('稳定准确率 (%)', fontsize=11, fontweight='bold')
    ax.set_title('超参数空间3D表面图', fontsize=14, fontweight='bold', pad=20)
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20, label='稳定准确率 (%)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_experiment_abcd_comparison(save_path: str):
    """
    创建实验A/B/C/D的对比图
    """
    # 加载实验A/B/C/D的结果
    exp_results = {}
    
    # 获取项目根目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    exp_files = {
        '实验A': os.path.join(project_root, 'checkpoints', 'baseline', 'vit_b16_history.json'),  # 纯ViT-B/16 (timm: vit_base_patch16_224) + 标准增强
        '实验B': os.path.join(project_root, 'checkpoints', 'improved', 'local_global_vit_expB_history.json'),  # 纯ViT-B/16 + Mixup/CutMix + 强增强
        '实验C': os.path.join(project_root, 'checkpoints', 'improved', 'local_global_vit_expC_history.json'),  # LocalGlobalViT + 标准增强
        '实验D': os.path.join(project_root, 'checkpoints', 'improved', 'local_global_vit_expD_history.json'),  # LocalGlobalViT + Mixup/CutMix + 强增强
    }
    
    for exp_name, file_path in exp_files.items():
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                if history:
                    exp_results[exp_name] = history
                    print(f"[*] 成功加载 {exp_name}: {len(history)} epochs")
            except Exception as e:
                print(f"[!] 加载 {exp_name} 失败: {e}")
                continue
        else:
            print(f"[!] 文件不存在: {file_path}")
    
    if len(exp_results) < 2:
        print("[!] 实验数据不足，跳过此图")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('实验A/B/C/D完整对比分析', fontsize=16, fontweight='bold', y=0.995)
    
    colors = {'实验A': '#1f77b4', '实验B': '#ff7f0e', '实验C': '#2ca02c', '实验D': '#d62728'}
    
    # 1. 验证准确率曲线
    ax1 = axes[0, 0]
    print(f"[*] 绘制验证准确率曲线，共 {len(exp_results)} 个实验")
    for exp_name, history in exp_results.items():
        epochs = [h['epoch'] for h in history]
        val_accs = [h['val_acc'] * 100 for h in history]
        print(f"    - {exp_name}: {len(epochs)} 个数据点，准确率范围 {min(val_accs):.2f}% - {max(val_accs):.2f}%")
        ax1.plot(epochs, val_accs, label=exp_name, color=colors.get(exp_name, 'gray'), 
                linewidth=2.5, alpha=0.8, marker='o', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax1.set_ylabel('验证准确率 (%)', fontsize=11, fontweight='bold')
    ax1.set_title('验证准确率曲线', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3, linestyle='--')
    # 根据实际数据范围设置y轴，使用更精细的刻度（每2%一个刻度）
    if exp_results:
        all_accs = []
        for history in exp_results.values():
            all_accs.extend([h['val_acc'] * 100 for h in history])
        if all_accs:
            y_min = max(70, min(all_accs) - 2)
            y_max = min(100, max(all_accs) + 2)
            ax1.set_ylim([y_min, y_max])
            ax1.set_yticks(np.arange(int(y_min), int(y_max) + 1, 2))  # 每2%一个刻度
    else:
        ax1.set_ylim([85, 98])
        ax1.set_yticks(np.arange(85, 99, 2))
    
    # 2. 验证损失曲线
    ax2 = axes[0, 1]
    for exp_name, history in exp_results.items():
        epochs = [h['epoch'] for h in history]
        val_losses = [h['val_loss'] for h in history]
        ax2.plot(epochs, val_losses, label=exp_name, color=colors.get(exp_name, 'gray'), 
                linewidth=2.5, alpha=0.8, marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('验证损失', fontsize=11, fontweight='bold')
    ax2.set_title('验证损失曲线', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3, linestyle='--')
    
    # 3. 最终性能对比（柱状图）
    ax3 = axes[1, 0]
    exp_names = list(exp_results.keys())
    best_accs = []
    stable_accs = []
    
    for exp_name in exp_names:
        history = exp_results[exp_name]
        val_accs = [h['val_acc'] * 100 for h in history]
        best_accs.append(max(val_accs))
        # 计算稳定准确率（最后30%）
        tail_start = int(len(val_accs) * 0.7)
        tail_vals = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs[-1:]
        stable_accs.append(np.mean(tail_vals) if tail_vals else max(val_accs))
    
    x = np.arange(len(exp_names))
    width = 0.35
    ax3.bar(x - width/2, best_accs, width, label='最佳准确率', color='#3498db', alpha=0.8)
    ax3.bar(x + width/2, stable_accs, width, label='稳定准确率', color='#e74c3c', alpha=0.8)
    ax3.set_xlabel('实验', fontsize=11, fontweight='bold')
    ax3.set_ylabel('准确率 (%)', fontsize=11, fontweight='bold')
    ax3.set_title('最终性能对比', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(exp_names, fontsize=10)
    ax3.legend(fontsize=10)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    # 根据实际数据范围设置y轴，使用更精细的刻度（每1%一个刻度）
    if best_accs and stable_accs:
        all_values = best_accs + stable_accs
        y_min = max(85, min(all_values) - 1)
        y_max = min(100, max(all_values) + 1)
        ax3.set_ylim([y_min, y_max])
        ax3.set_yticks(np.arange(int(y_min), int(y_max) + 1, 1))  # 每1%一个刻度
    else:
        ax3.set_ylim([88, 96])
        ax3.set_yticks(np.arange(88, 97, 1))
    
    # 4. 性能提升分析
    ax4 = axes[1, 1]
    if len(stable_accs) >= 2:
        improvements = []
        labels = []
        for i in range(1, len(stable_accs)):
            if stable_accs[i] > 0 and stable_accs[0] > 0:
                improvements.append(stable_accs[i] - stable_accs[0])
                labels.append(f'{exp_names[i]} vs {exp_names[0]}')
        
        if improvements:
            colors_bar = ['green' if imp > 0 else 'red' for imp in improvements]
            bars = ax4.barh(labels, improvements, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
            for bar, imp in zip(bars, improvements):
                width = bar.get_width()
                ax4.text(width + (0.1 if imp > 0 else -0.1), bar.get_y() + bar.get_height()/2,
                        f'{imp:+.2f}%', ha='left' if imp > 0 else 'right', va='center',
                        fontsize=10, fontweight='bold')
            ax4.axvline(x=0, color='black', linestyle='-', linewidth=1)
            ax4.set_xlabel('性能提升 (%)', fontsize=11, fontweight='bold')
            ax4.set_title('相对基线性能提升', fontsize=12, fontweight='bold')
            ax4.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def main():
    """主函数"""
    print("=" * 80)
    print("创建专业的科研可视化图表")
    print("=" * 80)
    
    # 加载结果
    results = load_ablation_results()
    
    if not results:
        print("[!] 未找到消融实验结果，请先运行 calculate_ablation_stable_metrics.py")
        return
    
    print(f"[*] 加载了 {len(results)} 个消融实验结果")
    
    # 创建输出目录
    output_dir = "../checkpoints/improved/ablation/visualizations/research"
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成各种专业图表
    print("\n[*] 正在生成专业科研可视化图表...")
    
    # 1. 热力图
    plot_heatmap_comparison(
        results,
        os.path.join(output_dir, "heatmap_performance.png")
    )
    
    # 2. 雷达图
    plot_radar_chart(
        results,
        os.path.join(output_dir, "radar_chart_top5.png")
    )
    
    # 3. 组件贡献分析图
    plot_component_contribution(
        results,
        os.path.join(output_dir, "component_contribution.png")
    )
    
    # 4. 性能-效率权衡图
    plot_performance_efficiency_tradeoff(
        results,
        os.path.join(output_dir, "performance_efficiency_tradeoff.png")
    )
    
    # 5. 瀑布图
    plot_ablation_waterfall(
        results,
        os.path.join(output_dir, "ablation_waterfall.png")
    )
    
    # 6. 训练曲线对比
    plot_training_curves_comparison(
        results,
        os.path.join(output_dir, "training_curves_top5.png")
    )
    
    # 7. 统计显著性分析
    plot_statistical_significance(
        results,
        os.path.join(output_dir, "statistical_significance.png")
    )
    
    # 8. 3D表面图
    plot_3d_surface(
        results,
        os.path.join(output_dir, "3d_surface_hyperparameters.png")
    )
    
    # 9. 实验A/B/C/D对比
    plot_experiment_abcd_comparison(
        os.path.join(output_dir, "experiment_abcd_comparison.png")
    )
    
    print("\n" + "=" * 80)
    print("[*] 所有专业科研可视化图表已生成完成！")
    print(f"[*] 输出目录: {output_dir}")
    print("=" * 80)
    print("\n生成的图表：")
    print("  1. heatmap_performance.png - 多维度性能热力图")
    print("  2. radar_chart_top5.png - Top 5实验雷达图")
    print("  3. component_contribution.png - 组件贡献度分析")
    print("  4. performance_efficiency_tradeoff.png - 性能-效率权衡图")
    print("  5. ablation_waterfall.png - 消融实验瀑布图")
    print("  6. training_curves_top5.png - Top 5训练曲线对比")
    print("  7. statistical_significance.png - 统计显著性分析")
    print("  8. 3d_surface_hyperparameters.png - 超参数3D表面图")
    print("  9. experiment_abcd_comparison.png - 实验A/B/C/D完整对比")
    print("=" * 80)


if __name__ == "__main__":
    main()
