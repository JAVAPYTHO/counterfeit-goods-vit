"""
可视化消融实验稳定准确率对比
生成多种对比图表
"""
import json
import os
import sys
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from typing import Dict, List, Tuple

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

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


def plot_best_vs_stable_comparison(results: Dict, save_path: str):
    """
    绘制最佳准确率 vs 稳定准确率对比图
    """
    # 按稳定准确率排序
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    exp_names = [name for name, _ in sorted_results]
    best_accs = [metrics.get('best_val_acc', 0) * 100 for _, metrics in sorted_results]
    stable_accs = [metrics.get('stable_mean_last30pct', 0) * 100 for _, metrics in sorted_results]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(exp_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, best_accs, width, label='最佳准确率 (Best Val Acc)', 
                   color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, stable_accs, width, label='稳定准确率 (Stable Mean Last 30%)', 
                   color='#e74c3c', alpha=0.8)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%',
                   ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('实验名称', fontsize=12, fontweight='bold')
    ax.set_ylabel('准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('消融实验：最佳准确率 vs 稳定准确率对比', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim([85, 100])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_stable_accuracy_ranking(results: Dict, save_path: str):
    """
    绘制稳定准确率排名图
    """
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    exp_names = [name for name, _ in sorted_results]
    stable_accs = [metrics.get('stable_mean_last30pct', 0) * 100 for _, metrics in sorted_results]
    stable_stds = [metrics.get('stable_std_last30pct', 0) * 100 for _, metrics in sorted_results]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#2ecc71' if name == 'baseline_full' else '#3498db' for name in exp_names]
    
    bars = ax.barh(exp_names, stable_accs, xerr=stable_stds, 
                   color=colors, alpha=0.7, capsize=5)
    
    # 添加数值标签
    for i, (bar, acc, std) in enumerate(zip(bars, stable_accs, stable_stds)):
        width = bar.get_width()
        ax.text(width + std + 0.2, bar.get_y() + bar.get_height()/2,
               f'{acc:.2f}% (±{std:.2f}%)',
               ha='left', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('稳定准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('消融实验稳定准确率排名（最后30% epoch平均）', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim([85, 96])
    
    # 添加baseline线
    if 'baseline_full' in results:
        baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
        ax.axvline(x=baseline_stable, color='red', linestyle='--', linewidth=2, 
                  label=f'Baseline ({baseline_stable:.2f}%)', alpha=0.7)
        ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_improvement_over_baseline(results: Dict, save_path: str):
    """
    绘制相对于baseline的提升幅度
    """
    if 'baseline_full' not in results:
        print("[!] 未找到baseline_full，跳过此图")
        return
    
    baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
    
    # 计算相对baseline的提升
    improvements = []
    exp_names = []
    for name, metrics in results.items():
        if name == 'baseline_full':
            continue
        stable_acc = metrics.get('stable_mean_last30pct', 0) * 100
        improvement = stable_acc - baseline_stable
        improvements.append(improvement)
        exp_names.append(name)
    
    # 按提升幅度排序
    sorted_data = sorted(zip(exp_names, improvements), key=lambda x: x[1], reverse=True)
    exp_names, improvements = zip(*sorted_data)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
    
    bars = ax.barh(exp_names, improvements, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, imp in zip(bars, improvements):
        width = bar.get_width()
        ax.text(width + (0.1 if imp > 0 else -0.1), bar.get_y() + bar.get_height()/2,
               f'{imp:+.2f}%',
               ha='left' if imp > 0 else 'right', va='center', fontsize=9, fontweight='bold')
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.set_xlabel('相对Baseline的提升 (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'消融实验稳定准确率相对Baseline的提升（Baseline: {baseline_stable:.2f}%）', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_stability_comparison(results: Dict, save_path: str):
    """
    绘制稳定性对比图（准确率 vs 标准差）
    """
    exp_names = list(results.keys())
    stable_accs = [results[name].get('stable_mean_last30pct', 0) * 100 for name in exp_names]
    stable_stds = [results[name].get('stable_std_last30pct', 0) * 100 for name in exp_names]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 标记baseline
    colors = ['red' if name == 'baseline_full' else 'blue' for name in exp_names]
    sizes = [200 if name == 'baseline_full' else 100 for name in exp_names]
    
    scatter = ax.scatter(stable_stds, stable_accs, c=colors, s=sizes, alpha=0.6, edgecolors='black', linewidth=1.5)
    
    # 添加标签
    for name, acc, std in zip(exp_names, stable_accs, stable_stds):
        ax.annotate(name, (std, acc), fontsize=8, alpha=0.8)
    
    ax.set_xlabel('稳定标准差 (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('稳定准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('消融实验稳定性对比：准确率 vs 标准差\n（越靠右上角越好：高准确率 + 低标准差）', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(alpha=0.3, linestyle='--')
    
    # 添加图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Baseline'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='其他实验')
    ]
    ax.legend(handles=legend_elements, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def plot_comprehensive_comparison(results: Dict, save_path: str):
    """
    绘制综合对比图（多个指标）
    """
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    exp_names = [name for name, _ in sorted_results]
    best_accs = [metrics.get('best_val_acc', 0) * 100 for _, metrics in sorted_results]
    stable_accs = [metrics.get('stable_mean_last30pct', 0) * 100 for _, metrics in sorted_results]
    final_accs = [metrics.get('final_val_acc', 0) * 100 for _, metrics in sorted_results]
    stability_coefs = [metrics.get('stability_coef_30', 0) * 100 for _, metrics in sorted_results]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('消融实验综合对比分析', fontsize=16, fontweight='bold', y=0.995)
    
    x = np.arange(len(exp_names))
    width = 0.25
    
    # 1. 准确率对比（最佳、稳定、最终）
    ax1 = axes[0, 0]
    ax1.bar(x - width, best_accs, width, label='最佳准确率', color='#3498db', alpha=0.8)
    ax1.bar(x, stable_accs, width, label='稳定准确率', color='#e74c3c', alpha=0.8)
    ax1.bar(x + width, final_accs, width, label='最终准确率', color='#2ecc71', alpha=0.8)
    ax1.set_xlabel('实验名称', fontsize=10)
    ax1.set_ylabel('准确率 (%)', fontsize=10)
    ax1.set_title('准确率对比', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=8)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([85, 100])
    
    # 2. 稳定准确率排名
    ax2 = axes[0, 1]
    colors2 = ['#2ecc71' if name == 'baseline_full' else '#3498db' for name in exp_names]
    ax2.barh(exp_names, stable_accs, color=colors2, alpha=0.7)
    ax2.set_xlabel('稳定准确率 (%)', fontsize=10)
    ax2.set_title('稳定准确率排名', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.set_xlim([88, 96])
    
    # 3. 稳定性系数
    ax3 = axes[1, 0]
    ax3.bar(x, stability_coefs, color='#9b59b6', alpha=0.7)
    ax3.set_xlabel('实验名称', fontsize=10)
    ax3.set_ylabel('稳定性系数 (×100)', fontsize=10)
    ax3.set_title('稳定性系数（值越大越好）', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=8)
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. 相对baseline提升
    if 'baseline_full' in results:
        baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0) * 100
        improvements = [(acc - baseline_stable) for acc in stable_accs]
        colors4 = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
        ax4 = axes[1, 1]
        ax4.bar(x, improvements, color=colors4, alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax4.set_xlabel('实验名称', fontsize=10)
        ax4.set_ylabel('相对Baseline提升 (%)', fontsize=10)
        ax4.set_title(f'相对Baseline提升（Baseline: {baseline_stable:.2f}%）', fontsize=12, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=8)
        ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {save_path}")
    plt.close()


def main():
    """主函数"""
    print("=" * 80)
    print("生成消融实验稳定准确率可视化对比图")
    print("=" * 80)
    
    # 加载结果
    results = load_ablation_results()
    
    if not results:
        print("[!] 未找到消融实验结果，请先运行 calculate_ablation_stable_metrics.py")
        return
    
    print(f"[*] 加载了 {len(results)} 个消融实验结果")
    
    # 创建输出目录
    output_dir = "../checkpoints/improved/visualization_results/ablation/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成各种图表
    print("\n[*] 正在生成可视化图表...")
    
    # 1. 最佳 vs 稳定准确率对比
    plot_best_vs_stable_comparison(
        results, 
        os.path.join(output_dir, "best_vs_stable_comparison.png")
    )
    
    # 2. 稳定准确率排名
    plot_stable_accuracy_ranking(
        results,
        os.path.join(output_dir, "stable_accuracy_ranking.png")
    )
    
    # 3. 相对baseline提升
    plot_improvement_over_baseline(
        results,
        os.path.join(output_dir, "improvement_over_baseline.png")
    )
    
    # 4. 稳定性对比（准确率 vs 标准差）
    plot_stability_comparison(
        results,
        os.path.join(output_dir, "stability_comparison.png")
    )
    
    # 5. 综合对比图
    plot_comprehensive_comparison(
        results,
        os.path.join(output_dir, "comprehensive_comparison.png")
    )
    
    print("\n" + "=" * 80)
    print("[*] 所有可视化图表已生成完成！")
    print(f"[*] 输出目录: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
