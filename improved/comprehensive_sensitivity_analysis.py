"""
全面的超参数敏感性分析可视化

根据分析需求选择最合适的图表类型：
1. 单离散超参数的分布 + 对比：小提琴图 + 点图
2. 多超参数敏感性强弱排序：龙卷风图
3. 2个超参数的交互作用：交互热力图
"""
import json
import os
import glob
import re
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VISUALIZATION = True
    # 设置中文字体和样式
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    sns.set_style("whitegrid")
    sns.set_palette("husl")
except ImportError:
    HAS_VISUALIZATION = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    stats = None


def parse_history_filename(filename):
    """解析历史文件名"""
    pattern = r'sensitivity_patch_size_(\d+)_encoder_layers_(\d+)_run(\d+)_history\.json'
    match = re.match(pattern, filename)
    if match:
        return {
            'patch_size': int(match.group(1)),
            'encoder_layers': int(match.group(2)),
            'run_id': int(match.group(3))
        }
    return None


def load_training_history(history_file):
    """加载训练历史"""
    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        return history if isinstance(history, list) else []
    except Exception as e:
        print(f"[!] 无法读取 {history_file}: {e}")
        return []


def calculate_stable_accuracy(history, tail_ratio=0.3):
    """计算稳定收敛后的准确率（最后30%epoch的平均值）"""
    if not history:
        return 0.0, 0.0
    
    val_accs = [h.get('val_acc', 0) for h in history if 'val_acc' in h]
    if not val_accs:
        return 0.0, 0.0
    
    tail_start = int(len(val_accs) * (1 - tail_ratio))
    tail_accs = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs
    
    if tail_accs:
        return float(np.mean(tail_accs)), float(np.std(tail_accs))
    return max(val_accs), 0.0


def collect_data(history_dir: str):
    """收集所有训练数据"""
    history_files = glob.glob(os.path.join(history_dir, '*_history.json'))
    
    data = []
    config_results = defaultdict(list)
    
    print("加载训练历史...")
    for hf in sorted(history_files):
        filename = os.path.basename(hf)
        config = parse_history_filename(filename)
        
        if config is None:
            continue
        
        history = load_training_history(hf)
        if not history:
            continue
        
        stable_acc, stable_std = calculate_stable_accuracy(history)
        best_val_acc = max([h.get('val_acc', 0) for h in history])
        last_epoch = history[-1].get('epoch', 0)
        
        data.append({
            'patch_size': config['patch_size'],
            'encoder_layers': config['encoder_layers'],
            'run_id': config['run_id'],
            'stable_acc': stable_acc,
            'stable_std': stable_std,
            'best_val_acc': best_val_acc,
            'last_epoch': last_epoch
        })
        
        key = (config['patch_size'], config['encoder_layers'])
        config_results[key].append(stable_acc)
    
    print(f"加载了 {len(data)} 个训练结果")
    return data, config_results


def plot_violin_with_points(data, output_dir):
    """1. 小提琴图 + 点图：展示单离散超参数的分布 + 对比"""
    if not HAS_VISUALIZATION or not HAS_PANDAS:
        return
    
    df = pd.DataFrame(data)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # patch_size 的分布
    ax1 = axes[0]
    patch_data = []
    patch_labels = []
    for patch_size in sorted(df['patch_size'].unique()):
        subset = df[df['patch_size'] == patch_size]['stable_acc'].values
        patch_data.append(subset)
        patch_labels.append(f'Patch Size {patch_size}')
    
    parts = ax1.violinplot(patch_data, positions=range(len(patch_data)), 
                           showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#D43F3A')
        pc.set_alpha(0.7)
    
    # 添加点图
    for i, (patch_size, subset) in enumerate(zip(sorted(df['patch_size'].unique()), patch_data)):
        x_pos = np.random.normal(i, 0.05, size=len(subset))
        ax1.scatter(x_pos, subset, alpha=0.6, s=50, color='black', zorder=3)
    
    ax1.set_xticks(range(len(patch_labels)))
    ax1.set_xticklabels(patch_labels)
    ax1.set_ylabel('Stable Validation Accuracy', fontsize=12)
    ax1.set_title('Patch Size Sensitivity Analysis', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # encoder_layers 的分布
    ax2 = axes[1]
    layer_data = []
    layer_labels = []
    for encoder_layers in sorted(df['encoder_layers'].unique()):
        subset = df[df['encoder_layers'] == encoder_layers]['stable_acc'].values
        layer_data.append(subset)
        layer_labels.append(f'{encoder_layers} Layers')
    
    parts = ax2.violinplot(layer_data, positions=range(len(layer_data)),
                          showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#2E86AB')
        pc.set_alpha(0.7)
    
    # 添加点图
    for i, (encoder_layers, subset) in enumerate(zip(sorted(df['encoder_layers'].unique()), layer_data)):
        x_pos = np.random.normal(i, 0.05, size=len(subset))
        ax2.scatter(x_pos, subset, alpha=0.6, s=50, color='black', zorder=3)
    
    ax2.set_xticks(range(len(layer_labels)))
    ax2.set_xticklabels(layer_labels)
    ax2.set_ylabel('Stable Validation Accuracy', fontsize=12)
    ax2.set_title('Encoder Layers Sensitivity Analysis', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sensitivity_violin_plots.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 小提琴图已保存: {output_path}")
    plt.close()


def plot_tornado_chart(data, output_dir):
    """2. 龙卷风图：展示多超参数敏感性强弱排序"""
    if not HAS_VISUALIZATION or not HAS_PANDAS:
        return
    
    df = pd.DataFrame(data)
    
    # 计算每个超参数的平均影响
    baseline_patch = 16
    baseline_layers = 12
    
    # patch_size的影响
    patch_16 = df[df['patch_size'] == 16]['stable_acc'].mean()
    patch_32 = df[df['patch_size'] == 32]['stable_acc'].mean()
    patch_effect = patch_32 - patch_16
    
    # encoder_layers的影响
    layers_12 = df[df['encoder_layers'] == 12]['stable_acc'].mean()
    layers_15 = df[df['encoder_layers'] == 15]['stable_acc'].mean()
    layers_effect = layers_15 - layers_12
    
    # 创建龙卷风图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    params = ['Patch Size\n(32 vs 16)', 'Encoder Layers\n(15 vs 12)']
    effects = [patch_effect, layers_effect]
    colors = ['#D43F3A' if e < 0 else '#2E86AB' for e in effects]
    
    y_pos = np.arange(len(params))
    bars = ax.barh(y_pos, effects, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for i, (param, effect) in enumerate(zip(params, effects)):
        ax.text(effect + (0.01 if effect > 0 else -0.01), i, 
               f'{effect:+.4f}', 
               va='center', ha='left' if effect > 0 else 'right',
               fontsize=11, fontweight='bold')
    
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(params, fontsize=12)
    ax.set_xlabel('Effect on Validation Accuracy (Δ)', fontsize=12)
    ax.set_title('Hyperparameter Sensitivity Ranking (Tornado Chart)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sensitivity_tornado_chart.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 龙卷风图已保存: {output_path}")
    plt.close()


def plot_interaction_heatmap(data, output_dir):
    """3. 交互热力图：展示2个超参数的交互作用"""
    if not HAS_VISUALIZATION or not HAS_PANDAS:
        return
    
    df = pd.DataFrame(data)
    
    # 创建热力图数据
    heatmap_data = []
    patch_sizes = sorted(df['patch_size'].unique())
    encoder_layers_list = sorted(df['encoder_layers'].unique())
    
    for encoder_layers in encoder_layers_list:
        row = []
        for patch_size in patch_sizes:
            subset = df[(df['patch_size'] == patch_size) & 
                       (df['encoder_layers'] == encoder_layers)]['stable_acc']
            if len(subset) > 0:
                row.append(subset.mean())
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_array = np.array(heatmap_data)
    
    # 绘制热力图
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(heatmap_array, cmap='RdYlGn', aspect='auto', vmin=heatmap_array.min(), vmax=heatmap_array.max())
    
    # 设置刻度
    ax.set_xticks(np.arange(len(patch_sizes)))
    ax.set_yticks(np.arange(len(encoder_layers_list)))
    ax.set_xticklabels([f'Patch {ps}' for ps in patch_sizes])
    ax.set_yticklabels([f'{el} Layers' for el in encoder_layers_list])
    
    # 添加数值标注
    for i in range(len(encoder_layers_list)):
        for j in range(len(patch_sizes)):
            if not np.isnan(heatmap_array[i, j]):
                text = ax.text(j, i, f'{heatmap_array[i, j]:.3f}',
                             ha="center", va="center", color="black", fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Stable Validation Accuracy', fontsize=12)
    
    ax.set_title('Hyperparameter Interaction Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Patch Size', fontsize=12)
    ax.set_ylabel('Encoder Layers', fontsize=12)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sensitivity_interaction_heatmap.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 交互热力图已保存: {output_path}")
    plt.close()


def plot_training_curves(history_dir, output_dir):
    """4. 训练曲线图：展示不同配置的训练过程"""
    if not HAS_VISUALIZATION:
        return
    
    import glob
    import re
    
    history_files = glob.glob(os.path.join(history_dir, '*_history.json'))
    
    # 按配置分组
    config_curves = {}
    
    for hf in sorted(history_files):
        filename = os.path.basename(hf)
        pattern = r'sensitivity_patch_size_(\d+)_encoder_layers_(\d+)_run(\d+)_history\.json'
        match = re.match(pattern, filename)
        if not match:
            continue
        
        patch_size = int(match.group(1))
        encoder_layers = int(match.group(2))
        run_id = int(match.group(3))
        
        config_key = (patch_size, encoder_layers)
        if config_key not in config_curves:
            config_curves[config_key] = []
        
        try:
            with open(hf, 'r') as f:
                history = json.load(f)
            if history:
                epochs = [h.get('epoch', 0) for h in history]
                val_accs = [h.get('val_acc', 0) for h in history]
                config_curves[config_key].append({
                    'run_id': run_id,
                    'epochs': epochs,
                    'val_accs': val_accs
                })
        except:
            pass
    
    # 绘制训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Patch Size 对比（固定encoder_layers=12）
    ax1 = axes[0]
    for patch_size in [16, 32]:
        key = (patch_size, 12)
        if key in config_curves:
            for run_data in config_curves[key]:
                run_id = run_data['run_id']
                ax1.plot(run_data['epochs'], run_data['val_accs'], 
                        alpha=0.6, linewidth=1.5, 
                        label=f'Patch {patch_size} (run{run_id})')
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Training Curves: Patch Size Comparison\n(Encoder Layers=12)', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Encoder Layers 对比（固定patch_size=16）
    ax2 = axes[1]
    for encoder_layers in [12, 15]:
        key = (16, encoder_layers)
        if key in config_curves:
            for run_data in config_curves[key]:
                run_id = run_data['run_id']
                ax2.plot(run_data['epochs'], run_data['val_accs'], 
                        alpha=0.6, linewidth=1.5,
                        label=f'{encoder_layers} Layers (run{run_id})')
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Accuracy', fontsize=12)
    ax2.set_title('Training Curves: Encoder Layers Comparison\n(Patch Size=16)', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sensitivity_training_curves.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 训练曲线图已保存: {output_path}")
    plt.close()


def generate_comprehensive_report(data, config_results, output_dir):
    """生成综合分析报告（包含统计显著性检验）"""
    if not HAS_PANDAS:
        return
    
    df = pd.DataFrame(data)
    
    # 基准配置
    baseline_patch = 16
    baseline_layers = 12
    baseline_key = (baseline_patch, baseline_layers)
    
    # 获取基准配置的数据
    baseline_data = []
    for hf in glob.glob(os.path.join(output_dir, '*_history.json')):
        if f'patch_size_{baseline_patch}_encoder_layers_{baseline_layers}' in os.path.basename(hf):
            try:
                with open(hf, 'r') as f:
                    history = json.load(f)
                if history:
                    stable_acc, _ = calculate_stable_accuracy(history)
                    baseline_data.append(stable_acc)
            except:
                pass
    
    baseline_mean = np.mean(baseline_data) if baseline_data else 0.0
    
    # 生成统计摘要（包含显著性检验）
    summary = []
    
    print("\n" + "=" * 80)
    print("敏感性分析统计摘要（含显著性检验）")
    print("=" * 80)
    
    print(f"\n基准配置 (patch_size={baseline_patch}, encoder_layers={baseline_layers}):")
    print(f"  稳定准确率: {baseline_mean:.4f} ± {np.std(baseline_data):.4f} (n={len(baseline_data)})")
    
    # Patch Size 分析（与基准对比）
    print("\nPatch Size 敏感性分析:")
    for patch_size in sorted(df['patch_size'].unique()):
        if patch_size == baseline_patch:
            continue  # 跳过基准值
        
        subset = df[df['patch_size'] == patch_size]['stable_acc'].values
        mean_acc = np.mean(subset)
        std_acc = np.std(subset)
        delta = mean_acc - baseline_mean
        
        # 统计检验
        p_value = None
        significant = None
        cohens_d = None
        effect_size = None
        
        if len(baseline_data) >= 2 and len(subset) >= 2 and HAS_SCIPY:
            try:
                t_stat, p_value = stats.ttest_ind(subset, baseline_data)
                significant = p_value < 0.05
                
                # 计算Cohen's d
                pooled_std = np.sqrt((np.var(subset) + np.var(baseline_data)) / 2)
                if pooled_std > 0:
                    cohens_d = (mean_acc - baseline_mean) / pooled_std
                    if abs(cohens_d) < 0.2:
                        effect_size = "Small"
                    elif abs(cohens_d) < 0.5:
                        effect_size = "Medium"
                    elif abs(cohens_d) < 0.8:
                        effect_size = "Large"
                    else:
                        effect_size = "Very Large"
            except Exception as e:
                pass
        
        sig_str = " ***" if significant else ""
        p_str = f" (p={p_value:.4f})" if p_value is not None else ""
        effect_str = f" [Effect: {effect_size}]" if effect_size else ""
        
        print(f"  Patch Size {patch_size}: {mean_acc:.4f} ± {std_acc:.4f} (Δ={delta:+.4f}){p_str}{sig_str}{effect_str}")
        
        summary.append({
            'Hyperparameter': 'patch_size',
            'Value': patch_size,
            'Mean_Accuracy': mean_acc,
            'Std': std_acc,
            'Delta': delta,
            'P_Value': p_value if p_value is not None else '',
            'Significant': 'Yes' if significant else 'No' if p_value is not None else 'N/A',
            'Cohens_D': cohens_d if cohens_d is not None else '',
            'Effect_Size': effect_size if effect_size else '',
            'N_Runs': len(subset)
        })
    
    # Encoder Layers 分析（与基准对比）
    print("\nEncoder Layers 敏感性分析:")
    for encoder_layers in sorted(df['encoder_layers'].unique()):
        if encoder_layers == baseline_layers:
            continue  # 跳过基准值
        
        subset = df[df['encoder_layers'] == encoder_layers]['stable_acc'].values
        mean_acc = np.mean(subset)
        std_acc = np.std(subset)
        delta = mean_acc - baseline_mean
        
        # 统计检验
        p_value = None
        significant = None
        cohens_d = None
        effect_size = None
        
        if len(baseline_data) >= 2 and len(subset) >= 2 and HAS_SCIPY:
            try:
                t_stat, p_value = stats.ttest_ind(subset, baseline_data)
                significant = p_value < 0.05
                
                # 计算Cohen's d
                pooled_std = np.sqrt((np.var(subset) + np.var(baseline_data)) / 2)
                if pooled_std > 0:
                    cohens_d = (mean_acc - baseline_mean) / pooled_std
                    if abs(cohens_d) < 0.2:
                        effect_size = "Small"
                    elif abs(cohens_d) < 0.5:
                        effect_size = "Medium"
                    elif abs(cohens_d) < 0.8:
                        effect_size = "Large"
                    else:
                        effect_size = "Very Large"
            except Exception as e:
                pass
        
        sig_str = " ***" if significant else ""
        p_str = f" (p={p_value:.4f})" if p_value is not None else ""
        effect_str = f" [Effect: {effect_size}]" if effect_size else ""
        
        print(f"  {encoder_layers} Layers: {mean_acc:.4f} ± {std_acc:.4f} (Δ={delta:+.4f}){p_str}{sig_str}{effect_str}")
        
        summary.append({
            'Hyperparameter': 'encoder_layers',
            'Value': encoder_layers,
            'Mean_Accuracy': mean_acc,
            'Std': std_acc,
            'Delta': delta,
            'P_Value': p_value if p_value is not None else '',
            'Significant': 'Yes' if significant else 'No' if p_value is not None else 'N/A',
            'Cohens_D': cohens_d if cohens_d is not None else '',
            'Effect_Size': effect_size if effect_size else '',
            'N_Runs': len(subset)
        })
    
    # 保存摘要（包含统计检验结果）
    summary_df = pd.DataFrame(summary)
    csv_path = os.path.join(output_dir, 'sensitivity_summary.csv')
    summary_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[*] 统计摘要（含显著性检验）已保存: {csv_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="全面的超参数敏感性分析可视化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--history-dir", 
                       default="../checkpoints/improved/hparam_sensitivity",
                       help="训练历史文件目录")
    parser.add_argument("--output-dir", 
                       default=None,
                       help="输出目录（默认与history-dir相同）")
    
    args = parser.parse_args()
    
    history_dir = os.path.abspath(args.history_dir)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir else history_dir
    
    if not os.path.exists(history_dir):
        print(f"[!] 历史文件目录不存在: {history_dir}")
        return
    
    if not HAS_VISUALIZATION:
        print("[!] 警告: matplotlib/seaborn 未安装，无法生成可视化图表")
        print("    请安装: pip install matplotlib seaborn")
    
    # 收集数据
    data, config_results = collect_data(history_dir)
    
    if not data:
        print("[!] 未找到有效的训练数据")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成可视化
    print("\n生成可视化图表...")
    if HAS_VISUALIZATION:
        plot_violin_with_points(data, output_dir)
        plot_tornado_chart(data, output_dir)
        plot_interaction_heatmap(data, output_dir)
        plot_training_curves(history_dir, output_dir)
    
    # 生成统计报告
    generate_comprehensive_report(data, config_results, output_dir)
    
    print("\n" + "=" * 80)
    print("[√] 综合分析完成！")
    print("=" * 80)
    print(f"\n生成的文件保存在: {output_dir}")
    print("  - sensitivity_violin_plots.png: Violin plots (distribution comparison)")
    print("  - sensitivity_tornado_chart.png: Tornado chart (sensitivity ranking)")
    print("  - sensitivity_interaction_heatmap.png: Interaction heatmap (interaction effects)")
    print("  - sensitivity_training_curves.png: Training curves (training process)")
    print("  - sensitivity_summary.csv: Statistical summary")


if __name__ == "__main__":
    main()
