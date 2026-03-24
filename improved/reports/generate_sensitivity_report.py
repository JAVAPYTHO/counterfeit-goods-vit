"""
从已完成的训练历史文件生成敏感性分析报告

不需要重新训练，直接分析已有的历史文件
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
    from matplotlib import cm
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    class pd:
        @staticmethod
        class DataFrame:
            def __init__(self, data):
                self.data = data
            def to_csv(self, path, **kwargs):
                import csv
                if self.data:
                    with open(path, 'w', encoding=kwargs.get('encoding', 'utf-8')) as f:
                        writer = csv.DictWriter(f, fieldnames=self.data[0].keys())
                        writer.writeheader()
                        writer.writerows(self.data)

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    stats = None

# 设置中文字体
if HAS_MATPLOTLIB:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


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


def generate_report(history_dir: str, output_dir: str = None):
    """生成敏感性分析报告"""
    if output_dir is None:
        output_dir = history_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 基准配置
    baseline_config = {
        "patch_size": 16,
        "encoder_layers": 12,
    }
    
    # 查找所有历史文件
    history_files = glob.glob(os.path.join(history_dir, '*_history.json'))
    
    # 按配置分组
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
        last_epoch = history[-1].get('epoch', 0)
        
        config_key = (config['patch_size'], config['encoder_layers'])
        config_results[config_key].append({
            'run_id': config['run_id'],
            'stable_acc': stable_acc,
            'stable_std': stable_std,
            'last_epoch': last_epoch,
            'history': history
        })
    
    print(f"\n找到 {len(config_results)} 个配置组合")
    
    # 计算基准配置的结果
    baseline_key = (baseline_config['patch_size'], baseline_config['encoder_layers'])
    baseline_runs = config_results.get(baseline_key, [])
    
    if baseline_runs:
        baseline_accs = [r['stable_acc'] for r in baseline_runs]
        baseline_mean = np.mean(baseline_accs)
        baseline_std = np.std(baseline_accs)
        print(f"\n基准配置 (patch_size=16, encoder_layers=12):")
        print(f"  稳定准确率: {baseline_mean:.4f} ± {baseline_std:.4f}")
        print(f"  运行次数: {len(baseline_runs)}")
    else:
        print("\n[!] 警告: 未找到基准配置的训练结果")
        baseline_mean = 0.0
        baseline_std = 0.0
    
    # 分析每个超参数
    results = {}
    
    # 分析 patch_size
    print("\n" + "=" * 80)
    print("分析 patch_size 敏感性")
    print("=" * 80)
    
    patch_size_results = []
    for patch_size in [16, 32]:
        if patch_size == baseline_config['patch_size']:
            continue
        
        key = (patch_size, baseline_config['encoder_layers'])
        runs = config_results.get(key, [])
        
        if runs:
            accs = [r['stable_acc'] for r in runs]
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            delta = mean_acc - baseline_mean
            
            # 统计检验
            p_value = None
            significant = None
            if len(baseline_accs) >= 2 and len(accs) >= 2 and HAS_SCIPY:
                try:
                    t_stat, p_value = stats.ttest_ind(accs, baseline_accs)
                    significant = p_value < 0.05
                except:
                    pass
            
            patch_size_results.append({
                'value': patch_size,
                'stable_val_acc': mean_acc,
                'stable_std': std_acc,
                'delta_stable_acc': delta,
                'n_runs': len(runs),
                'p_value': p_value,
                'significant': significant
            })
            
            print(f"  patch_size={patch_size}: {mean_acc:.4f} ± {std_acc:.4f} (Δ={delta:+.4f})")
    
    results['patch_size'] = patch_size_results
    
    # 分析 encoder_layers
    print("\n" + "=" * 80)
    print("分析 encoder_layers 敏感性")
    print("=" * 80)
    
    encoder_layers_results = []
    for encoder_layers in [12, 15]:
        if encoder_layers == baseline_config['encoder_layers']:
            continue
        
        key = (baseline_config['patch_size'], encoder_layers)
        runs = config_results.get(key, [])
        
        if runs:
            accs = [r['stable_acc'] for r in runs]
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            delta = mean_acc - baseline_mean
            
            # 统计检验
            p_value = None
            significant = None
            if len(baseline_accs) >= 2 and len(accs) >= 2 and HAS_SCIPY:
                try:
                    t_stat, p_value = stats.ttest_ind(accs, baseline_accs)
                    significant = p_value < 0.05
                except:
                    pass
            
            encoder_layers_results.append({
                'value': encoder_layers,
                'stable_val_acc': mean_acc,
                'stable_std': std_acc,
                'delta_stable_acc': delta,
                'n_runs': len(runs),
                'p_value': p_value,
                'significant': significant
            })
            
            print(f"  encoder_layers={encoder_layers}: {mean_acc:.4f} ± {std_acc:.4f} (Δ={delta:+.4f})")
    
    results['encoder_layers'] = encoder_layers_results
    
    # 保存结果
    results_to_save = {
        'baseline_config': baseline_config,
        'baseline_result': {
            'stable_val_acc': baseline_mean,
            'stable_std': baseline_std
        },
        'results': results
    }
    
    results_file = os.path.join(output_dir, 'sensitivity_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_to_save, f, ensure_ascii=False, indent=2)
    print(f"\n[*] 结果已保存: {results_file}")
    
    # 生成汇总表格
    if HAS_PANDAS:
        rows = []
        for hparam_name, hparam_results in results.items():
            for result in hparam_results:
                rows.append({
                    'Hyperparameter': hparam_name,
                    'Value': result['value'],
                    'Stable_Val_Acc': result['stable_val_acc'],
                    'Stable_Std': result['stable_std'],
                    'Delta_Stable_Acc': result['delta_stable_acc'],
                    'P_Value': result.get('p_value', ''),
                    'Significant': '是' if result.get('significant') else '否' if result.get('p_value') is not None else 'N/A',
                    'N_Runs': result['n_runs']
                })
        
        df = pd.DataFrame(rows)
        csv_path = os.path.join(output_dir, 'sensitivity_summary.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[*] 汇总表格已保存: {csv_path}")
    
    # 生成可视化
    if HAS_MATPLOTLIB and results:
        plot_sensitivity_curves(results, baseline_mean, output_dir)
    
    # 生成Markdown报告
    generate_markdown_report(results, baseline_config, baseline_mean, baseline_std, output_dir)
    
    print("\n" + "=" * 80)
    print("[√] 分析报告生成完成！")
    print("=" * 80)


def plot_sensitivity_curves(results, baseline_mean, output_dir):
    """绘制敏感性曲线"""
    n_hparams = len(results)
    if n_hparams == 0:
        return
    
    fig, axes = plt.subplots(1, n_hparams, figsize=(15, 5))
    if n_hparams == 1:
        axes = [axes]
    
    for idx, (hparam_name, hparam_results) in enumerate(results.items()):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        if not hparam_results:
            continue
        
        values = [r['value'] for r in hparam_results]
        stable_accs = [r['stable_val_acc'] for r in hparam_results]
        stable_stds = [r['stable_std'] for r in hparam_results]
        deltas = [r['delta_stable_acc'] for r in hparam_results]
        
        ax2 = ax.twinx()
        ax.errorbar(values, stable_accs, yerr=stable_stds,
                   marker='o', linewidth=2, capsize=5,
                   label='稳定准确率', color='blue')
        ax2.plot(values, deltas, marker='s', linewidth=2,
                label='相对基准变化', color='red', linestyle='--')
        
        ax.axhline(y=baseline_mean, color='green', linestyle=':', 
                  linewidth=2, alpha=0.5, label='基准值')
        
        ax.set_xlabel(hparam_name, fontsize=12)
        ax.set_ylabel('稳定准确率', fontsize=12, color='blue')
        ax2.set_ylabel('相对基准变化', fontsize=12, color='red')
        ax.set_title(f'{hparam_name} 敏感性分析', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='best')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sensitivity_curves.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 敏感性曲线已保存: {output_path}")
    plt.close()


def generate_markdown_report(results, baseline_config, baseline_mean, baseline_std, output_dir):
    """生成Markdown报告"""
    import time
    
    report_path = os.path.join(output_dir, 'sensitivity_report.md')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 超参数敏感性分析报告\n\n")
        f.write(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## 基准配置\n\n")
        for key, value in baseline_config.items():
            f.write(f"- **{key}**: {value}\n")
        f.write("\n")
        
        f.write("### 基准性能\n\n")
        f.write(f"- **稳定准确率**: {baseline_mean:.4f} ± {baseline_std:.4f}\n\n")
        
        f.write("## 超参数敏感性分析\n\n")
        
        for hparam_name, hparam_results in results.items():
            f.write(f"### {hparam_name}\n\n")
            f.write("| 值 | 稳定准确率 | 标准差 | 相对基准变化 | p值 | 显著性 |\n")
            f.write("|---|-----------|--------|-------------|-----|--------|\n")
            
            for result in sorted(hparam_results, key=lambda x: x['value']):
                value = result['value']
                stable_acc = result['stable_val_acc']
                std = result['stable_std']
                delta = result['delta_stable_acc']
                delta_str = f"{delta:+.4f}" if delta != 0 else "0.0000"
                p_val = result.get('p_value')
                p_str = f"{p_val:.4f}" if p_val is not None else "N/A"
                sig_str = "是 (p<0.05)" if result.get('significant') else "否" if p_val is not None else "N/A"
                
                f.write(f"| {value} | {stable_acc:.4f} | {std:.4f} | {delta_str} | {p_str} | {sig_str} |\n")
            
            f.write("\n")
    
    print(f"[*] Markdown报告已保存: {report_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="从已完成的训练历史文件生成敏感性分析报告",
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
    
    generate_report(history_dir, output_dir)


if __name__ == "__main__":
    main()
