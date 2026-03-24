"""
计算所有消融实验的稳定准确率指标
包括：最佳准确率、稳定平均准确率、稳定标准差等
"""
import json
import os
import sys
from typing import Dict, List, Tuple
import numpy as np

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def calculate_stable_metrics(history: List[Dict]) -> Dict:
    """
    计算稳定指标
    
    Args:
        history: 训练历史记录列表
    Returns:
        包含各种指标的字典
    """
    if not history:
        return {}
    
    epochs = [h['epoch'] for h in history]
    val_accs = [h['val_acc'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    
    # 1. 最佳准确率（单点最高）
    best_val_acc = max(val_accs)
    best_epoch = epochs[val_accs.index(best_val_acc)]
    
    # 2. 最终准确率
    final_val_acc = val_accs[-1]
    
    # 3. 最佳点附近窗口平均（平滑单点抖动）
    # 窗口半径=2，总共最多5个点
    best_idx = val_accs.index(best_val_acc)
    window_k = 2
    start_idx = max(0, best_idx - window_k)
    end_idx = min(len(val_accs), best_idx + window_k + 1)
    best_window_vals = val_accs[start_idx:end_idx]
    best_window_mean = float(np.mean(best_window_vals)) if best_window_vals else best_val_acc
    
    # 4. 最后20% epoch的平均准确率（收敛稳定期）
    tail_start_20 = int(len(val_accs) * 0.8)
    tail_vals_20 = val_accs[tail_start_20:] if tail_start_20 < len(val_accs) else val_accs[-1:]
    stable_mean_20 = float(np.mean(tail_vals_20)) if tail_vals_20 else best_val_acc
    stable_std_20 = float(np.std(tail_vals_20)) if tail_vals_20 else 0.0
    
    # 5. 最后30% epoch的平均准确率（更保守的收敛期）
    tail_start_30 = int(len(val_accs) * 0.7)
    tail_vals_30 = val_accs[tail_start_30:] if tail_start_30 < len(val_accs) else val_accs[-1:]
    stable_mean_30 = float(np.mean(tail_vals_30)) if tail_vals_30 else best_val_acc
    stable_std_30 = float(np.std(tail_vals_30)) if tail_vals_30 else 0.0
    
    # 6. 最后10个epoch的平均（如果训练足够长）
    if len(val_accs) >= 10:
        last_10_vals = val_accs[-10:]
        stable_mean_last10 = float(np.mean(last_10_vals))
        stable_std_last10 = float(np.std(last_10_vals))
    else:
        stable_mean_last10 = final_val_acc
        stable_std_last10 = 0.0
    
    # 7. 计算稳定性系数（值越大越好）
    # 综合考虑准确率和稳定性：stable_mean / (1 + stable_std * 10)
    stability_coef_20 = stable_mean_20 / (1.0 + stable_std_20 * 10) if stable_std_20 > 0 else stable_mean_20
    stability_coef_30 = stable_mean_30 / (1.0 + stable_std_30 * 10) if stable_std_30 > 0 else stable_mean_30
    
    return {
        'total_epochs': len(epochs),
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'final_val_acc': final_val_acc,
        'best_window_mean': best_window_mean,  # 最佳点附近窗口平均
        'stable_mean_last20pct': stable_mean_20,  # 最后20%平均
        'stable_std_last20pct': stable_std_20,
        'stable_mean_last30pct': stable_mean_30,  # 最后30%平均
        'stable_std_last30pct': stable_std_30,
        'stable_mean_last10': stable_mean_last10,  # 最后10个epoch平均
        'stable_std_last10': stable_std_last10,
        'stability_coef_20': stability_coef_20,
        'stability_coef_30': stability_coef_30,
        'best_val_loss': min(val_losses),
        'final_val_loss': val_losses[-1],
    }


def analyze_all_ablation_experiments(ablation_dir: str = "../checkpoints/improved/ablation") -> Dict[str, Dict]:
    """
    分析所有消融实验
    
    Args:
        ablation_dir: 消融实验目录
    Returns:
        实验结果字典 {实验名称: 指标字典}
    """
    results = {}
    
    if not os.path.exists(ablation_dir):
        print(f"[!] 消融实验目录不存在: {ablation_dir}")
        return results
    
    # 遍历所有消融实验目录
    for exp_name in os.listdir(ablation_dir):
        exp_path = os.path.join(ablation_dir, exp_name)
        if not os.path.isdir(exp_path):
            continue
        
        # 查找历史文件
        history_file = os.path.join(exp_path, "local_global_vit_expD_history.json")
        if not os.path.exists(history_file):
            # 尝试其他可能的文件名
            history_files = [f for f in os.listdir(exp_path) if f.endswith("_history.json")]
            if history_files:
                history_file = os.path.join(exp_path, history_files[0])
            else:
                print(f"[!] {exp_name}: 未找到历史文件")
                continue
        
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            if not history:
                print(f"[!] {exp_name}: 历史文件为空")
                continue
            
            # 计算指标
            metrics = calculate_stable_metrics(history)
            
            # 读取metrics.json（如果存在）
            metrics_file = os.path.join(exp_path, "local_global_vit_expD_metrics.json")
            if os.path.exists(metrics_file):
                try:
                    with open(metrics_file, 'r', encoding='utf-8') as f:
                        file_metrics = json.load(f)
                    metrics['f1_score'] = file_metrics.get('f1_score', 0.0)
                    metrics['auc'] = file_metrics.get('auc', 0.0)
                except:
                    pass
            
            results[exp_name] = metrics
            print(f"[√] {exp_name}: 已分析 ({metrics['total_epochs']} epochs)")
            
        except Exception as e:
            print(f"[!] {exp_name}: 分析失败 - {e}")
    
    return results


def generate_comparison_table(results: Dict[str, Dict]) -> str:
    """
    生成对比表格
    
    Args:
        results: 实验结果字典
    Returns:
        Markdown格式的表格字符串
    """
    # 按稳定准确率（最后30%）排序
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    table_lines = [
        "## 消融实验结果对比（包含稳定准确率）",
        "",
        "| 实验名称 | 总Epochs | 最佳准确率 | 最佳Epoch | 稳定准确率(最后30%) | 稳定标准差 | 稳定性系数 | 最终准确率 | F1分数 |",
        "|---------|---------|-----------|----------|-------------------|-----------|-----------|----------|--------|"
    ]
    
    for exp_name, metrics in sorted_results:
        best_acc = metrics.get('best_val_acc', 0) * 100
        best_epoch = metrics.get('best_epoch', 0)
        stable_mean_30 = metrics.get('stable_mean_last30pct', 0) * 100
        stable_std_30 = metrics.get('stable_std_last30pct', 0) * 100
        stability_coef = metrics.get('stability_coef_30', 0)
        final_acc = metrics.get('final_val_acc', 0) * 100
        f1_score = metrics.get('f1_score', 0) * 100 if metrics.get('f1_score') else 0
        
        table_lines.append(
            f"| {exp_name:<20} | {metrics.get('total_epochs', 0):<8} | "
            f"{best_acc:>6.2f}% | {best_epoch:>8} | "
            f"{stable_mean_30:>6.2f}% | {stable_std_30:>6.3f}% | "
            f"{stability_coef:>6.4f} | {final_acc:>6.2f}% | "
            f"{f1_score:>6.2f}% |"
        )
    
    return "\n".join(table_lines)


def generate_detailed_comparison(results: Dict[str, Dict]) -> str:
    """
    生成详细对比报告
    
    Args:
        results: 实验结果字典
    Returns:
        Markdown格式的详细报告
    """
    lines = [
        "# 消融实验详细对比报告（稳定准确率分析）",
        "",
        "## 1. 指标说明",
        "",
        "- **最佳准确率（Best Val Acc）**: 训练过程中验证集准确率的最高点",
        "- **稳定准确率（Stable Mean Last 30%）**: 最后30% epoch的平均准确率，反映收敛后的稳定性能",
        "- **稳定标准差（Stable Std）**: 稳定期的标准差，越小表示越稳定",
        "- **稳定性系数（Stability Coefficient）**: 综合考虑准确率和稳定性，值越大越好",
        "- **最佳窗口平均（Best Window Mean）**: 最佳点附近5个epoch的平均值，平滑单点抖动",
        "",
        "## 2. 完整对比表格",
        ""
    ]
    
    # 添加对比表格
    lines.append(generate_comparison_table(results))
    lines.append("")
    
    # 添加详细分析
    lines.extend([
        "## 3. 详细分析",
        ""
    ])
    
    # 按稳定准确率排序
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    baseline_stable = None
    if 'baseline_full' in results:
        baseline_stable = results['baseline_full'].get('stable_mean_last30pct', 0)
    
    for exp_name, metrics in sorted_results:
        best_acc = metrics.get('best_val_acc', 0) * 100
        stable_mean_30 = metrics.get('stable_mean_last30pct', 0) * 100
        stable_mean_20 = metrics.get('stable_mean_last20pct', 0) * 100
        stable_mean_last10 = metrics.get('stable_mean_last10', 0) * 100
        best_window = metrics.get('best_window_mean', 0) * 100
        stable_std_30 = metrics.get('stable_std_last30pct', 0) * 100
        stability_coef = metrics.get('stability_coef_30', 0)
        
        lines.append(f"### {exp_name}")
        lines.append("")
        lines.append(f"- **最佳准确率**: {best_acc:.2f}%")
        lines.append(f"- **稳定准确率（最后30%）**: {stable_mean_30:.2f}%")
        lines.append(f"- **稳定准确率（最后20%）**: {stable_mean_20:.2f}%")
        lines.append(f"- **稳定准确率（最后10个epoch）**: {stable_mean_last10:.2f}%")
        lines.append(f"- **最佳窗口平均**: {best_window:.2f}%")
        lines.append(f"- **稳定标准差**: {stable_std_30:.3f}%")
        lines.append(f"- **稳定性系数**: {stability_coef:.4f}")
        
        if baseline_stable and exp_name != 'baseline_full':
            diff = (stable_mean_30 - baseline_stable * 100)
            symbol = "+" if diff > 0 else ""
            lines.append(f"- **相对baseline_full**: {symbol}{diff:.2f}%")
        
        lines.append("")
    
    # 添加总结
    lines.extend([
        "## 4. 总结",
        "",
        "### 基于稳定准确率的排名（最后30%平均）",
        ""
    ])
    
    for i, (exp_name, metrics) in enumerate(sorted_results[:5], 1):
        stable_mean_30 = metrics.get('stable_mean_last30pct', 0) * 100
        lines.append(f"{i}. **{exp_name}**: {stable_mean_30:.2f}%")
    
    lines.append("")
    lines.append("### 关键发现")
    lines.append("")
    
    if baseline_stable:
        baseline_stable_pct = baseline_stable * 100
        lines.append(f"- **baseline_full（实验D完整配置）稳定准确率**: {baseline_stable_pct:.2f}%")
        
        # 找出比baseline更好的实验
        better_exps = [
            (name, metrics.get('stable_mean_last30pct', 0) * 100)
            for name, metrics in results.items()
            if name != 'baseline_full' and metrics.get('stable_mean_last30pct', 0) > baseline_stable
        ]
        
        if better_exps:
            lines.append(f"- **稳定准确率超过baseline的实验**:")
            for name, acc in sorted(better_exps, key=lambda x: x[1], reverse=True):
                diff = acc - baseline_stable_pct
                lines.append(f"  - {name}: {acc:.2f}% (+{diff:.2f}%)")
        else:
            lines.append("- **所有消融实验的稳定准确率都不如baseline_full**")
    
    return "\n".join(lines)


def main():
    """主函数"""
    print("=" * 80)
    print("计算消融实验稳定准确率指标")
    print("=" * 80)
    
    # 分析所有消融实验
    results = analyze_all_ablation_experiments()
    
    if not results:
        print("[!] 未找到任何消融实验结果")
        return
    
    print(f"\n[*] 共分析了 {len(results)} 个消融实验")
    
    # 保存结果到JSON
    output_json = "../checkpoints/improved/ablation/ablation_stable_metrics.json"
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[*] 结果已保存到: {output_json}")
    
    # 生成详细报告
    report = generate_detailed_comparison(results)
    output_md = "../checkpoints/improved/ablation/ablation_stable_comparison.md"
    with open(output_md, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"[*] 详细报告已保存到: {output_md}")
    
    # 打印简要对比
    print("\n" + "=" * 80)
    print("简要对比（按稳定准确率排序，最后30%平均）")
    print("=" * 80)
    print(f"{'实验名称':<25} {'最佳准确率':<12} {'稳定准确率(30%)':<18} {'稳定标准差':<12} {'稳定性系数':<12}")
    print("-" * 80)
    
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].get('stable_mean_last30pct', 0),
        reverse=True
    )
    
    for exp_name, metrics in sorted_results:
        best_acc = metrics.get('best_val_acc', 0) * 100
        stable_mean_30 = metrics.get('stable_mean_last30pct', 0) * 100
        stable_std_30 = metrics.get('stable_std_last30pct', 0) * 100
        stability_coef = metrics.get('stability_coef_30', 0)
        
        print(f"{exp_name:<25} {best_acc:>6.2f}%      {stable_mean_30:>6.2f}%          {stable_std_30:>6.3f}%      {stability_coef:>6.4f}")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
