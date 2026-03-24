"""
统计显著性检验：
- 使用t检验验证不同模型间性能差异的显著性
- 支持多次运行结果的统计分析

用法示例：
python statistical_test.py --results-dir ../checkpoints/improved --metric val_acc --output-dir ../checkpoints/improved/stats
"""
import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt


def load_results(results_dir: str, metric: str = "val_acc") -> Dict[str, List[float]]:
    """从历史文件中加载指定指标"""
    results = {}
    
    for filename in os.listdir(results_dir):
        if not filename.endswith("_history.json"):
            continue
        
        # 提取模型名称
        model_name = filename.replace("_history.json", "")
        
        filepath = os.path.join(results_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                history = json.load(f)
            
            if isinstance(history, list) and len(history) > 0:
                values = [h.get(metric) for h in history if metric in h]
                if values:
                    results[model_name] = values
        except Exception as e:
            print(f"[!] 加载 {filename} 失败: {e}")
    
    return results


def perform_ttest(data1: List[float], data2: List[float]) -> Tuple[float, float]:
    """执行t检验"""
    stat, pvalue = stats.ttest_ind(data1, data2)
    return stat, pvalue


def main():
    parser = argparse.ArgumentParser(description="统计显著性检验")
    parser.add_argument("--results-dir", required=True, help="结果目录（包含*_history.json文件）")
    parser.add_argument("--metric", default="val_acc", choices=["val_acc", "train_acc", "val_loss", "train_loss"], 
                       help="要比较的指标")
    parser.add_argument("--output-dir", default="./stats_out", help="输出目录")
    parser.add_argument("--alpha", type=float, default=0.05, help="显著性水平")
    parser.add_argument("--use-final", action="store_true", help="只使用最终值（否则使用所有epoch的值）")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[*] 加载结果文件...")
    results = load_results(args.results_dir, args.metric)
    
    if len(results) < 2:
        print(f"[!] 需要至少2个模型的结果，当前只有 {len(results)} 个")
        return
    
    print(f"[*] 找到 {len(results)} 个模型:")
    for name, values in results.items():
        if args.use_final:
            print(f"  - {name}: {values[-1]:.4f} (最终值)")
        else:
            print(f"  - {name}: {np.mean(values):.4f} ± {np.std(values):.4f} (n={len(values)})")

    # 提取数据
    model_names = list(results.keys())
    if args.use_final:
        data_dict = {name: [results[name][-1]] for name in model_names}
    else:
        data_dict = results

    # 两两比较
    comparisons = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name1, name2 = model_names[i], model_names[j]
            data1, data2 = data_dict[name1], data_dict[name2]
            
            stat, pvalue = perform_ttest(data1, data2)
            mean1, mean2 = np.mean(data1), np.mean(data2)
            
            is_significant = pvalue < args.alpha
            comparisons.append({
                "model1": name1,
                "model2": name2,
                "mean1": float(mean1),
                "mean2": float(mean2),
                "diff": float(mean1 - mean2),
                "t_statistic": float(stat),
                "p_value": float(pvalue),
                "significant": is_significant,
            })
            
            sig_str = "***" if is_significant else ""
            print(f"\n{name1} vs {name2}:")
            print(f"  均值: {mean1:.4f} vs {mean2:.4f} (差异: {mean1-mean2:.4f})")
            print(f"  t统计量: {stat:.4f}, p值: {pvalue:.6f} {sig_str}")

    # 保存结果
    output_file = os.path.join(args.output_dir, f"ttest_results_{args.metric}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "metric": args.metric,
            "alpha": args.alpha,
            "comparisons": comparisons,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[*] 已保存结果: {output_file}")

    # 可视化（箱线图）
    plt.figure(figsize=(10, 6))
    data_to_plot = [data_dict[name] for name in model_names]
    bp = plt.boxplot(data_to_plot, labels=model_names, patch_artist=True)
    
    # 美化
    import matplotlib.cm as cm
    try:
        colormap = cm.get_cmap('Set3')
    except (AttributeError, ValueError):
        colormap = cm.get_cmap('tab10')
    colors = colormap(np.linspace(0, 1, len(bp["boxes"])))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    
    plt.ylabel(args.metric, fontsize=12)
    plt.title(f"模型性能对比 ({args.metric})", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    
    plot_file = os.path.join(args.output_dir, f"comparison_boxplot_{args.metric}.png")
    plt.savefig(plot_file, dpi=200, bbox_inches="tight")
    print(f"[*] 已保存箱线图: {plot_file}")
    plt.close()


if __name__ == "__main__":
    main()

