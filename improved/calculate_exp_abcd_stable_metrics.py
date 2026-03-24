"""
计算实验A/B/C/D的稳定准确率指标
"""
import json
import os
import sys
import numpy as np
from typing import Dict

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def calculate_stable_metrics(history: list) -> Dict:
    """计算稳定指标"""
    if not history:
        return {}
    
    epochs = [h['epoch'] for h in history]
    val_accs = [h['val_acc'] for h in history]
    
    # 最佳准确率
    best_val_acc = max(val_accs)
    best_epoch = epochs[val_accs.index(best_val_acc)]
    
    # 最终准确率
    final_val_acc = val_accs[-1]
    
    # 最后30% epoch的平均准确率
    tail_start_30 = int(len(val_accs) * 0.7)
    tail_vals_30 = val_accs[tail_start_30:] if tail_start_30 < len(val_accs) else val_accs[-1:]
    stable_mean_30 = float(np.mean(tail_vals_30)) if tail_vals_30 else best_val_acc
    stable_std_30 = float(np.std(tail_vals_30)) if tail_vals_30 else 0.0
    
    return {
        'total_epochs': len(epochs),
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'final_val_acc': final_val_acc,
        'stable_mean_last30pct': stable_mean_30,
        'stable_std_last30pct': stable_std_30,
    }


def main():
    """主函数"""
    print("=" * 80)
    print("计算实验A/B/C/D的稳定准确率")
    print("=" * 80)
    
    results = {}
    checkpoint_dir = "../checkpoints/improved"
    
    # 实验A
    expA_file = os.path.join(checkpoint_dir, "vit_b16_expA_history.json")
    if os.path.exists(expA_file):
        with open(expA_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        results['实验A'] = calculate_stable_metrics(history)
        # 读取metrics
        metrics_file = os.path.join(checkpoint_dir, "vit_b16_expA_metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            results['实验A']['f1_score'] = metrics.get('f1_score', 0.0)
        print(f"[√] 实验A: {results['实验A']['total_epochs']} epochs")
    else:
        print(f"[!] 实验A历史文件不存在")
    
    # 实验B
    expB_file = os.path.join(checkpoint_dir, "vit_b16_expB_history.json")
    if os.path.exists(expB_file):
        with open(expB_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        results['实验B'] = calculate_stable_metrics(history)
        # 读取metrics
        metrics_file = os.path.join(checkpoint_dir, "vit_b16_expB_metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            results['实验B']['f1_score'] = metrics.get('f1_score', 0.0)
        print(f"[√] 实验B: {results['实验B']['total_epochs']} epochs")
    else:
        print(f"[!] 实验B历史文件不存在")
    
    # 实验C
    expC_file = os.path.join(checkpoint_dir, "local_global_vit_expC_history.json")
    if os.path.exists(expC_file):
        with open(expC_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        results['实验C'] = calculate_stable_metrics(history)
        # 读取metrics
        metrics_file = os.path.join(checkpoint_dir, "local_global_vit_expC_metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            results['实验C']['f1_score'] = metrics.get('f1_score', 0.0)
        print(f"[√] 实验C: {results['实验C']['total_epochs']} epochs")
    else:
        print(f"[!] 实验C历史文件不存在")
    
    # 实验D
    expD_file = os.path.join(checkpoint_dir, "local_global_vit_expD_history.json")
    if os.path.exists(expD_file):
        with open(expD_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        results['实验D'] = calculate_stable_metrics(history)
        # 读取metrics
        metrics_file = os.path.join(checkpoint_dir, "local_global_vit_expD_metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            results['实验D']['f1_score'] = metrics.get('f1_score', 0.0)
        print(f"[√] 实验D: {results['实验D']['total_epochs']} epochs")
    else:
        print(f"[!] 实验D历史文件不存在")
    
    # 保存结果
    output_file = "../checkpoints/improved/exp_abcd_stable_metrics.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[*] 结果已保存: {output_file}")
    
    # 打印对比表格
    print("\n" + "=" * 80)
    print("实验A/B/C/D对比（按稳定准确率排序）")
    print("=" * 80)
    print(f"{'实验':<10} {'总Epochs':<10} {'最佳准确率':<15} {'稳定准确率(30%)':<20} {'稳定标准差':<15} {'最终准确率':<15} {'F1分数':<10}")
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
        final_acc = metrics.get('final_val_acc', 0) * 100
        f1_score = metrics.get('f1_score', 0) * 100 if metrics.get('f1_score') else 0
        
        print(f"{exp_name:<10} {metrics.get('total_epochs', 0):<10} "
              f"{best_acc:>6.2f}%      {stable_mean_30:>6.2f}%          "
              f"{stable_std_30:>6.3f}%      {final_acc:>6.2f}%      "
              f"{f1_score:>6.2f}%")
    
    print("=" * 80)
    
    # 生成推荐
    if sorted_results:
        best_exp = sorted_results[0]
        print(f"\n[*] 基于稳定准确率，最优实验：{best_exp[0]}")
        print(f"    - 稳定准确率: {best_exp[1].get('stable_mean_last30pct', 0)*100:.2f}%")
        print(f"    - 最佳准确率: {best_exp[1].get('best_val_acc', 0)*100:.2f}%")


if __name__ == "__main__":
    main()
