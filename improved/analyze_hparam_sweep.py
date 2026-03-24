"""
超参数敏感性分析结果汇总和可视化
分析不同Patch Size和Encoder Layers对模型性能的影响
"""
import json
import os
import glob
import argparse
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


def load_history(filepath: str) -> Dict:
    """加载训练历史文件"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[!] 无法加载 {filepath}: {e}")
        return {}


def extract_best_metrics(history: Dict) -> Dict[str, float]:
    """从历史记录中提取最佳指标"""
    if not history:
        return {}
    
    metrics = {}
    
    # 处理列表格式的历史记录（train_improved_vit.py生成的格式）
    if isinstance(history, list) and len(history) > 0:
        val_accs = [h.get("val_acc", 0) for h in history if "val_acc" in h]
        val_losses = [h.get("val_loss", float('inf')) for h in history if "val_loss" in h]
        train_accs = [h.get("train_acc", 0) for h in history if "train_acc" in h]
        
        if val_accs:
            metrics["best_val_acc"] = max(val_accs)
            metrics["final_val_acc"] = val_accs[-1]
        if val_losses:
            metrics["best_val_loss"] = min(val_losses)
            metrics["final_val_loss"] = val_losses[-1]
        if train_accs:
            metrics["best_train_acc"] = max(train_accs)
    # 处理字典格式（旧格式兼容）
    elif isinstance(history, dict):
        if "val_acc" in history and history["val_acc"]:
            if isinstance(history["val_acc"], list):
                metrics["best_val_acc"] = max(history["val_acc"])
                metrics["final_val_acc"] = history["val_acc"][-1]
            else:
                metrics["best_val_acc"] = history["val_acc"]
        if "val_loss" in history and history["val_loss"]:
            if isinstance(history["val_loss"], list):
                metrics["best_val_loss"] = min(history["val_loss"])
                metrics["final_val_loss"] = history["val_loss"][-1]
            else:
                metrics["best_val_loss"] = history["val_loss"]
        if "train_acc" in history and history["train_acc"]:
            if isinstance(history["train_acc"], list):
                metrics["best_train_acc"] = max(history["train_acc"])
            else:
                metrics["best_train_acc"] = history["train_acc"]
    
    return metrics


def parse_filename(filename: str) -> Dict:
    """从文件名解析实验配置"""
    # 格式: sweep_exp{A|B|C}_patch{16|32}_L{6|12}_history.json
    config = {}
    basename = os.path.basename(filename)
    
    if "expA" in basename:
        config["experiment"] = "A"
    elif "expB" in basename:
        config["experiment"] = "B"
    elif "expC" in basename:
        config["experiment"] = "C"
    
    if "patch16" in basename:
        config["patch_size"] = 16
    elif "patch32" in basename:
        config["patch_size"] = 32
    
    if "_L6" in basename or "_L6_" in basename:
        config["encoder_layers"] = 6
    elif "_L12" in basename or "_L12_" in basename:
        config["encoder_layers"] = 12
    
    return config


def collect_sweep_results(checkpoint_dir: str) -> Dict:
    """收集所有超参数扫描结果"""
    pattern = os.path.join(checkpoint_dir, "sweep_*_history.json")
    files = glob.glob(pattern)
    
    results = defaultdict(list)
    
    for filepath in files:
        config = parse_filename(filepath)
        history = load_history(filepath)
        metrics = extract_best_metrics(history)
        
        if metrics:
            result = {**config, **metrics}
            results[config.get("experiment", "unknown")].append(result)
    
    return results


def plot_patch_size_sensitivity(results: Dict, output_dir: str):
    """绘制Patch Size敏感性分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 按实验分组
    for exp in ["A", "B", "C"]:
        if exp not in results:
            continue
        
        exp_results = results[exp]
        
        # 按patch_size和encoder_layers分组
        patch16_layers = {}
        patch32_layers = {}
        
        for r in exp_results:
            patch = r.get("patch_size")
            layers = r.get("encoder_layers")
            acc = r.get("best_val_acc", 0)
            
            if patch == 16:
                patch16_layers[layers] = acc
            elif patch == 32:
                patch32_layers[layers] = acc
        
        # 绘制对比图
        if patch16_layers and patch32_layers:
            layers_list = sorted(set(list(patch16_layers.keys()) + list(patch32_layers.keys())))
            acc16 = [patch16_layers.get(l, 0) for l in layers_list]
            acc32 = [patch32_layers.get(l, 0) for l in layers_list]
            
            x = np.arange(len(layers_list))
            width = 0.35
            
            axes[0].bar(x - width/2, acc16, width, label=f'Patch 16x16', alpha=0.8)
            axes[0].bar(x + width/2, acc32, width, label=f'Patch 32x32', alpha=0.8)
            axes[0].set_xlabel('Encoder Layers')
            axes[0].set_ylabel('Best Validation Accuracy')
            axes[0].set_title(f'实验{exp}: Patch Size敏感性分析')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([f'L{l}' for l in layers_list])
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 绘制折线图
            axes[1].plot(layers_list, acc16, marker='o', label=f'实验{exp} - Patch 16x16', linewidth=2)
            axes[1].plot(layers_list, acc32, marker='s', label=f'实验{exp} - Patch 32x32', linewidth=2)
    
    axes[1].set_xlabel('Encoder Layers')
    axes[1].set_ylabel('Best Validation Accuracy')
    axes[1].set_title('Patch Size vs Encoder Layers')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "patch_size_sensitivity.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {output_path}")
    plt.close()


def plot_layer_sensitivity(results: Dict, output_dir: str):
    """绘制Encoder Layers敏感性分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 按实验分组
    for exp in ["A", "B", "C"]:
        if exp not in results:
            continue
        
        exp_results = results[exp]
        
        # 按patch_size和encoder_layers分组
        patch16_data = {}
        patch32_data = {}
        
        for r in exp_results:
            patch = r.get("patch_size")
            layers = r.get("encoder_layers")
            acc = r.get("best_val_acc", 0)
            
            if patch == 16:
                patch16_data[layers] = acc
            elif patch == 32:
                patch32_data[layers] = acc
        
        # 绘制对比图
        if patch16_data:
            layers_list = sorted(patch16_data.keys())
            acc_list = [patch16_data[l] for l in layers_list]
            axes[0].plot(layers_list, acc_list, marker='o', label=f'实验{exp} - Patch 16', linewidth=2)
        
        if patch32_data:
            layers_list = sorted(patch32_data.keys())
            acc_list = [patch32_data[l] for l in layers_list]
            axes[1].plot(layers_list, acc_list, marker='s', label=f'实验{exp} - Patch 32', linewidth=2)
    
    axes[0].set_xlabel('Encoder Layers')
    axes[0].set_ylabel('Best Validation Accuracy')
    axes[0].set_title('Encoder Layers敏感性 (Patch 16x16)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Encoder Layers')
    axes[1].set_ylabel('Best Validation Accuracy')
    axes[1].set_title('Encoder Layers敏感性 (Patch 32x32)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "layer_sensitivity.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 已保存: {output_path}")
    plt.close()


def generate_summary_table(results: Dict, output_dir: str):
    """生成汇总表格（Markdown格式）"""
    output_path = os.path.join(output_dir, "hparam_sweep_summary.md")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# 超参数敏感性分析汇总\n\n")
        
        for exp in ["A", "B", "C"]:
            if exp not in results:
                continue
            
            f.write(f"## 实验{exp}\n\n")
            f.write("| Patch Size | Encoder Layers | Best Val Acc | Best Val Loss |\n")
            f.write("|------------|----------------|--------------|---------------|\n")
            
            exp_results = sorted(results[exp], key=lambda x: (
                x.get("patch_size", 0),
                x.get("encoder_layers", 0)
            ))
            
            for r in exp_results:
                patch = r.get("patch_size", "N/A")
                layers = r.get("encoder_layers", "N/A")
                acc = r.get("best_val_acc", 0)
                loss = r.get("best_val_loss", 0)
                
                f.write(f"| {patch}x{patch} | {layers} | {acc:.4f} | {loss:.4f} |\n")
            
            f.write("\n")
        
        # 添加结论
        f.write("## 分析结论\n\n")
        f.write("### Patch Size影响\n")
        f.write("- **Patch 16x16**: 通常提供更高的空间分辨率，适合细粒度特征提取\n")
        f.write("- **Patch 32x32**: 计算效率更高，但可能丢失细节信息\n\n")
        
        f.write("### Encoder Layers影响\n")
        f.write("- **6层**: 模型更轻量，训练更快，但表达能力有限\n")
        f.write("- **12层**: 标准配置，平衡了性能和效率\n")
        f.write("- **更多层**: 可能带来性能提升，但需要更多计算资源\n\n")
        
        f.write("### 实验对比\n")
        f.write("- **实验A**: 基线模型，用于对比\n")
        f.write("- **实验B**: 加入数据增强，观察增强策略的影响\n")
        f.write("- **实验C**: 局部注意力模块（标准增强）\n")
        f.write("- **实验D**: 最终最佳模型，包含局部注意力模块 + 强数据增强\n")
    
    print(f"[*] 已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="超参数敏感性分析结果汇总")
    parser.add_argument(
        "--checkpoint-dir",
        default="../checkpoints/improved",
        help="检查点目录"
    )
    parser.add_argument(
        "--output-dir",
        default="../checkpoints/improved/hparam_analysis",
        help="输出目录"
    )
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("[*] 收集超参数扫描结果...")
    results = collect_sweep_results(args.checkpoint_dir)
    
    if not results:
        print("[!] 未找到超参数扫描结果文件")
        print(f"[!] 请确保在 {args.checkpoint_dir} 目录下有 sweep_*_history.json 文件")
        return
    
    print(f"[*] 找到 {sum(len(v) for v in results.values())} 个实验结果")
    
    print("[*] 生成可视化图表...")
    plot_patch_size_sensitivity(results, args.output_dir)
    plot_layer_sensitivity(results, args.output_dir)
    
    print("[*] 生成汇总表格...")
    generate_summary_table(results, args.output_dir)
    
    print("\n[*] 超参数敏感性分析完成！")
    print(f"[*] 结果保存在: {args.output_dir}")


if __name__ == "__main__":
    main()


