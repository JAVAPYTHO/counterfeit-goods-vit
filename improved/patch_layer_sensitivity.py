"""
Patch Size 和 Transformer 层数敏感性分析

分析以下超参数的敏感性：
1. Patch Size: 8x8, 16x16, 32x32
2. Transformer 层数 (Encoder Layers): 6, 9, 12, 15

基于最终最优配置（实验D优化版）：
- LocalGlobalViT架构
- Mixup + CutMix
- 标签平滑 (0.1)
- 移除强数据增强
- 移除对比损失
- 学习率 1e-4
- keep_ratio 0.1
"""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class PatchLayerSensitivityAnalysis:
    """Patch Size 和 Transformer 层数敏感性分析"""
    
    def __init__(self,
                 data_root: str = "../假冒",
                 train_dir: str = "train",
                 val_dir: str = "test",
                 epochs: int = 150,  # 充分训练轮数（根据最终最优配置经验，需要150+ epochs）
                 n_runs: int = 3,  # 每个配置运行次数（3次取平均以获得稳定结果）
                 output_dir: str = "../checkpoints/improved/patch_layer_sensitivity"):
        self.data_root = data_root
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.epochs = epochs
        self.n_runs = n_runs
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 超参数范围
        self.patch_sizes = [8, 16, 32]
        self.encoder_layers = [6, 9, 12, 15]
        
        # 基准配置（最优配置）
        self.baseline_config = {
            "experiment": "D",
            "patch_size": 16,  # 基准patch size
            "encoder_layers": 12,  # 基准层数
            "lr": 1e-4,
            "keep_ratio": 0.1,
            "label_smoothing": 0.1,
            "mixup_alpha": 0.8,
            "cutmix_alpha": 1.0,
            "weight_decay": 1e-4,
            "no_strong_aug": True,
            "use_contrastive_loss": False,
        }
        
        # 结果存储
        self.results = defaultdict(lambda: defaultdict(list))  # {patch_size: {layers: [results]}}
        self.baseline_result = None
        
        # 模型复杂度估算
        self.complexity_metrics = {}
    
    def estimate_model_complexity(self, patch_size: int, encoder_layers: int) -> Dict[str, float]:
        """估算模型复杂度（参数量、FLOPs、内存）"""
        image_size = 224
        
        # 计算patch数量
        num_patches = (image_size // patch_size) ** 2
        
        # ViT-Base参数量估算
        # Embedding: ~1M
        # 每层Transformer: ~7M (Attention + FFN)
        # Head: ~0.1M
        embedding_params = 1e6
        params_per_layer = 7e6
        head_params = 0.1e6
        
        total_params = embedding_params + encoder_layers * params_per_layer + head_params
        
        # FLOPs估算
        # 每个token的attention: O(d^2), d=768
        # 每个token的FFN: O(4d^2)
        d = 768
        attention_flops_per_token = d * d * 2  # QK^T + softmax
        ffn_flops_per_token = d * 4 * d * 2  # 两个线性层
        flops_per_layer_per_token = attention_flops_per_token + ffn_flops_per_token
        
        # 总FLOPs = num_patches * layers * flops_per_layer_per_token
        total_flops = num_patches * encoder_layers * flops_per_layer_per_token
        
        # 内存估算（简化，假设batch_size=1）
        # Embedding: num_patches * d * 4 bytes (float32)
        # 每层: num_patches * d * 4 bytes * 2 (attention + FFN)
        embedding_memory = num_patches * d * 4 / (1024**2)  # MB
        memory_per_layer = num_patches * d * 4 * 2 / (1024**2)  # MB
        total_memory = embedding_memory + encoder_layers * memory_per_layer
        
        return {
            "params_M": total_params / 1e6,  # Million
            "flops_G": total_flops / 1e9,  # GFLOPs
            "memory_MB": total_memory,  # MB
            "num_patches": num_patches,
        }
    
    def run_single_config(self, patch_size: int, encoder_layers: int, run_id: int = 0) -> Optional[Dict]:
        """运行单个配置的训练"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        train_script = os.path.join(script_dir, "train_improved_vit.py")
        
        # 创建配置（基于基准配置）
        config = self.baseline_config.copy()
        config["patch_size"] = patch_size
        config["encoder_layers"] = encoder_layers
        
        # 构建训练命令
        cmd = [
            sys.executable,
            train_script,
            "--data-root", self.data_root,
            "--train-dir", self.train_dir,
            "--val-dir", self.val_dir,
            "--experiment", config["experiment"],
            "--patch-size", str(patch_size),
            "--encoder-layers", str(encoder_layers),
            "--lr", str(config["lr"]),
            "--keep-ratio", str(config["keep_ratio"]),
            "--label-smoothing", str(config["label_smoothing"]),
            "--mixup-alpha", str(config["mixup_alpha"]),
            "--cutmix-alpha", str(config["cutmix_alpha"]),
            "--weight-decay", str(config["weight_decay"]),
            "--epochs", str(self.epochs),
            "--warmup-epochs", "10",  # Warmup epochs
            "--pretrained",
            "--use-amp",
            "--metrics",
            "--early-stop",  # 启用早停
            "--early-stop-patience", "40",  # patience=40，确保充分收敛
            "--early-stop-min-delta", "0.0001",  # 更小的min_delta，检测微小改进
            "--save-dir", self.output_dir,
            "--seed", str(42 + run_id),
        ]
        
        if config.get("no_strong_aug", False):
            cmd.append("--no-strong-aug")
        
        # 创建历史文件
        config_name = f"patch{patch_size}_L{encoder_layers}"
        history_file = os.path.join(
            self.output_dir,
            f"sensitivity_{config_name}_run{run_id}_history.json"
        )
        cmd.extend(["--log-file", history_file])
        
        print(f"  [运行 {run_id+1}/{self.n_runs}] Patch {patch_size}x{patch_size}, {encoder_layers}层")
        
        start_time = time.time()
        try:
            result = subprocess.run(
                cmd,
                check=True,
                cwd=script_dir,
                capture_output=True,
                text=True,
                timeout=3600 * 3  # 3小时超时
            )
            elapsed_time = time.time() - start_time
            
            # 读取结果
            if os.path.exists(history_file):
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                
                if isinstance(history, list) and len(history) > 0:
                    val_accs = [h.get("val_acc", 0) for h in history if "val_acc" in h]
                    val_losses = [h.get("val_loss", float('inf')) for h in history if "val_loss" in h]
                    
                    # 计算稳定准确率（最后30%平均）
                    tail_start = int(len(val_accs) * 0.7)
                    tail_accs = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs
                    stable_acc = float(np.mean(tail_accs)) if tail_accs else max(val_accs) if val_accs else 0
                    stable_std = float(np.std(tail_accs)) if tail_accs else 0.0
                    
                    # 估算复杂度
                    complexity = self.estimate_model_complexity(patch_size, encoder_layers)
                    
                    # 清理生成的.pth模型文件（敏感性分析只需要历史记录和指标，不需要模型权重）
                    # 这样可以节省大量存储空间（每个.pth文件约1-2GB）
                    import glob
                    pth_files = glob.glob(os.path.join(self.output_dir, "*.pth"))
                    for pth_file in pth_files:
                        try:
                            os.remove(pth_file)
                            print(f"  [清理] 已删除模型文件: {os.path.basename(pth_file)}")
                        except Exception as e:
                            print(f"  [警告] 无法删除模型文件 {pth_file}: {e}")
                    
                    return {
                        "success": True,
                        "patch_size": patch_size,
                        "encoder_layers": encoder_layers,
                        "best_val_acc": max(val_accs) if val_accs else 0,
                        "stable_val_acc": stable_acc,
                        "stable_std": stable_std,
                        "final_val_acc": val_accs[-1] if val_accs else 0,
                        "best_val_loss": min(val_losses) if val_losses else float('inf'),
                        "training_time": elapsed_time,
                        "epochs_trained": len(history),
                        "complexity": complexity,
                    }
            
            return {"success": False, "error": "No history file"}
            
        except subprocess.TimeoutExpired:
            elapsed_time = time.time() - start_time
            return {
                "success": False,
                "error": "Timeout",
                "training_time": elapsed_time,
            }
        except subprocess.CalledProcessError as e:
            elapsed_time = time.time() - start_time
            return {
                "success": False,
                "error": f"Exit code {e.returncode}",
                "training_time": elapsed_time,
            }
    
    def run_baseline(self):
        """运行基准配置"""
        print("=" * 80)
        print("运行基准配置（Patch 16x16, 12层）")
        print("=" * 80)
        
        baseline_results = []
        for run_id in range(self.n_runs):
            result = self.run_single_config(
                self.baseline_config["patch_size"],
                self.baseline_config["encoder_layers"],
                run_id
            )
            baseline_results.append(result)
        
        successful_runs = [r for r in baseline_results if r and r.get("success", False)]
        if successful_runs:
            self.baseline_result = {
                "best_val_acc": np.mean([r["best_val_acc"] for r in successful_runs]),
                "stable_val_acc": np.mean([r["stable_val_acc"] for r in successful_runs]),
                "stable_std": np.mean([r["stable_std"] for r in successful_runs]),
            }
            print(f"\n基准配置结果:")
            print(f"  稳定准确率: {self.baseline_result['stable_val_acc']:.4f} ± {self.baseline_result['stable_std']:.4f}")
            print(f"  最佳准确率: {self.baseline_result['best_val_acc']:.4f}")
        else:
            print("[!] 基准配置运行失败")
    
    def run_full_analysis(self):
        """运行完整的敏感性分析"""
        print("=" * 80)
        print("Patch Size 和 Transformer 层数敏感性分析")
        print("=" * 80)
        print(f"\n分析配置:")
        print(f"  - Patch Sizes: {self.patch_sizes}")
        print(f"  - Encoder Layers: {self.encoder_layers}")
        print(f"  - 每个配置运行次数: {self.n_runs}")
        print(f"  - 训练轮数: {self.epochs}")
        print(f"  - 总配置数: {len(self.patch_sizes) * len(self.encoder_layers)}")
        print(f"  - 总运行次数: {len(self.patch_sizes) * len(self.encoder_layers) * self.n_runs}")
        print("=" * 80)
        
        # 先运行基准配置
        self.run_baseline()
        
        # 分析所有配置
        total_configs = len(self.patch_sizes) * len(self.encoder_layers)
        current_config = 0
        
        for patch_size in self.patch_sizes:
            for encoder_layers in self.encoder_layers:
                current_config += 1
                
                # 跳过基准配置（已经运行过）
                if (patch_size == self.baseline_config["patch_size"] and
                    encoder_layers == self.baseline_config["encoder_layers"]):
                    continue
                
                print(f"\n[{current_config}/{total_configs}] "
                      f"Patch {patch_size}x{patch_size}, {encoder_layers}层")
                print("-" * 80)
                
                # 估算复杂度
                complexity = self.estimate_model_complexity(patch_size, encoder_layers)
                self.complexity_metrics[f"patch{patch_size}_L{encoder_layers}"] = complexity
                
                # 运行多次取平均
                run_results = []
                for run_id in range(self.n_runs):
                    result = self.run_single_config(patch_size, encoder_layers, run_id)
                    if result:
                        run_results.append(result)
                
                # 计算统计量
                successful_runs = [r for r in run_results if r.get("success", False)]
                if successful_runs:
                    metrics = {
                        "patch_size": patch_size,
                        "encoder_layers": encoder_layers,
                        "stable_val_acc": np.mean([r["stable_val_acc"] for r in successful_runs]),
                        "stable_std": np.mean([r["stable_std"] for r in successful_runs]),
                        "best_val_acc": np.mean([r["best_val_acc"] for r in successful_runs]),
                        "best_val_loss": np.mean([r["best_val_loss"] for r in successful_runs]),
                        "training_time": np.mean([r["training_time"] for r in successful_runs]),
                        "complexity": complexity,
                        "n_runs": len(successful_runs),
                    }
                    
                    # 计算相对基准的变化
                    if self.baseline_result:
                        metrics["delta_stable_acc"] = metrics["stable_val_acc"] - self.baseline_result["stable_val_acc"]
                        metrics["delta_best_acc"] = metrics["best_val_acc"] - self.baseline_result["best_val_acc"]
                    
                    self.results[patch_size][encoder_layers] = metrics
                    
                    print(f"  稳定准确率: {metrics['stable_val_acc']:.4f} "
                          f"(Δ={metrics.get('delta_stable_acc', 0):+.4f})")
                    print(f"  参数量: {complexity['params_M']:.1f}M, "
                          f"FLOPs: {complexity['flops_G']:.1f}G")
                else:
                    print(f"  运行失败")
        
        # 保存结果
        self.save_results()
        
        # 生成分析和可视化
        self.generate_analysis()
    
    def save_results(self):
        """保存结果到JSON文件"""
        results_to_save = {
            "baseline_config": self.baseline_config,
            "baseline_result": self.baseline_result,
            "patch_sizes": self.patch_sizes,
            "encoder_layers": self.encoder_layers,
            "results": {
                str(patch): {
                    str(layers): metrics
                    for layers, metrics in configs.items()
                }
                for patch, configs in self.results.items()
            },
            "complexity_metrics": self.complexity_metrics,
        }
        
        results_file = os.path.join(self.output_dir, "patch_layer_sensitivity_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, ensure_ascii=False, indent=2)
        print(f"\n[*] 结果已保存: {results_file}")
    
    def generate_analysis(self):
        """生成分析和可视化"""
        print("\n" + "=" * 80)
        print("生成敏感性分析报告和可视化")
        print("=" * 80)
        
        # 1. 生成汇总表格
        self.generate_summary_table()
        
        # 2. 绘制热力图
        self.plot_heatmaps()
        
        # 3. 绘制敏感性曲线
        self.plot_sensitivity_curves()
        
        # 4. 绘制效率权衡图
        self.plot_efficiency_tradeoff()
        
        # 5. 生成Markdown报告
        self.generate_markdown_report()
        
        print("\n[*] 分析完成！结果保存在:", self.output_dir)
    
    def generate_summary_table(self):
        """生成汇总表格"""
        rows = []
        
        for patch_size in self.patch_sizes:
            for encoder_layers in self.encoder_layers:
                if encoder_layers in self.results[patch_size]:
                    metrics = self.results[patch_size][encoder_layers]
                    complexity = metrics.get("complexity", {})
                    
                    rows.append({
                        "Patch_Size": patch_size,
                        "Encoder_Layers": encoder_layers,
                        "Stable_Val_Acc": metrics["stable_val_acc"],
                        "Stable_Std": metrics["stable_std"],
                        "Best_Val_Acc": metrics["best_val_acc"],
                        "Delta_Stable_Acc": metrics.get("delta_stable_acc", 0),
                        "Params_M": complexity.get("params_M", 0),
                        "FLOPs_G": complexity.get("flops_G", 0),
                        "Memory_MB": complexity.get("memory_MB", 0),
                        "Num_Patches": complexity.get("num_patches", 0),
                        "Training_Time": metrics["training_time"],
                    })
        
        # 保存为CSV
        csv_path = os.path.join(self.output_dir, "patch_layer_sensitivity_summary.csv")
        with open(csv_path, 'w', encoding='utf-8-sig') as f:
            if rows:
                # 写入表头
                f.write(",".join(rows[0].keys()) + "\n")
                # 写入数据
                for row in rows:
                    f.write(",".join(str(v) for v in row.values()) + "\n")
        print(f"[*] 汇总表格已保存: {csv_path}")
    
    def plot_heatmaps(self):
        """绘制热力图"""
        # 准备数据
        data = np.zeros((len(self.encoder_layers), len(self.patch_sizes)))
        std_data = np.zeros_like(data)
        
        for i, layers in enumerate(self.encoder_layers):
            for j, patch in enumerate(self.patch_sizes):
                if layers in self.results[patch]:
                    metrics = self.results[patch][layers]
                    data[i, j] = metrics["stable_val_acc"]
                    std_data[i, j] = metrics["stable_std"]
        
        # 绘制热力图
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 均值热力图
        im1 = axes[0].imshow(data, cmap='YlOrRd', aspect='auto')
        axes[0].set_xticks(np.arange(len(self.patch_sizes)))
        axes[0].set_yticks(np.arange(len(self.encoder_layers)))
        axes[0].set_xticklabels([f"{p}x{p}" for p in self.patch_sizes])
        axes[0].set_yticklabels([f"L{l}" for l in self.encoder_layers])
        axes[0].set_xlabel('Patch Size', fontsize=12)
        axes[0].set_ylabel('Encoder Layers', fontsize=12)
        axes[0].set_title('稳定准确率热力图', fontsize=14, fontweight='bold')
        
        # 添加数值标注
        for i in range(len(self.encoder_layers)):
            for j in range(len(self.patch_sizes)):
                text = axes[0].text(j, i, f'{data[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontsize=9)
        
        plt.colorbar(im1, ax=axes[0], label='稳定准确率')
        
        # 标准差热力图
        im2 = axes[1].imshow(std_data, cmap='Blues', aspect='auto')
        axes[1].set_xticks(np.arange(len(self.patch_sizes)))
        axes[1].set_yticks(np.arange(len(self.encoder_layers)))
        axes[1].set_xticklabels([f"{p}x{p}" for p in self.patch_sizes])
        axes[1].set_yticklabels([f"L{l}" for l in self.encoder_layers])
        axes[1].set_xlabel('Patch Size', fontsize=12)
        axes[1].set_ylabel('Encoder Layers', fontsize=12)
        axes[1].set_title('标准差热力图（稳定性）', fontsize=14, fontweight='bold')
        
        # 添加数值标注
        for i in range(len(self.encoder_layers)):
            for j in range(len(self.patch_sizes)):
                text = axes[1].text(j, i, f'{std_data[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontsize=9)
        
        plt.colorbar(im2, ax=axes[1], label='标准差')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "patch_layer_heatmap.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[*] 热力图已保存: {output_path}")
        plt.close()
    
    def plot_sensitivity_curves(self):
        """绘制敏感性曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Patch Size敏感性（不同层数）
        for layers in self.encoder_layers:
            patch_accs = []
            patch_stds = []
            for patch in self.patch_sizes:
                if layers in self.results[patch]:
                    metrics = self.results[patch][layers]
                    patch_accs.append(metrics["stable_val_acc"])
                    patch_stds.append(metrics["stable_std"])
                else:
                    patch_accs.append(0)
                    patch_stds.append(0)
            
            axes[0].errorbar(self.patch_sizes, patch_accs, yerr=patch_stds,
                           marker='o', label=f'L{layers}', linewidth=2, capsize=5)
        
        axes[0].set_xlabel('Patch Size', fontsize=12)
        axes[0].set_ylabel('稳定准确率', fontsize=12)
        axes[0].set_title('Patch Size 敏感性（不同层数）', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 层数敏感性（不同Patch Size）
        for patch in self.patch_sizes:
            layer_accs = []
            layer_stds = []
            for layers in self.encoder_layers:
                if layers in self.results[patch]:
                    metrics = self.results[patch][layers]
                    layer_accs.append(metrics["stable_val_acc"])
                    layer_stds.append(metrics["stable_std"])
                else:
                    layer_accs.append(0)
                    layer_stds.append(0)
            
            axes[1].errorbar(self.encoder_layers, layer_accs, yerr=layer_stds,
                           marker='s', label=f'P{patch}', linewidth=2, capsize=5)
        
        axes[1].set_xlabel('Encoder Layers', fontsize=12)
        axes[1].set_ylabel('稳定准确率', fontsize=12)
        axes[1].set_title('Transformer 层数敏感性（不同Patch Size）', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "patch_layer_sensitivity_curves.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[*] 敏感性曲线已保存: {output_path}")
        plt.close()
    
    def plot_efficiency_tradeoff(self):
        """绘制效率-性能权衡图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for patch_size in self.patch_sizes:
            for encoder_layers in self.encoder_layers:
                if encoder_layers in self.results[patch_size]:
                    metrics = self.results[patch_size][encoder_layers]
                    complexity = metrics.get("complexity", {})
                    
                    flops = complexity.get("flops_G", 0)
                    params = complexity.get("params_M", 0)
                    stable_acc = metrics["stable_val_acc"]
                    
                    ax.scatter(flops, stable_acc, s=params*2, 
                             label=f'P{patch_size}L{layers}', alpha=0.6)
        
        ax.set_xlabel('FLOPs (G)', fontsize=12)
        ax.set_ylabel('稳定准确率', fontsize=12)
        ax.set_title('效率-性能权衡（FLOPs vs 准确率）', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "efficiency_tradeoff.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[*] 效率权衡图已保存: {output_path}")
        plt.close()
    
    def generate_markdown_report(self):
        """生成Markdown格式的报告"""
        report_path = os.path.join(self.output_dir, "patch_layer_sensitivity_report.md")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Patch Size 和 Transformer 层数敏感性分析报告\n\n")
            f.write(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 实验配置\n\n")
            f.write(f"- **Patch Sizes**: {self.patch_sizes}\n")
            f.write(f"- **Encoder Layers**: {self.encoder_layers}\n")
            f.write(f"- **训练轮数**: {self.epochs}\n")
            f.write(f"- **每个配置运行次数**: {self.n_runs}\n\n")
            
            f.write("## 基准配置\n\n")
            f.write(f"- **Patch Size**: {self.baseline_config['patch_size']}x{self.baseline_config['patch_size']}\n")
            f.write(f"- **Encoder Layers**: {self.baseline_config['encoder_layers']}\n")
            if self.baseline_result:
                f.write(f"- **稳定准确率**: {self.baseline_result['stable_val_acc']:.4f} "
                       f"± {self.baseline_result['stable_std']:.4f}\n")
            f.write("\n")
            
            f.write("## 结果汇总\n\n")
            f.write("| Patch Size | Encoder Layers | 稳定准确率 | 标准差 | 相对基准变化 | 参数量(M) | FLOPs(G) |\n")
            f.write("|-----------|---------------|-----------|--------|-------------|----------|----------|\n")
            
            for patch_size in sorted(self.patch_sizes):
                for encoder_layers in sorted(self.encoder_layers):
                    if encoder_layers in self.results[patch_size]:
                        metrics = self.results[patch_size][encoder_layers]
                        complexity = metrics.get("complexity", {})
                        
                        delta = metrics.get("delta_stable_acc", 0)
                        delta_str = f"{delta:+.4f}" if delta != 0 else "0.0000"
                        
                        f.write(f"| {patch_size}x{patch_size} | {encoder_layers} | "
                               f"{metrics['stable_val_acc']:.4f} | {metrics['stable_std']:.4f} | "
                               f"{delta_str} | {complexity.get('params_M', 0):.1f} | "
                               f"{complexity.get('flops_G', 0):.1f} |\n")
            
            f.write("\n## 主要发现\n\n")
            
            # 找出最佳配置
            best_config = None
            best_acc = 0
            for patch_size in self.patch_sizes:
                for encoder_layers in self.encoder_layers:
                    if encoder_layers in self.results[patch_size]:
                        metrics = self.results[patch_size][encoder_layers]
                        if metrics["stable_val_acc"] > best_acc:
                            best_acc = metrics["stable_val_acc"]
                            best_config = (patch_size, encoder_layers)
            
            if best_config:
                f.write(f"### 最佳配置\n\n")
                f.write(f"- **Patch Size**: {best_config[0]}x{best_config[0]}\n")
                f.write(f"- **Encoder Layers**: {best_config[1]}\n")
                f.write(f"- **稳定准确率**: {best_acc:.4f}\n\n")
            
            f.write("## 可视化图表\n\n")
            f.write("- `patch_layer_heatmap.png`: 热力图（准确率和稳定性）\n")
            f.write("- `patch_layer_sensitivity_curves.png`: 敏感性曲线\n")
            f.write("- `efficiency_tradeoff.png`: 效率-性能权衡图\n")
            f.write("- `patch_layer_sensitivity_summary.csv`: 详细数据表格\n\n")
        
        print(f"[*] Markdown报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Patch Size 和 Transformer 层数敏感性分析",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", default="../假冒", help="数据根目录")
    parser.add_argument("--train-dir", default="train", help="训练数据目录")
    parser.add_argument("--val-dir", default="test", help="验证数据目录")
    parser.add_argument("--epochs", type=int, default=50, help="每个配置的训练轮数")
    parser.add_argument("--n-runs", type=int, default=1, help="每个配置的运行次数")
    parser.add_argument("--output-dir", default="../checkpoints/improved/patch_layer_sensitivity",
                       help="输出目录")
    
    args = parser.parse_args()
    
    analyzer = PatchLayerSensitivityAnalysis(
        data_root=args.data_root,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        epochs=args.epochs,
        n_runs=args.n_runs,
        output_dir=args.output_dir,
    )
    
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
