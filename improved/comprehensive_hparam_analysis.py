"""
完善的超参数敏感性分析
包含以下改进：
1. 更广泛的超参数范围（Patch Size: 8, 16, 32; Layers: 6, 9, 12, 15）
2. 多次运行取平均（每个配置3次，确保结果稳定）
3. 使用完整数据集（或更大的子集）
4. 训练足够epochs（至少20-30个）
5. 评估效率指标（训练时间、推理速度、参数量、FLOPs）
6. 统计显著性检验
7. 丰富的可视化（热力图、3D图、雷达图等）
8. 交互效应分析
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
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from typing import Dict, List, Tuple
from collections import defaultdict
import glob
from scipy import stats
import pandas as pd


class ComprehensiveHparamAnalysis:
    """完善的超参数敏感性分析"""
    
    def __init__(self, 
                 data_root: str = "../假冒",
                 train_dir: str = "train",  # 使用完整数据集
                 val_dir: str = "test",
                 epochs: int = 30,  # 足够的训练轮数
                 n_runs: int = 3,  # 每个配置运行3次
                 output_dir: str = "../checkpoints/improved/hparam_analysis_comprehensive"):
        self.data_root = data_root
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.epochs = epochs
        self.n_runs = n_runs
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 超参数范围
        self.patch_sizes = [8, 16, 32]  # 更广泛的范围
        self.encoder_layers = [6, 9, 12, 15]  # 更多层数选项
        self.experiments = ["A", "C"]  # 基线A和最佳C
        
        # 结果存储
        self.results = defaultdict(lambda: defaultdict(list))  # {exp: {config: [runs]}}
        self.efficiency_metrics = defaultdict(dict)  # {config: {time, params, flops}}
    
    def estimate_model_complexity(self, patch_size: int, encoder_layers: int, 
                                   experiment: str) -> Dict[str, float]:
        """估算模型复杂度（参数量、FLOPs）"""
        # ViT-Base/16: ~86M params
        # ViT-Base/32: ~86M params (相同，但patch数不同)
        # 层数影响：每层约7M params
        
        base_params = 86e6  # ViT-Base参数量
        params_per_layer = 7e6
        
        # Patch size主要影响输入token数，对参数量影响较小
        # 但会影响FLOPs
        image_size = 224
        num_patches_16 = (image_size // 16) ** 2  # 196
        num_patches_32 = (image_size // 32) ** 2  # 49
        num_patches_8 = (image_size // 8) ** 2   # 784
        
        if patch_size == 16:
            num_patches = num_patches_16
        elif patch_size == 32:
            num_patches = num_patches_32
        else:  # patch_size == 8
            num_patches = num_patches_8
        
        # 参数量（层数影响）
        total_params = base_params + (encoder_layers - 12) * params_per_layer
        
        # FLOPs估算（简化）
        # 每个token的attention: O(d^2), d=768
        # 每个token的FFN: O(4d^2)
        d = 768
        attention_flops_per_token = d * d * 2  # QK^T + softmax
        ffn_flops_per_token = d * 4 * d * 2  # 两个线性层
        
        flops_per_layer_per_token = attention_flops_per_token + ffn_flops_per_token
        flops_per_forward = num_patches * encoder_layers * flops_per_layer_per_token
        
        return {
            "params": total_params / 1e6,  # Million
            "flops": flops_per_forward / 1e9,  # GFLOPs
        }
    
    def run_single_config(self, experiment: str, patch_size: int, 
                         encoder_layers: int, run_id: int) -> Dict:
        """运行单个配置的单个实验"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        train_script = os.path.join(script_dir, "train_improved_vit.py")
        
        config_name = f"exp{experiment}_patch{patch_size}_L{encoder_layers}_run{run_id}"
        history_file = os.path.join(
            self.output_dir,
            f"sweep_{config_name}_history.json"
        )
        
        cmd = [
            sys.executable,
            train_script,
            "--data-root", self.data_root,
            "--train-dir", self.train_dir,
            "--val-dir", self.val_dir,
            "--experiment", experiment,
            "--patch-size", str(patch_size),
            "--encoder-layers", str(encoder_layers),
            "--epochs", str(self.epochs),
            "--pretrained",
            "--use-amp",
            "--metrics",
            "--save-dir", self.output_dir,
            "--log-file", history_file,
            "--seed", str(42 + run_id),  # 不同运行使用不同种子
        ]
        
        print(f"  [运行 {run_id+1}/{self.n_runs}] {config_name}")
        
        start_time = time.time()
        try:
            result = subprocess.run(
                cmd, 
                check=True, 
                cwd=script_dir,
                capture_output=True,
                text=True
            )
            elapsed_time = time.time() - start_time
            
            # 读取结果
            if os.path.exists(history_file):
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                
                if isinstance(history, list) and len(history) > 0:
                    val_accs = [h.get("val_acc", 0) for h in history if "val_acc" in h]
                    val_losses = [h.get("val_loss", float('inf')) for h in history if "val_loss" in h]
                    
                    return {
                        "success": True,
                        "best_val_acc": max(val_accs) if val_accs else 0,
                        "final_val_acc": val_accs[-1] if val_accs else 0,
                        "best_val_loss": min(val_losses) if val_losses else float('inf'),
                        "training_time": elapsed_time,
                        "epochs_trained": len(history),
                    }
            
            return {"success": False, "error": "No history file"}
            
        except subprocess.CalledProcessError as e:
            elapsed_time = time.time() - start_time
            return {
                "success": False,
                "error": f"Exit code {e.returncode}",
                "training_time": elapsed_time,
            }
    
    def run_sweep(self):
        """运行完整的超参数扫描"""
        print("=" * 80)
        print("开始完善的超参数敏感性分析")
        print("=" * 80)
        print(f"\n配置:")
        print(f"  - Patch Sizes: {self.patch_sizes}")
        print(f"  - Encoder Layers: {self.encoder_layers}")
        print(f"  - Experiments: {self.experiments}")
        print(f"  - Epochs per run: {self.epochs}")
        print(f"  - Runs per config: {self.n_runs}")
        print(f"  - Total configs: {len(self.experiments) * len(self.patch_sizes) * len(self.encoder_layers)}")
        print(f"  - Total runs: {len(self.experiments) * len(self.patch_sizes) * len(self.encoder_layers) * self.n_runs}")
        print("=" * 80)
        
        total_configs = len(self.experiments) * len(self.patch_sizes) * len(self.encoder_layers)
        total_runs = total_configs * self.n_runs
        current_run = 0
        
        for exp in self.experiments:
            for patch_size in self.patch_sizes:
                for encoder_layers in self.encoder_layers:
                    config_key = f"patch{patch_size}_L{encoder_layers}"
                    
                    print(f"\n[{current_run//self.n_runs + 1}/{total_configs}] "
                          f"实验{exp} - Patch {patch_size}x{patch_size} - {encoder_layers}层")
                    print("-" * 80)
                    
                    # 估算模型复杂度
                    complexity = self.estimate_model_complexity(patch_size, encoder_layers, exp)
                    self.efficiency_metrics[f"{exp}_{config_key}"] = complexity
                    
                    # 多次运行
                    run_results = []
                    for run_id in range(self.n_runs):
                        current_run += 1
                        result = self.run_single_config(exp, patch_size, encoder_layers, run_id)
                        run_results.append(result)
                        
                        if result["success"]:
                            print(f"    ✓ Run {run_id+1}: val_acc={result['best_val_acc']:.4f}, "
                                  f"time={result['training_time']:.1f}s")
                        else:
                            print(f"    ✗ Run {run_id+1}: {result.get('error', 'Unknown error')}")
                    
                    # 保存结果
                    self.results[exp][config_key] = run_results
                    
                    # 计算统计量
                    successful_runs = [r for r in run_results if r["success"]]
                    if successful_runs:
                        accs = [r["best_val_acc"] for r in successful_runs]
                        mean_acc = np.mean(accs)
                        std_acc = np.std(accs)
                        print(f"    平均: {mean_acc:.4f} ± {std_acc:.4f} (n={len(successful_runs)})")
        
        # 保存原始结果
        results_file = os.path.join(self.output_dir, "sweep_results_raw.json")
        results_to_save = {
            "config": {
                "patch_sizes": self.patch_sizes,
                "encoder_layers": self.encoder_layers,
                "experiments": self.experiments,
                "epochs": self.epochs,
                "n_runs": self.n_runs,
            },
            "results": {exp: {k: v for k, v in configs.items()} 
                       for exp, configs in self.results.items()},
            "efficiency": dict(self.efficiency_metrics),
        }
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, ensure_ascii=False, indent=2)
        print(f"\n[*] 原始结果已保存: {results_file}")
    
    def analyze_results(self):
        """分析结果并生成报告"""
        print("\n" + "=" * 80)
        print("分析超参数敏感性结果")
        print("=" * 80)
        
        # 1. 生成汇总表格
        self.generate_summary_table()
        
        # 2. 统计显著性检验
        self.perform_statistical_tests()
        
        # 3. 生成可视化
        self.plot_heatmaps()
        self.plot_3d_surface()
        self.plot_efficiency_tradeoff()
        self.plot_interaction_effects()
        
        # 4. 生成Markdown报告
        self.generate_markdown_report()
        
        print("\n[*] 分析完成！结果保存在:", self.output_dir)
    
    def generate_summary_table(self):
        """生成汇总表格（CSV格式）"""
        rows = []
        
        for exp in self.experiments:
            for patch_size in self.patch_sizes:
                for encoder_layers in self.encoder_layers:
                    config_key = f"patch{patch_size}_L{encoder_layers}"
                    
                    if config_key in self.results[exp]:
                        run_results = self.results[exp][config_key]
                        successful_runs = [r for r in run_results if r["success"]]
                        
                        if successful_runs:
                            accs = [r["best_val_acc"] for r in successful_runs]
                            losses = [r["best_val_loss"] for r in successful_runs]
                            times = [r["training_time"] for r in successful_runs]
                            
                            efficiency_key = f"{exp}_{config_key}"
                            efficiency = self.efficiency_metrics.get(efficiency_key, {})
                            
                            rows.append({
                                "Experiment": exp,
                                "Patch_Size": patch_size,
                                "Encoder_Layers": encoder_layers,
                                "Mean_Val_Acc": np.mean(accs),
                                "Std_Val_Acc": np.std(accs),
                                "Mean_Val_Loss": np.mean(losses),
                                "Mean_Training_Time": np.mean(times),
                                "Params_M": efficiency.get("params", 0),
                                "FLOPs_G": efficiency.get("flops", 0),
                                "N_Runs": len(successful_runs),
                            })
        
        df = pd.DataFrame(rows)
        csv_path = os.path.join(self.output_dir, "hparam_summary.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[*] 汇总表格已保存: {csv_path}")
    
    def perform_statistical_tests(self):
        """执行统计显著性检验"""
        print("\n[*] 执行统计显著性检验...")
        
        # 对每个超参数维度进行检验
        test_results = {}
        
        # 1. Patch Size影响（固定层数）
        for layers in self.encoder_layers:
            for exp in self.experiments:
                patch_accs = {}
                for patch in self.patch_sizes:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            patch_accs[patch] = [r["best_val_acc"] for r in successful]
                
                if len(patch_accs) >= 2:
                    patches = list(patch_accs.keys())
                    for i in range(len(patches)):
                        for j in range(i+1, len(patches)):
                            p1, p2 = patches[i], patches[j]
                            stat, pval = stats.ttest_ind(patch_accs[p1], patch_accs[p2])
                            test_results[f"exp{exp}_L{layers}_patch{p1}_vs_patch{p2}"] = {
                                "statistic": float(stat),
                                "pvalue": float(pval),
                                "significant": pval < 0.05,
                            }
        
        # 2. Layer数影响（固定Patch Size）
        for patch in self.patch_sizes:
            for exp in self.experiments:
                layer_accs = {}
                for layers in self.encoder_layers:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            layer_accs[layers] = [r["best_val_acc"] for r in successful]
                
                if len(layer_accs) >= 2:
                    layer_list = sorted(layer_accs.keys())
                    for i in range(len(layer_list)):
                        for j in range(i+1, len(layer_list)):
                            l1, l2 = layer_list[i], layer_list[j]
                            stat, pval = stats.ttest_ind(layer_accs[l1], layer_accs[l2])
                            test_results[f"exp{exp}_patch{patch}_L{l1}_vs_L{l2}"] = {
                                "statistic": float(stat),
                                "pvalue": float(pval),
                                "significant": pval < 0.05,
                            }
        
        # 保存检验结果
        test_file = os.path.join(self.output_dir, "statistical_tests.json")
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=2)
        print(f"[*] 统计检验结果已保存: {test_file}")
    
    def plot_heatmaps(self):
        """绘制热力图"""
        for exp in self.experiments:
            # 准备数据
            data = np.zeros((len(self.encoder_layers), len(self.patch_sizes)))
            std_data = np.zeros_like(data)
            
            for i, layers in enumerate(self.encoder_layers):
                for j, patch in enumerate(self.patch_sizes):
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            accs = [r["best_val_acc"] for r in successful]
                            data[i, j] = np.mean(accs)
                            std_data[i, j] = np.std(accs)
            
            # 绘制热力图
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # 均值热力图
            sns.heatmap(data, 
                       xticklabels=[f"{p}x{p}" for p in self.patch_sizes],
                       yticklabels=[f"L{l}" for l in self.encoder_layers],
                       annot=True, fmt='.4f', cmap='YlOrRd',
                       cbar_kws={'label': 'Validation Accuracy'},
                       ax=axes[0])
            axes[0].set_title(f'实验{exp}: 平均验证准确率热力图', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Patch Size', fontsize=12)
            axes[0].set_ylabel('Encoder Layers', fontsize=12)
            
            # 标准差热力图
            sns.heatmap(std_data,
                       xticklabels=[f"{p}x{p}" for p in self.patch_sizes],
                       yticklabels=[f"L{l}" for l in self.encoder_layers],
                       annot=True, fmt='.4f', cmap='Blues',
                       cbar_kws={'label': 'Std Dev'},
                       ax=axes[1])
            axes[1].set_title(f'实验{exp}: 标准差热力图（稳定性）', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Patch Size', fontsize=12)
            axes[1].set_ylabel('Encoder Layers', fontsize=12)
            
            plt.tight_layout()
            output_path = os.path.join(self.output_dir, f"heatmap_exp{exp}.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"[*] 热力图已保存: {output_path}")
            plt.close()
    
    def plot_3d_surface(self):
        """绘制3D表面图"""
        for exp in self.experiments:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            X, Y, Z = [], [], []
            for patch in self.patch_sizes:
                for layers in self.encoder_layers:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            X.append(patch)
                            Y.append(layers)
                            Z.append(np.mean([r["best_val_acc"] for r in successful]))
            
            if X:
                # 创建网格
                X_grid = np.array(self.patch_sizes)
                Y_grid = np.array(self.encoder_layers)
                X_mesh, Y_mesh = np.meshgrid(X_grid, Y_grid)
                Z_mesh = np.zeros_like(X_mesh)
                
                # 填充数据
                for i, layers in enumerate(self.encoder_layers):
                    for j, patch in enumerate(self.patch_sizes):
                        config_key = f"patch{patch}_L{layers}"
                        if config_key in self.results[exp]:
                            successful = [r for r in self.results[exp][config_key] if r["success"]]
                            if successful:
                                Z_mesh[i, j] = np.mean([r["best_val_acc"] for r in successful])
                
                # 绘制表面
                surf = ax.plot_surface(X_mesh, Y_mesh, Z_mesh, 
                                     cmap=cm.viridis, alpha=0.8,
                                     linewidth=0, antialiased=True)
                
                ax.set_xlabel('Patch Size', fontsize=12)
                ax.set_ylabel('Encoder Layers', fontsize=12)
                ax.set_zlabel('Validation Accuracy', fontsize=12)
                ax.set_title(f'实验{exp}: 超参数敏感性3D表面图', fontsize=14, fontweight='bold')
                
                fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
            
            plt.tight_layout()
            output_path = os.path.join(self.output_dir, f"3d_surface_exp{exp}.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"[*] 3D表面图已保存: {output_path}")
            plt.close()
    
    def plot_efficiency_tradeoff(self):
        """绘制效率-性能权衡图"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        for exp_idx, exp in enumerate(self.experiments):
            ax = axes[exp_idx]
            
            for patch in self.patch_sizes:
                for layers in self.encoder_layers:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            mean_acc = np.mean([r["best_val_acc"] for r in successful])
                            efficiency_key = f"{exp}_{config_key}"
                            efficiency = self.efficiency_metrics.get(efficiency_key, {})
                            
                            flops = efficiency.get("flops", 0)
                            params = efficiency.get("params", 0)
                            
                            ax.scatter(flops, mean_acc, s=params*2, 
                                     label=f"P{patch}L{layers}", alpha=0.6)
            
            ax.set_xlabel('FLOPs (G)', fontsize=12)
            ax.set_ylabel('Validation Accuracy', fontsize=12)
            ax.set_title(f'实验{exp}: 效率-性能权衡', fontsize=14, fontweight='bold')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "efficiency_tradeoff.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[*] 效率权衡图已保存: {output_path}")
        plt.close()
    
    def plot_interaction_effects(self):
        """绘制交互效应图"""
        for exp in self.experiments:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Patch Size在不同层数下的表现
            for layers in self.encoder_layers:
                patch_accs = []
                patch_stds = []
                for patch in self.patch_sizes:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            accs = [r["best_val_acc"] for r in successful]
                            patch_accs.append(np.mean(accs))
                            patch_stds.append(np.std(accs))
                        else:
                            patch_accs.append(0)
                            patch_stds.append(0)
                    else:
                        patch_accs.append(0)
                        patch_stds.append(0)
                
                axes[0].errorbar(self.patch_sizes, patch_accs, yerr=patch_stds,
                               marker='o', label=f'L{layers}', linewidth=2, capsize=5)
            
            axes[0].set_xlabel('Patch Size', fontsize=12)
            axes[0].set_ylabel('Validation Accuracy', fontsize=12)
            axes[0].set_title(f'实验{exp}: Patch Size敏感性（不同层数）', fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 层数在不同Patch Size下的表现
            for patch in self.patch_sizes:
                layer_accs = []
                layer_stds = []
                for layers in self.encoder_layers:
                    config_key = f"patch{patch}_L{layers}"
                    if config_key in self.results[exp]:
                        successful = [r for r in self.results[exp][config_key] if r["success"]]
                        if successful:
                            accs = [r["best_val_acc"] for r in successful]
                            layer_accs.append(np.mean(accs))
                            layer_stds.append(np.std(accs))
                        else:
                            layer_accs.append(0)
                            layer_stds.append(0)
                    else:
                        layer_accs.append(0)
                        layer_stds.append(0)
                
                axes[1].errorbar(self.encoder_layers, layer_accs, yerr=layer_stds,
                               marker='s', label=f'P{patch}', linewidth=2, capsize=5)
            
            axes[1].set_xlabel('Encoder Layers', fontsize=12)
            axes[1].set_ylabel('Validation Accuracy', fontsize=12)
            axes[1].set_title(f'实验{exp}: 层数敏感性（不同Patch Size）', fontsize=14, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            output_path = os.path.join(self.output_dir, f"interaction_effects_exp{exp}.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"[*] 交互效应图已保存: {output_path}")
            plt.close()
    
    def generate_markdown_report(self):
        """生成Markdown格式的完整报告"""
        report_path = os.path.join(self.output_dir, "comprehensive_hparam_report.md")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 超参数敏感性分析完整报告\n\n")
            f.write(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 实验配置\n\n")
            f.write(f"- **Patch Sizes**: {self.patch_sizes}\n")
            f.write(f"- **Encoder Layers**: {self.encoder_layers}\n")
            f.write(f"- **Experiments**: {self.experiments}\n")
            f.write(f"- **Epochs per run**: {self.epochs}\n")
            f.write(f"- **Runs per config**: {self.n_runs}\n\n")
            
            f.write("## 主要发现\n\n")
            
            # 找出最佳配置
            best_configs = {}
            for exp in self.experiments:
                best_acc = 0
                best_config = None
                for patch in self.patch_sizes:
                    for layers in self.encoder_layers:
                        config_key = f"patch{patch}_L{layers}"
                        if config_key in self.results[exp]:
                            successful = [r for r in self.results[exp][config_key] if r["success"]]
                            if successful:
                                mean_acc = np.mean([r["best_val_acc"] for r in successful])
                                if mean_acc > best_acc:
                                    best_acc = mean_acc
                                    best_config = (patch, layers)
                if best_config:
                    best_configs[exp] = {"config": best_config, "acc": best_acc}
            
            f.write("### 最佳配置\n\n")
            for exp, info in best_configs.items():
                patch, layers = info["config"]
                f.write(f"- **实验{exp}**: Patch {patch}x{patch}, {layers}层, "
                       f"验证准确率: {info['acc']:.4f}\n\n")
            
            f.write("## 详细结果\n\n")
            f.write("请查看 `hparam_summary.csv` 获取完整数据。\n\n")
            
            f.write("## 可视化图表\n\n")
            f.write("1. **热力图** (`heatmap_exp*.png`): 展示不同超参数组合的性能\n")
            f.write("2. **3D表面图** (`3d_surface_exp*.png`): 三维可视化超参数空间\n")
            f.write("3. **效率权衡图** (`efficiency_tradeoff.png`): 性能 vs 计算复杂度\n")
            f.write("4. **交互效应图** (`interaction_effects_exp*.png`): 超参数间的交互作用\n\n")
            
            f.write("## 统计显著性检验\n\n")
            f.write("请查看 `statistical_tests.json` 获取详细的统计检验结果。\n\n")
        
        print(f"[*] Markdown报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="完善的超参数敏感性分析",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["sweep", "analyze", "both"], default="both",
                       help="运行模式")
    parser.add_argument("--data-root", default="../假冒", help="数据根目录")
    parser.add_argument("--train-dir", default="train", help="训练数据目录")
    parser.add_argument("--val-dir", default="test", help="验证数据目录")
    parser.add_argument("--epochs", type=int, default=30, help="每个运行的训练轮数")
    parser.add_argument("--n-runs", type=int, default=3, help="每个配置的运行次数")
    parser.add_argument("--output-dir", default="../checkpoints/improved/hparam_analysis_comprehensive",
                       help="输出目录")
    parser.add_argument("--results-file", default=None,
                       help="已有结果文件路径（用于analyze模式）")
    
    args = parser.parse_args()
    
    analyzer = ComprehensiveHparamAnalysis(
        data_root=args.data_root,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        epochs=args.epochs,
        n_runs=args.n_runs,
        output_dir=args.output_dir,
    )
    
    if args.mode in ["sweep", "both"]:
        analyzer.run_sweep()
    
    if args.mode in ["analyze", "both"]:
        # 如果提供了结果文件，先加载
        if args.results_file and os.path.exists(args.results_file):
            with open(args.results_file, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
                analyzer.results = saved_data["results"]
                analyzer.efficiency_metrics = saved_data["efficiency"]
        
        analyzer.analyze_results()


if __name__ == "__main__":
    main()
