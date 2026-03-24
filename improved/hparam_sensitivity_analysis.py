"""
基于最终最优配置的超参数敏感性分析

分析以下超参数的敏感性（每个超参数测试两个值）：
1. Patch大小 (patch_size): 16 vs 32
2. Transformer层数 (encoder_layers): 12 vs 15

基于最优配置：
- LocalGlobalViT架构（实验D）
- Mixup + CutMix（保留）
- 标签平滑（保留）
- 移除强数据增强
- 移除对比损失
- Patch Size: 16x16（基准）
- Transformer层数: 12层（基准）

分析方式：基准值 vs 变化值，聚焦关键对比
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
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    stats = None
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from pathlib import Path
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class HyperparameterSensitivityAnalysis:
    """超参数敏感性分析"""
    
    def __init__(self,
                 data_root: str = "../假冒",
                 train_dir: str = "train",
                 val_dir: str = "test",
                 epochs: int = 150,
                 n_runs: int = 3,
                 output_dir: str = "../checkpoints/improved/hparam_sensitivity"):
        self.data_root = data_root
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.epochs = epochs
        self.n_runs = n_runs
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 超参数范围定义（只保留架构相关的超参数，每个超参数只测试两个值）
        self.hparam_ranges = {
            "patch_size": [16, 32],  # Patch大小：16x16 vs 32x32
            "encoder_layers": [12, 15],  # Transformer层数：12层 vs 15层
        }
        
        # 基准配置（最优配置）
        self.baseline_config = {
            "experiment": "D",
            "lr": 1e-4,
            "keep_ratio": 0.1,
            "label_smoothing": 0.1,
            "mixup_alpha": 0.8,
            "cutmix_alpha": 1.0,
            "batch_size": None,
            "weight_decay": 1e-4,
            "patch_size": 16,
            "encoder_layers": 12,
            "no_strong_aug": True,
            "use_contrastive_loss": False,
        }
        
        # 结果存储
        self.results = defaultdict(list)
        self.baseline_result = None
        self.baseline_runs = []
    
    def run_single_config(self, config: Dict, run_id: int = 0) -> Optional[Dict]:
        """运行单个配置的训练"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        train_script = os.path.join(script_dir, "train_improved_vit.py")
        
        # 构建训练命令
        cmd = [
            sys.executable,
            train_script,
            "--data-root", self.data_root,
            "--train-dir", self.train_dir,
            "--val-dir", self.val_dir,
            "--experiment", config["experiment"],
            "--lr", str(config["lr"]),
            "--keep-ratio", str(config["keep_ratio"]),
            "--label-smoothing", str(config["label_smoothing"]),
            "--mixup-alpha", str(config["mixup_alpha"]),
            "--cutmix-alpha", str(config["cutmix_alpha"]),
            "--weight-decay", str(config["weight_decay"]),
            "--patch-size", str(config.get("patch_size", 16)),
            "--encoder-layers", str(config.get("encoder_layers", 12)),
            "--epochs", str(self.epochs),
            "--warmup-epochs", "10",
            "--pretrained",
            "--use-amp",
            "--compile",
            "--metrics",
            "--early-stop",
            "--early-stop-patience", "30",  # 早停patience=30
            "--early-stop-min-delta", "0.0001",
            "--no-save-model",  # 不保存.pth文件
            "--save-dir", self.output_dir,
            "--seed", str(42 + run_id),
        ]
        
        # 添加可选参数
        if config.get("no_strong_aug", False):
            cmd.append("--no-strong-aug")
        
        # 优化GPU利用率：显式设置batch_size和num_workers
        if config.get("batch_size") is not None:
            cmd.extend(["--batch-size", str(config["batch_size"])])
        else:
            # 自动优化：RTX 4090使用128 batch_size以最大化GPU利用率
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if gpu_memory_gb >= 23:
                        cmd.extend(["--batch-size", "128"])  # RTX 4090使用128
                    elif gpu_memory_gb >= 16:
                        cmd.extend(["--batch-size", "64"])
                    else:
                        cmd.extend(["--batch-size", "48"])
            except:
                pass  # 如果无法检测GPU，使用默认值
        
        # 优化数据加载：显式设置num_workers
        cpu_count = os.cpu_count() or 4
        if cpu_count >= 32:
            cmd.extend(["--num-workers", "12"])
        elif cpu_count >= 16:
            cmd.extend(["--num-workers", "10"])
        elif cpu_count >= 8:
            cmd.extend(["--num-workers", "8"])
        else:
            cmd.extend(["--num-workers", "6"])
        
        # 创建临时历史文件
        config_name = self._get_config_name(config)
        history_file = os.path.join(
            self.output_dir,
            f"sensitivity_{config_name}_run{run_id}_history.json"
        )
        cmd.extend(["--log-file", history_file])
        
        print(f"  [运行 {run_id+1}/{self.n_runs}] {config_name}")
        
        start_time = time.time()
        try:
            result = subprocess.run(
                cmd,
                check=True,
                cwd=script_dir,
                capture_output=True,
                text=True,
                timeout=3600 * 2
            )
            elapsed_time = time.time() - start_time
            
            # 读取结果
            if os.path.exists(history_file):
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                
                if isinstance(history, list) and len(history) > 0:
                    val_accs = [h.get("val_acc", 0) for h in history if "val_acc" in h]
                    val_losses = [h.get("val_loss", float('inf')) for h in history if "val_loss" in h]
                    
                    # 计算稳定收敛后的准确率（最后30%epoch的平均值）
                    tail_start = int(len(val_accs) * 0.7)
                    tail_accs = val_accs[tail_start:] if tail_start < len(val_accs) else val_accs
                    stable_acc = float(np.mean(tail_accs)) if tail_accs else max(val_accs) if val_accs else 0
                    stable_std = float(np.std(tail_accs)) if tail_accs else 0.0
                    
                    return {
                        "success": True,
                        "stable_val_acc": stable_acc,
                        "stable_std": stable_std,
                        "epochs_trained": len(history),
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
    
    def _get_config_name(self, config: Dict) -> str:
        """生成配置名称"""
        parts = []
        for key in ["patch_size", "encoder_layers"]:
            if key in config and config[key] is not None:
                val = config[key]
                if isinstance(val, float):
                    parts.append(f"{key}_{val:.2e}".replace(".", "p"))
                else:
                    parts.append(f"{key}_{val}")
        return "_".join(parts)
    
    def run_baseline(self):
        """运行基准配置"""
        print("=" * 80)
        print("运行基准配置（最优配置）")
        print("=" * 80)
        
        baseline_results = []
        for run_id in range(self.n_runs):
            result = self.run_single_config(self.baseline_config, run_id)
            baseline_results.append(result)
        
        successful_runs = [r for r in baseline_results if r.get("success", False)]
        if successful_runs:
            baseline_accs = [r["stable_val_acc"] for r in successful_runs]
            self.baseline_result = {
                "stable_val_acc": np.mean(baseline_accs),
                "stable_std": np.std(baseline_accs),
            }
            self.baseline_runs = baseline_accs
            print(f"\n基准配置结果:")
            print(f"  稳定准确率（三次运行稳定收敛后准确率的平均值）: {self.baseline_result['stable_val_acc']:.4f} ± {self.baseline_result['stable_std']:.4f}")
            print(f"  各次运行稳定准确率: {[f'{acc:.4f}' for acc in baseline_accs]}")
        else:
            print("[!] 基准配置运行失败")
            self.baseline_runs = []
    
    def analyze_single_hparam(self, hparam_name: str):
        """分析单个超参数的敏感性"""
        print(f"\n{'='*80}")
        print(f"分析超参数敏感性: {hparam_name}")
        print(f"{'='*80}")
        
        values = self.hparam_ranges[hparam_name]
        config_results = []
        
        baseline_value = self.baseline_config.get(hparam_name)
        
        for value in values:
            if value == baseline_value:
                print(f"  跳过基准值 {value}（已在基准配置中测试）")
                continue
            
            config = self.baseline_config.copy()
            
            if hparam_name == "patch_size":
                config["patch_size"] = value
            elif hparam_name == "encoder_layers":
                config["encoder_layers"] = value
            
            run_results = []
            for run_id in range(self.n_runs):
                result = self.run_single_config(config, run_id)
                run_results.append(result)
            
            successful_runs = [r for r in run_results if r.get("success", False)]
            if successful_runs:
                current_accs = [r["stable_val_acc"] for r in successful_runs]
                metrics = {
                    "value": value,
                    "stable_val_acc": np.mean(current_accs),
                    "stable_std": np.std(current_accs),
                    "n_runs": len(successful_runs),
                }
                
                if self.baseline_result:
                    metrics["delta_stable_acc"] = metrics["stable_val_acc"] - self.baseline_result["stable_val_acc"]
                
                if self.baseline_result and len(self.baseline_runs) >= 2 and len(current_accs) >= 2 and HAS_SCIPY:
                    try:
                        if stats is None:
                            raise ImportError("scipy.stats not available")
                        t_stat, p_value = stats.ttest_ind(current_accs, self.baseline_runs)
                        metrics["p_value"] = float(p_value)
                        metrics["significant"] = p_value < 0.05
                        metrics["t_statistic"] = float(t_stat)
                        pooled_std = np.sqrt((np.var(current_accs) + np.var(self.baseline_runs)) / 2)
                        if pooled_std > 0:
                            cohens_d = (np.mean(current_accs) - np.mean(self.baseline_runs)) / pooled_std
                            metrics["cohens_d"] = float(cohens_d)
                            if abs(cohens_d) < 0.2:
                                metrics["effect_size"] = "小"
                            elif abs(cohens_d) < 0.5:
                                metrics["effect_size"] = "中"
                            elif abs(cohens_d) < 0.8:
                                metrics["effect_size"] = "大"
                            else:
                                metrics["effect_size"] = "很大"
                        else:
                            metrics["cohens_d"] = None
                            metrics["effect_size"] = "N/A"
                    except Exception as e:
                        metrics["p_value"] = None
                        metrics["significant"] = None
                        metrics["t_statistic"] = None
                        metrics["cohens_d"] = None
                        metrics["effect_size"] = None
                else:
                    metrics["p_value"] = None
                    metrics["significant"] = None
                    metrics["t_statistic"] = None
                    metrics["cohens_d"] = None
                    metrics["effect_size"] = None
                
                config_results.append(metrics)
                sig_str = " ***" if metrics.get("significant") else ""
                p_str = f" (p={metrics['p_value']:.4f})" if metrics.get("p_value") is not None else ""
                print(f"  {hparam_name}={value}: "
                      f"稳定准确率={metrics['stable_val_acc']:.4f} "
                      f"(Δ={metrics.get('delta_stable_acc', 0):+.4f}){p_str}{sig_str}")
                if len(current_accs) > 0:
                    accs_str = f"各次运行稳定准确率: {[f'{acc:.4f}' for acc in current_accs]}"
                    print(f"    {accs_str}")
            else:
                print(f"  {hparam_name}={value}: 运行失败")
        
        self.results[hparam_name] = config_results
    
    def run_full_analysis(self, hparams: Optional[List[str]] = None):
        """运行完整的敏感性分析"""
        if hparams is None:
            hparams = list(self.hparam_ranges.keys())
        
        print("=" * 80)
        print("超参数敏感性分析")
        print("=" * 80)
        print(f"\n分析的超参数: {hparams}")
        print(f"每个配置运行次数: {self.n_runs}")
        print(f"训练轮数: {self.epochs}")
        print(f"基准配置: {self.baseline_config}")
        print("=" * 80)
        
        # 先运行基准配置
        self.run_baseline()
        
        # 分析每个超参数
        for hparam_name in hparams:
            if hparam_name in self.hparam_ranges:
                self.analyze_single_hparam(hparam_name)
            else:
                print(f"[!] 未知超参数: {hparam_name}")
        
        # 保存结果
        self.save_results()
        
        # 生成分析和可视化
        self.generate_analysis()
    
    def save_results(self):
        """保存结果到JSON文件"""
        results_to_save = {
            "baseline_config": self.baseline_config,
            "baseline_result": self.baseline_result,
            "hparam_ranges": self.hparam_ranges,
            "results": {k: v for k, v in self.results.items()},
        }
        
        results_file = os.path.join(self.output_dir, "sensitivity_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, ensure_ascii=False, indent=2)
        print(f"\n[*] 结果已保存: {results_file}")
    
    def generate_analysis(self):
        """生成分析和可视化"""
        print("\n" + "=" * 80)
        print("生成敏感性分析报告和可视化")
        print("=" * 80)
        
        self.generate_summary_table()
        self.plot_sensitivity_curves()
        self.generate_markdown_report()
        
        print("\n[*] 分析完成！结果保存在:", self.output_dir)
    
    def generate_summary_table(self):
        """生成汇总表格（CSV格式）"""
        rows = []
        
        for hparam_name, results in self.results.items():
            for result in results:
                rows.append({
                    "Hyperparameter": hparam_name,
                    "Value": result["value"],
                    "Stable_Val_Acc": result["stable_val_acc"],
                    "Stable_Std": result["stable_std"],
                    "Delta_Stable_Acc": result.get("delta_stable_acc", 0),
                    "P_Value": result.get("p_value", ""),
                    "Significant": "是" if result.get("significant") else "否" if result.get("p_value") is not None else "N/A",
                    "Cohens_D": result.get("cohens_d", ""),
                    "Effect_Size": result.get("effect_size", ""),
                    "N_Runs": result["n_runs"],
                })
        
        df = pd.DataFrame(rows)
        csv_path = os.path.join(self.output_dir, "sensitivity_summary.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[*] 汇总表格已保存: {csv_path}")
    
    def plot_sensitivity_curves(self):
        """绘制敏感性曲线"""
        n_hparams = len(self.results)
        if n_hparams == 0:
            return
        
        cols = 3
        rows = (n_hparams + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if n_hparams == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (hparam_name, results) in enumerate(self.results.items()):
            ax = axes[idx] if idx < len(axes) else None
            if ax is None:
                continue
            
            if not results:
                continue
            
            values = [r["value"] for r in results]
            stable_accs = [r["stable_val_acc"] for r in results]
            stable_stds = [r["stable_std"] for r in results]
            deltas = [r.get("delta_stable_acc", 0) for r in results]
            significant = [r.get("significant", False) for r in results]
            
            ax2 = ax.twinx()
            line1 = ax.errorbar(values, stable_accs, yerr=stable_stds,
                              marker='o', linewidth=2, capsize=5,
                              label='稳定准确率', color='blue')
            line2 = ax2.plot(values, deltas, marker='s', linewidth=2,
                            label='相对基准变化', color='red', linestyle='--')
            
            for i, (val, acc, sig) in enumerate(zip(values, stable_accs, significant)):
                if sig:
                    ax.plot(val, acc, marker='*', markersize=15, color='red', 
                           markeredgecolor='red', markeredgewidth=2, zorder=10)
                    ax.text(val, acc + stable_stds[i] + 0.005, '*', 
                           fontsize=16, color='red', ha='center', va='bottom', weight='bold')
            
            if self.baseline_result:
                baseline_value = self.baseline_config.get(hparam_name)
                if baseline_value in values:
                    baseline_idx = values.index(baseline_value)
                    ax.axvline(x=baseline_value, color='green', linestyle=':', 
                             linewidth=2, alpha=0.5, label='基准值')
                    ax.axhline(y=self.baseline_result["stable_val_acc"], 
                             color='green', linestyle=':', linewidth=2, alpha=0.5)
            
            ax.set_xlabel(hparam_name, fontsize=12)
            ax.set_ylabel('稳定准确率', fontsize=12, color='blue')
            ax2.set_ylabel('相对基准变化', fontsize=12, color='red')
            ax.set_title(f'{hparam_name} 敏感性分析', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='best')
        
        for idx in range(n_hparams, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "sensitivity_curves.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[*] 敏感性曲线已保存: {output_path}")
        plt.close()
    
    def generate_markdown_report(self):
        """生成Markdown格式的报告"""
        report_path = os.path.join(self.output_dir, "sensitivity_report.md")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 超参数敏感性分析报告\n\n")
            f.write(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 基准配置\n\n")
            for key, value in self.baseline_config.items():
                f.write(f"- **{key}**: {value}\n")
            f.write("\n")
            
            if self.baseline_result:
                f.write("### 基准性能\n\n")
                f.write(f"- **稳定准确率**: {self.baseline_result['stable_val_acc']:.4f} "
                       f"± {self.baseline_result['stable_std']:.4f}\n\n")
            
            f.write("## 超参数敏感性分析\n\n")
            
            for hparam_name, results in self.results.items():
                f.write(f"### {hparam_name}\n\n")
                f.write("| 值 | 稳定准确率 | 标准差 | 相对基准变化 | p值 | 显著性 | 效应量(d) | 效应大小 |\n")
                f.write("|---|-----------|--------|-------------|-----|--------|----------|----------|\n")
                
                for result in sorted(results, key=lambda x: x["value"]):
                    value = result["value"]
                    stable_acc = result["stable_val_acc"]
                    std = result["stable_std"]
                    delta = result.get("delta_stable_acc", 0)
                    delta_str = f"{delta:+.4f}" if delta != 0 else "0.0000"
                    p_val = result.get("p_value")
                    p_str = f"{p_val:.4f}" if p_val is not None else "N/A"
                    sig_str = "是 (p<0.05)" if result.get("significant") else "否" if p_val is not None else "N/A"
                    cohens_d = result.get("cohens_d")
                    cohens_d_str = f"{cohens_d:.4f}" if cohens_d is not None else "N/A"
                    effect_size_str = result.get("effect_size", "N/A")
                    
                    f.write(f"| {value} | {stable_acc:.4f} | {std:.4f} | {delta_str} | {p_str} | {sig_str} | {cohens_d_str} | {effect_size_str} |\n")
                
                f.write("\n")
        
        print(f"[*] Markdown报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="基于最终最优配置的超参数敏感性分析",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", default="../假冒", help="数据根目录")
    parser.add_argument("--train-dir", default="train", help="训练数据目录")
    parser.add_argument("--val-dir", default="test", help="验证数据目录")
    parser.add_argument("--epochs", type=int, default=150, help="每个配置的训练轮数（推荐150以充分收敛）")
    parser.add_argument("--n-runs", type=int, default=1, help="每个配置的运行次数")
    parser.add_argument("--output-dir", default="../checkpoints/improved/hparam_sensitivity",
                       help="输出目录")
    parser.add_argument("--hparams", nargs="+", default=None,
                       help="要分析的超参数列表（默认：全部）")
    
    args = parser.parse_args()
    
    analyzer = HyperparameterSensitivityAnalysis(
        data_root=args.data_root,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        epochs=args.epochs,
        n_runs=args.n_runs,
        output_dir=args.output_dir,
    )
    
    analyzer.run_full_analysis(hparams=args.hparams)


if __name__ == "__main__":
    main()
