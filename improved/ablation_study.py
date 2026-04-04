"""
论文口径消融实验自动化脚本（GL-ViT）
系统化测试各组件对真假商品细粒度识别的贡献
"""
import argparse
import os
import sys
import subprocess
import json
from typing import Dict, List, Tuple
from datetime import datetime

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.experiment_config import ExperimentConfig, get_default_configs


class AblationStudy:
    """消融实验管理器"""
    
    def __init__(self, base_config: ExperimentConfig, output_dir: str = "../checkpoints/improved/ablation"):
        self.base_config = base_config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.results = []
    
    def create_ablation_config(self, name: str, modifications: Dict) -> ExperimentConfig:
        """创建消融实验配置"""
        config = ExperimentConfig.from_dict(self.base_config.to_dict())
        config.name = name
        config.description = f"Ablation: {name}"
        
        # 应用修改
        for key, value in modifications.items():
            if '.' in key:
                # 嵌套属性，如 "augmentation.mixup"
                parts = key.split('.')
                obj = config
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], value)
            else:
                # 直接属性
                setattr(config, key, value)
        
        # 为不稳定的配置自动调整训练参数，提高数值稳定性
        unstable_configs = {
            "no_mixup_cutmix": {
                "lr": config.training.lr * 0.8,  # 降低学习率到80%
                "comment": "移除Mixup和CutMix后降低学习率以提高稳定性"
            },
            "no_strong_aug": {
                "lr": config.training.lr * 0.85,  # 降低学习率到85%
                "comment": "移除强数据增强后降低学习率"
            },
            "lr_1e-3": {
                "use_amp": False,  # 高学习率时关闭AMP
                "comment": "高学习率时关闭混合精度以提高稳定性"
            },
            "keep_ratio_0.5": {
                "lr": config.training.lr * 0.75,  # 降低学习率到75%
                "use_amp": False,  # 关闭混合精度以提高数值稳定性
                "comment": "keep_ratio=0.5时降低学习率并关闭AMP以提高稳定性"
            },
        }
        
        if name in unstable_configs:
            adjustments = unstable_configs[name]
            if "lr" in adjustments:
                config.training.lr = adjustments["lr"]
                print(f"[*] {name}: 自动降低学习率到 {adjustments['lr']:.6f} ({adjustments['comment']})")
            if "use_amp" in adjustments and not adjustments["use_amp"]:
                config.training.use_amp = False
                print(f"[*] {name}: 自动关闭混合精度 ({adjustments['comment']})")
        
        return config
    
    def run_experiment(self, config: ExperimentConfig) -> Dict:
        """运行单个实验"""
        # 检查实验是否已完成
        exp_dir = os.path.join(self.output_dir, config.name)
        model_name = f"{'local_global_vit' if config.model.experiment in ['C', 'D'] else 'vit_b16'}_exp{config.model.experiment}"
        history_file = os.path.join(exp_dir, f"{model_name}_history.json")
        best_file = os.path.join(exp_dir, f"{model_name}_best.pth")
        metrics_file = os.path.join(exp_dir, f"{model_name}_metrics.json")
        
        # 如果已有完整结果，直接读取并跳过训练
        if os.path.exists(history_file) and os.path.exists(best_file):
            print(f"\n{'='*80}")
            print(f"跳过已完成的实验: {config.name}")
            print(f"{'='*80}")
            
            try:
                # 读取历史数据获取最佳准确率
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                
                if history:
                    best_val_acc = max(h['val_acc'] for h in history)
                    final_val_acc = history[-1]['val_acc']
                else:
                    best_val_acc = 0
                    final_val_acc = 0
                
                # 读取metrics（如果存在）
                metrics = {}
                if os.path.exists(metrics_file):
                    with open(metrics_file, 'r', encoding='utf-8') as f:
                        metrics = json.load(f)
                    best_val_acc = metrics.get("best_val_acc", best_val_acc)
                
                print(f"  [√] 已完成，最佳验证准确率: {best_val_acc:.4f}")
                
                return {
                    "name": config.name,
                    "success": True,
                    "best_val_acc": best_val_acc,
                    "final_val_acc": final_val_acc,
                    "metrics": metrics,
                }
            except Exception as e:
                print(f"  [!] 读取已有结果失败: {e}，将重新训练")
                # 如果读取失败，继续执行训练
        
        train_script = os.path.join(CURRENT_DIR, "train_improved_vit.py")
        
        # 构建命令
        cmd = [
            sys.executable,
            train_script,
            "--data-root", config.data.data_root,
            "--train-dir", config.data.train_dir,
            "--val-dir", config.data.val_dir,
            "--experiment", config.model.experiment,
            "--epochs", str(config.training.epochs),
            "--batch-size", str(config.training.batch_size or 64),  # 默认使用64以提高GPU利用率
            "--lr", str(config.training.lr),
            "--weight-decay", str(config.training.weight_decay),
            "--image-size", str(config.data.image_size),
            "--patch-size", str(config.model.patch_size),
            "--encoder-layers", str(config.model.encoder_layers),
            "--metrics",
            "--plot",
            "--save-dir", os.path.join(self.output_dir, config.name),
        ]
        
        if config.model.pretrained:
            cmd.append("--pretrained")
        if config.training.use_amp:
            cmd.append("--use-amp")
        else:
            cmd.append("--no-amp")  # 明确关闭AMP
        # 添加GPU优化选项
        cmd.append("--compile")  # 启用torch.compile优化
        if config.training.early_stop:
            cmd.append("--early-stop")
            cmd.append("--early-stop-patience")
            cmd.append(str(config.training.early_stop_patience))
            cmd.append("--early-stop-min-delta")
            cmd.append(str(config.training.early_stop_min_delta))
        
        # 添加warmup参数
        cmd.append("--warmup-epochs")
        cmd.append(str(config.training.warmup_epochs))
        
        if config.model.experiment in ["C", "D"]:
            cmd.extend([
                "--keep-ratio", str(config.model.keep_ratio),
                "--local-blocks", str(config.model.local_blocks),
            ])
        
        if config.augmentation.mixup:
            cmd.extend([
                "--mixup-alpha", str(config.augmentation.mixup_alpha),
            ])
        if config.augmentation.cutmix:
            cmd.extend([
                "--cutmix-alpha", str(config.augmentation.cutmix_alpha),
            ])
        
        if config.loss.label_smoothing > 0:
            cmd.extend([
                "--label-smoothing", str(config.loss.label_smoothing),
            ])
        
        if config.loss.use_contrastive:
            cmd.extend([
                "--use-contrastive-loss",
                "--contrastive-weight", str(config.loss.contrastive_weight),
            ])
        
        # 执行训练
        print(f"\n{'='*80}")
        print(f"运行消融实验: {config.name}")
        print(f"{'='*80}")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=CURRENT_DIR,
                check=True,
                capture_output=False
            )
            
            # 读取结果（模型名称与train_improved_vit.py保持一致）
            model_name = f"{'local_global_vit' if config.model.experiment in ['C', 'D'] else 'vit_b16'}_exp{config.model.experiment}"
            metrics_file = os.path.join(self.output_dir, config.name, f"{model_name}_metrics.json")
            history_file = os.path.join(self.output_dir, config.name, f"{model_name}_history.json")
            
            # 读取metrics
            metrics = {}
            best_val_acc = 0
            final_val_acc = 0
            
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r', encoding='utf-8') as f:
                    metrics = json.load(f)
                best_val_acc = metrics.get("best_val_acc", 0)
            
            # 从history.json读取final_val_acc（metrics.json中没有这个字段）
            if os.path.exists(history_file):
                try:
                    with open(history_file, 'r', encoding='utf-8') as f:
                        history = json.load(f)
                    if history:
                        final_val_acc = history[-1]['val_acc']
                        # 如果metrics中没有best_val_acc，从history中计算
                        if best_val_acc == 0:
                            best_val_acc = max(h['val_acc'] for h in history)
                except Exception as e:
                    print(f"  [!] 读取history失败: {e}")
            
            return {
                "name": config.name,
                "success": True,
                "best_val_acc": best_val_acc,
                "final_val_acc": final_val_acc,
                "metrics": metrics,
            }
        except subprocess.CalledProcessError as e:
            return {
                "name": config.name,
                "success": False,
                "error": str(e),
            }
    
    def run_ablation_study(self, ablation_configs: List[Tuple[str, Dict]]):
        """运行消融实验"""
        print("\n" + "="*80)
        print("开始消融实验（论文口径）")
        print("="*80)
        print(f"总共 {len(ablation_configs)} 个实验")
        print("="*80)
        
        for i, (name, modifications) in enumerate(ablation_configs, 1):
            print(f"\n[{i}/{len(ablation_configs)}] {name}")
            
            config = self.create_ablation_config(name, modifications)
            result = self.run_experiment(config)
            self.results.append(result)
            
            if result["success"]:
                print(f"  [√] 完成，最佳验证准确率: {result['best_val_acc']:.4f}")
            else:
                print(f"  [!] 失败: {result.get('error', 'Unknown error')}")
        
        # 保存结果
        self.save_results()
    
    def save_results(self):
        """保存消融实验结果"""
        results_file = os.path.join(self.output_dir, "ablation_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "base_config": self.base_config.to_dict(),
                "results": self.results,
            }, f, ensure_ascii=False, indent=2)
        
        print(f"\n[*] 消融实验结果已保存: {results_file}")
        
        # 打印对比表格
        self.print_comparison_table()
    
    def print_comparison_table(self):
        """打印对比表格"""
        print("\n" + "="*80)
        print("消融实验结果对比")
        print("="*80)
        print(f"{'实验名称':<30} {'最佳准确率':<15} {'最终准确率':<15} {'状态':<10}")
        print("-"*80)
        
        for result in self.results:
            name = result["name"][:28]
            best_acc = f"{result.get('best_val_acc', 0):.4f}" if result["success"] else "N/A"
            final_acc = f"{result.get('final_val_acc', 0):.4f}" if result["success"] else "N/A"
            status = "成功" if result["success"] else "失败"
            print(f"{name:<30} {best_acc:<15} {final_acc:<15} {status:<10}")
        
        print("="*80)


def get_ablation_configs_for_experiment_c() -> List[Tuple[str, Dict]]:
    """获取实验C/D的消融实验配置（围绕论文GL-ViT主线的完整消融）"""
    configs = []
    
    # 基线：完整配置
    configs.append(("baseline_full", {}))
    
    # 1. 移除Mixup
    configs.append(("no_mixup", {"augmentation.mixup": False}))
    
    # 2. 移除CutMix
    configs.append(("no_cutmix", {"augmentation.cutmix": False}))
    
    # 3. 移除Mixup和CutMix
    configs.append(("no_mixup_cutmix", {
        "augmentation.mixup": False,
        "augmentation.cutmix": False,
    }))
    
    # 4. 移除对比损失
    configs.append(("no_contrastive", {
        "loss.use_contrastive": False,
    }))
    
    # 5. 不同的keep_ratio
    configs.append(("keep_ratio_0.1", {"model.keep_ratio": 0.1}))
    configs.append(("keep_ratio_0.5", {"model.keep_ratio": 0.5}))
    
    # 6. 不同的local_blocks
    configs.append(("local_blocks_1", {"model.local_blocks": 1}))
    configs.append(("local_blocks_3", {"model.local_blocks": 3}))
    
    # 7. 移除强数据增强
    configs.append(("no_strong_aug", {"augmentation.strong_aug": False}))
    
    # 8. 不同的学习率
    configs.append(("lr_1e-4", {"training.lr": 1e-4}))
    configs.append(("lr_1e-3", {"training.lr": 1e-3}))
    
    return configs


def main():
    parser = argparse.ArgumentParser(description="论文口径消融实验自动化脚本（GL-ViT）")
    parser.add_argument("--config", type=str, default=None, help="基础实验配置文件路径（YAML）")
    parser.add_argument("--experiment", type=str, default="D", choices=["A", "B", "C", "D"], help="实验类型（D为论文主模型）")
    parser.add_argument("--output-dir", type=str, default="../checkpoints/improved/ablation", help="结果输出目录")
    parser.add_argument("--quick", action="store_true", help="快速模式（减少实验数量）")
    args = parser.parse_args()
    
    # 加载基础配置
    if args.config and os.path.exists(args.config):
        base_config = ExperimentConfig.load_yaml(args.config)
    else:
        configs = get_default_configs()
        base_config = configs[args.experiment]
    
    # 快速模式：减少epochs
    if args.quick:
        base_config.training.epochs = 20
        print("[*] 快速模式：使用20个epochs")
    
    # 创建消融实验管理器
    study = AblationStudy(base_config, args.output_dir)
    
    # 获取消融实验配置
    if args.experiment in ["C", "D"]:
        ablation_configs = get_ablation_configs_for_experiment_c()
        if args.quick:
            # 快速模式只运行部分实验
            ablation_configs = ablation_configs[:5]
    else:
        # 实验A/B的消融实验
        ablation_configs = [
            ("baseline", {}),
            ("no_pretrained", {"model.pretrained": False}),
            ("no_strong_aug", {"augmentation.strong_aug": False}),
        ]
        if args.experiment == "B":
            ablation_configs.extend([
                ("no_mixup", {"augmentation.mixup": False}),
                ("no_cutmix", {"augmentation.cutmix": False}),
            ])
    
    # 运行消融实验
    study.run_ablation_study(ablation_configs)
    
    print("\n[*] 消融实验完成！")


if __name__ == "__main__":
    main()



