"""
论文口径训练脚本（GL-ViT）
支持训练单个实验或所有实验（A/B/C/D）
"""
import argparse
import os
import sys
import subprocess
from typing import List

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.experiment_config import get_default_configs


def train_experiment(experiment: str, parallel: bool = False, **kwargs):
    """训练单个实验"""
    train_script = os.path.join(CURRENT_DIR, "train_improved_vit.py")
    
    # 使用统一的配置系统
    configs = get_default_configs()
    if experiment not in configs:
        raise ValueError(f"未知的实验类型: {experiment}")
    
    config = configs[experiment]
    
    # 构建命令
    cmd = [
        sys.executable,
        train_script,
        "--experiment", config.model.experiment,
        "--patch-size", str(config.model.patch_size),
        "--encoder-layers", str(config.model.encoder_layers),
        "--lr", str(config.training.lr),
        "--weight-decay", str(config.training.weight_decay),
        "--label-smoothing", str(config.loss.label_smoothing),
        "--pretrained" if config.model.pretrained else "",
        "--use-amp" if config.training.use_amp else "",
        "--metrics",
        "--plot",
        "--early-stop" if config.training.early_stop else "",
        "--early-stop-patience", str(config.training.early_stop_patience),
        "--early-stop-min-delta", str(config.training.early_stop_min_delta),
        "--warmup-epochs", str(config.training.warmup_epochs),
        "--epochs", str(kwargs.get("epochs", config.training.epochs)),  # 使用kwargs中的epochs或配置中的默认值
    ]
    
    # 添加实验C和D特有参数（都使用LocalGlobalViT）
    if experiment in ["C", "D"]:
        cmd.extend([
            "--keep-ratio", str(config.model.keep_ratio),
            "--local-blocks", str(config.model.local_blocks),
        ])
        if config.loss.use_contrastive:
            cmd.extend([
                "--use-contrastive-loss",
                "--contrastive-weight", str(config.loss.contrastive_weight),
            ])
    
    # 添加数据增强参数
    if config.augmentation.mixup:
        cmd.extend(["--mixup-alpha", str(config.augmentation.mixup_alpha)])
    if config.augmentation.cutmix:
        cmd.extend(["--cutmix-alpha", str(config.augmentation.cutmix_alpha)])
    
    # 移除空字符串
    cmd = [c for c in cmd if c]
    
    # 添加其他参数
    if "data_root" in kwargs:
        cmd.extend(["--data-root", kwargs["data_root"]])
    if "train_dir" in kwargs:
        cmd.extend(["--train-dir", kwargs["train_dir"]])
    if "val_dir" in kwargs:
        cmd.extend(["--val-dir", kwargs["val_dir"]])
    if "save_dir" in kwargs:
        cmd.extend(["--save-dir", kwargs["save_dir"]])
    if "epochs" in kwargs:
        cmd.extend(["--epochs", str(kwargs["epochs"])])
    if "batch_size" in kwargs:
        cmd.extend(["--batch-size", str(kwargs["batch_size"])])
    if "num_workers" in kwargs:
        cmd.extend(["--num-workers", str(kwargs["num_workers"])])
    if "early_stop_patience" in kwargs:
        # 更新早停patience
        for i, arg in enumerate(cmd):
            if arg == "--early-stop-patience":
                cmd[i + 1] = str(kwargs["early_stop_patience"])
                break
    if "warmup_epochs" in kwargs:
        # 更新warmup epochs
        for i, arg in enumerate(cmd):
            if arg == "--warmup-epochs":
                cmd[i + 1] = str(kwargs["warmup_epochs"])
                break
    
    print("=" * 80)
    exp_desc = {
        "A": "原生ViT + 基础增强（基线）",
        "B": "原生ViT + 强增强（仅增强）",
        "C": "GL-ViT + 基础增强（仅结构改进）",
        "D": "GL-ViT + 强增强 + 对比损失（论文主模型）",
    }
    print(f"训练实验 {experiment}：{exp_desc.get(experiment, '')}")
    print("=" * 80)
    print(f"命令: {' '.join(cmd)}")
    print()
    
    try:
        subprocess.run(cmd, check=True, cwd=CURRENT_DIR)
        print(f"\n[√] 实验 {experiment} 训练完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[!] 实验 {experiment} 训练失败，退出码: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n[!] 实验 {experiment} 训练被用户中断")
        return False


def train_all_experiments(parallel: bool = False, **kwargs):
    """训练所有实验"""
    experiments = ["A", "B", "C", "D"]
    
    num_gpus = 0
    if parallel:
        # 并行训练（需要多个GPU）
        import torch
        num_gpus = torch.cuda.device_count()
        if num_gpus < len(experiments):
            print(f"[!] 警告: 建议至少 {len(experiments)} 个GPU进行并行训练，当前只有 {num_gpus} 个")
            print("[*] 将改为串行训练")
            parallel = False
    
    if parallel and num_gpus > 0:
        # 并行训练
        import multiprocessing
        processes = []
        for i, exp in enumerate(experiments):
            # 为每个实验分配GPU
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(i % num_gpus)
            
            p = multiprocessing.Process(
                target=train_experiment,
                args=(exp, False),
                kwargs=kwargs,
            )
            p.start()
            processes.append((exp, p))
        
        # 等待所有进程完成
        results = []
        for exp, p in processes:
            p.join()
            results.append((exp, p.returncode == 0))
        
        return results
    else:
        # 串行训练
        results = []
        for exp in experiments:
            success = train_experiment(exp, False, **kwargs)
            results.append((exp, success))
        return results


def main():
    parser = argparse.ArgumentParser(
        description="使用论文口径参数训练 GL-ViT / ViT 消融实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练实验D（论文主模型）
  python train_optimal.py

  # 训练所有实验（串行）
  python train_optimal.py --all

  # 训练所有实验（并行，需要4个或更多GPU）
  python train_optimal.py --all --parallel

  # 训练实验A
  python train_optimal.py --experiment A
        """,
    )
    parser.add_argument(
        "--experiment",
        default="D",
        choices=["A", "B", "C", "D"],
        help="要训练的实验（默认: D，论文主模型）",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="训练所有实验（A/B/C/D）",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="并行训练所有实验（需要3个或更多GPU）",
    )
    parser.add_argument("--data-root", default=None, help="数据集根目录")
    parser.add_argument("--train-dir", default="train", help="训练子目录")
    parser.add_argument("--val-dir", default="test", help="验证/测试子目录")
    parser.add_argument("--save-dir", default="../checkpoints/improved", help="保存目录")
    parser.add_argument("--epochs", type=int, default=150, help="训练轮数（默认150，确保充分收敛）")
    parser.add_argument("--batch-size", type=int, default=None, help="批次大小（默认自动调整）")
    parser.add_argument("--fast", action="store_true", help="快速训练模式：减少epochs、更激进的早停、减少warmup")
    parser.add_argument("--num-workers", type=int, default=None, help="数据加载线程数（快速模式建议4-6）")
    
    args = parser.parse_args()
    
    kwargs = {}
    if args.data_root:
        kwargs["data_root"] = args.data_root
    if args.train_dir:
        kwargs["train_dir"] = args.train_dir
    if args.val_dir:
        kwargs["val_dir"] = args.val_dir
    if args.save_dir:
        kwargs["save_dir"] = args.save_dir
    
    # 快速模式优化
    if args.fast:
        kwargs["epochs"] = args.epochs if args.epochs != 150 else 30  # 默认从150降到30
        kwargs["batch_size"] = args.batch_size if args.batch_size else 24  # 增加batch_size
        kwargs["num_workers"] = args.num_workers if args.num_workers else 6  # 减少workers
        kwargs["early_stop_patience"] = 7  # 更激进的早停
        kwargs["warmup_epochs"] = 3  # 减少warmup
        print("[*] 快速训练模式已启用:")
        print(f"    - Epochs: {kwargs['epochs']}")
        print(f"    - Batch Size: {kwargs['batch_size']}")
        print(f"    - Num Workers: {kwargs['num_workers']}")
        print(f"    - Early Stop Patience: {kwargs['early_stop_patience']}")
        print(f"    - Warmup Epochs: {kwargs['warmup_epochs']}")
    else:
        if args.epochs:
            kwargs["epochs"] = args.epochs
        if args.batch_size:
            kwargs["batch_size"] = args.batch_size
        if args.num_workers:
            kwargs["num_workers"] = args.num_workers
    
    if args.all:
        print("=" * 80)
        print("训练所有实验（A/B/C/D）")
        print("=" * 80)
        results = train_all_experiments(parallel=args.parallel, **kwargs)
        
        print("\n" + "=" * 80)
        print("训练结果总结")
        print("=" * 80)
        for exp, success in results:
            status = "[√] 成功" if success else "[!] 失败"
            print(f"实验 {exp}: {status}")
        print("=" * 80)
    else:
        train_experiment(args.experiment, False, **kwargs)


if __name__ == "__main__":
    main()

