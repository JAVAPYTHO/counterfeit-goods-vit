"""
确保所有实验稳定收敛的训练脚本
- 增加训练轮数
- 增加早停patience
- 降低学习率
- 监控训练过程
"""
import os
import sys
import time
import json
import subprocess
from pathlib import Path

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.experiment_config import get_default_configs


def check_convergence(history_file, min_epochs=50, stability_window=15):
    """
    检查是否稳定收敛
    
    Args:
        history_file: 训练历史文件路径
        min_epochs: 最少训练轮数
        stability_window: 稳定窗口大小（连续N个epoch无明显改善）
    
    Returns:
        (is_converged, best_epoch, best_acc, current_epoch)
    """
    if not os.path.exists(history_file):
        return False, 0, 0.0, 0
    
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    if len(history) < min_epochs:
        return False, 0, 0.0, len(history)
    
    # 获取验证准确率
    val_accs = [h['val_acc'] for h in history]
    best_acc = max(val_accs)
    best_epoch = val_accs.index(best_acc) + 1
    current_epoch = len(history)
    
    # 检查最近stability_window个epoch是否稳定
    if len(val_accs) >= stability_window:
        recent_accs = val_accs[-stability_window:]
        # 计算最近窗口内的变化
        acc_range = max(recent_accs) - min(recent_accs)
        # 如果变化小于1%，认为已收敛
        if acc_range < 0.01 and current_epoch - best_epoch >= stability_window // 2:
            return True, best_epoch, best_acc, current_epoch
    
    return False, best_epoch, best_acc, current_epoch


def train_with_convergence_check(experiment, max_restarts=3):
    """训练实验并确保收敛"""
    configs = get_default_configs()
    if experiment not in configs:
        print(f"[!] 未知实验: {experiment}")
        return False
    
    config = configs[experiment]
    save_dir = Path(config.save_dir)
    history_file = save_dir / f"{'local_global_vit' if experiment == 'C' else 'vit_b16'}_exp{experiment}_history.json"
    
    print(f"\n{'='*80}")
    print(f"训练实验 {experiment} - 确保稳定收敛")
    print(f"{'='*80}")
    print(f"配置:")
    print(f"  - Epochs: {config.training.epochs}")
    print(f"  - Learning Rate: {config.training.lr}")
    print(f"  - Early Stop Patience: {config.training.early_stop_patience}")
    print(f"  - Warmup Epochs: {config.training.warmup_epochs}")
    print(f"{'='*80}\n")
    
    # 构建训练命令
    train_script = os.path.join(CURRENT_DIR, "train_optimal.py")
    cmd = [
        sys.executable,
        train_script,
        "--experiment", experiment,
        "--epochs", str(config.training.epochs),
        "--lr", str(config.training.lr),
        "--early-stop-patience", str(config.training.early_stop_patience),
        "--warmup-epochs", str(config.training.warmup_epochs),
    ]
    
    # 运行训练
    print(f"[*] 启动训练: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    # 监控训练过程
    last_check = 0
    while True:
        # 检查进程是否还在运行
        if process.poll() is not None:
            break
        
        # 每30秒检查一次收敛情况
        if time.time() - last_check > 30:
            is_converged, best_epoch, best_acc, current_epoch = check_convergence(history_file)
            if is_converged:
                print(f"\n[*] 检测到稳定收敛!")
                print(f"    - 最佳准确率: {best_acc:.4f} @ epoch {best_epoch}")
                print(f"    - 当前epoch: {current_epoch}")
                print(f"    - 训练将继续直到完成或早停触发...")
            else:
                print(f"[*] 训练进度: epoch {current_epoch}, 最佳: {best_acc:.4f} @ epoch {best_epoch}")
            last_check = time.time()
        
        time.sleep(5)
    
    # 等待进程完成
    stdout, _ = process.communicate()
    return_code = process.returncode
    
    # 最终检查收敛情况
    is_converged, best_epoch, best_acc, current_epoch = check_convergence(history_file)
    
    print(f"\n{'='*80}")
    print(f"训练完成 - 实验 {experiment}")
    print(f"{'='*80}")
    print(f"返回码: {return_code}")
    print(f"训练轮数: {current_epoch}")
    print(f"最佳准确率: {best_acc:.4f} ({best_acc:.2%}) @ epoch {best_epoch}")
    print(f"收敛状态: {'✅ 已收敛' if is_converged else '⚠️  未完全收敛'}")
    print(f"{'='*80}\n")
    
    return is_converged and return_code == 0


def main():
    import argparse
    parser = argparse.ArgumentParser(description="确保实验稳定收敛")
    parser.add_argument("--experiment", choices=["A", "B", "C", "D"], help="训练单个实验")
    parser.add_argument("--all", action="store_true", help="训练所有实验")
    args = parser.parse_args()
    
    if args.all:
        experiments = ["A", "B", "C"]
    elif args.experiment:
        experiments = [args.experiment]
    else:
        print("[!] 请指定 --experiment 或 --all")
        return
    
    results = {}
    for exp in experiments:
        results[exp] = train_with_convergence_check(exp)
    
    print("\n" + "="*80)
    print("训练总结")
    print("="*80)
    for exp, success in results.items():
        status = "✅ 成功收敛" if success else "⚠️  需要检查"
        print(f"实验 {exp}: {status}")
    print("="*80)


if __name__ == "__main__":
    main()



