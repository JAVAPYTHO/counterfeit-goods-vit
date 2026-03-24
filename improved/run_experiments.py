"""
运行所有实验（A/B/C）并生成对比分析
"""
import subprocess
import sys
import os
from pathlib import Path

def run_experiment(experiment: str, pretrained: bool = True, epochs: int = 50):
    """运行单个实验"""
    print(f"\n{'='*80}")
    print(f"开始训练实验 {experiment}")
    print(f"{'='*80}\n")
    
    cmd = [
        sys.executable,
        "train_improved_vit.py",
        "--experiment", experiment,
        "--epochs", str(epochs),
        "--pretrained" if pretrained else "",
        "--use-amp",
        "--metrics",
        "--plot",
        "--early-stop",
        "--early-stop-patience", "10",
        "--warmup-epochs", "5",
    ]
    
    # 实验B的特殊参数
    if experiment == "B":
        cmd.extend([
            "--mixup-alpha", "0.8",
            "--cutmix-alpha", "1.0",
        ])
    
    # 实验C的特殊参数
    if experiment == "C":
        cmd.extend([
            "--keep-ratio", "0.25",
            "--local-blocks", "2",
        ])
    
    # 移除空字符串
    cmd = [c for c in cmd if c]
    
    try:
        result = subprocess.run(cmd, check=True, cwd=Path(__file__).parent)
        print(f"\n✅ 实验 {experiment} 训练完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 实验 {experiment} 训练失败: {e}")
        return False

def main():
    import argparse
    parser = argparse.ArgumentParser(description="运行所有实验并生成对比分析")
    parser.add_argument("--experiments", nargs="+", choices=["A", "B", "C"], 
                       default=["A", "B", "C"], help="要运行的实验")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--pretrained", action="store_true", default=True, help="使用预训练权重")
    parser.add_argument("--skip-training", action="store_true", help="跳过训练，只生成对比分析")
    args = parser.parse_args()
    
    if not args.skip_training:
        # 运行训练
        results = {}
        for exp in args.experiments:
            success = run_experiment(exp, args.pretrained, args.epochs)
            results[exp] = success
    
    # 生成对比分析
    print(f"\n{'='*80}")
    print("生成对比分析")
    print(f"{'='*80}\n")
    
    try:
        subprocess.run(
            [sys.executable, "analyze_training_results.py"],
            check=True,
            cwd=Path(__file__).parent
        )
        print("\n✅ 对比分析完成")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 对比分析失败: {e}")

if __name__ == "__main__":
    main()



