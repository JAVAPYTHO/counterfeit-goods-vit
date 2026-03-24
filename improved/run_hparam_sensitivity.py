"""
运行超参数敏感性分析（已优化，保证充分训练）

分析架构相关的超参数：
- patch_size: Patch大小（8, 16, 32）
- encoder_layers: Transformer层数（6, 9, 12, 15）

用法：
1. 快速测试（单个超参数，少量epochs）：
   python run_hparam_sensitivity.py --hparams patch_size --epochs 20 --n-runs 1

2. 完整分析（所有超参数，推荐）：
   python run_hparam_sensitivity.py --epochs 150 --n-runs 3
   # 默认配置：epochs=150, n_runs=3, 早停patience=60, warmup=10

3. 指定多个超参数：
   python run_hparam_sensitivity.py --hparams patch_size encoder_layers --epochs 150 --n-runs 3

注意：
- 完整分析默认配置已优化，保证充分训练：
  * epochs=150（充分收敛）
  * n_runs=3（稳定结果）
  * 早停patience=60（给模型足够时间）
  * warmup=10（平滑启动）
"""
import subprocess
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    """运行超参数敏感性分析"""
    script = os.path.join(CURRENT_DIR, "hparam_sensitivity_analysis.py")
    
    if not os.path.exists(script):
        print(f"[!] 脚本不存在: {script}")
        return
    
    print("=" * 80)
    print("超参数敏感性分析（架构超参数）")
    print("=" * 80)
    print("\n分析的超参数：")
    print("  - patch_size: Patch大小（8x8, 16x16, 32x32）")
    print("  - encoder_layers: Transformer层数（6, 9, 12, 15）")
    print("\n默认分析所有超参数，使用 --hparams 指定特定超参数")
    print("=" * 80)
    
    # 构建命令
    cmd = [sys.executable, script]
    
    # 添加用户指定的参数
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])
    
    print(f"\n执行命令: {' '.join(cmd)}\n")
    
    try:
        subprocess.run(cmd, cwd=CURRENT_DIR, check=True)
        print("\n" + "=" * 80)
        print("[√] 分析完成！")
        print("=" * 80)
    except subprocess.CalledProcessError as e:
        print(f"\n[!] 分析失败，退出码: {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[!] 分析被用户中断")
        sys.exit(1)


if __name__ == "__main__":
    main()
