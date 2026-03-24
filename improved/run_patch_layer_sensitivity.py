"""
运行 Patch Size 和 Transformer 层数敏感性分析（已优化，保证充分训练）

用法：
1. 快速测试（少量epochs）：
   python run_patch_layer_sensitivity.py --epochs 20 --n-runs 1

2. 完整分析（推荐）：
   python run_patch_layer_sensitivity.py --epochs 150 --n-runs 3
   # 默认配置：epochs=150, n_runs=3, 早停patience=60, warmup=10

3. 多次运行取平均（更稳定，默认已启用）：
   python run_patch_layer_sensitivity.py --epochs 150 --n-runs 3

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
    """运行 Patch Size 和 Transformer 层数敏感性分析"""
    script = os.path.join(CURRENT_DIR, "patch_layer_sensitivity.py")
    
    if not os.path.exists(script):
        print(f"[!] 脚本不存在: {script}")
        return
    
    print("=" * 80)
    print("Patch Size 和 Transformer 层数敏感性分析")
    print("=" * 80)
    print("\n分析的超参数：")
    print("  - Patch Size: 8x8, 16x16, 32x32")
    print("  - Transformer 层数: 6, 9, 12, 15")
    print("\n基于最优配置（实验D优化版）：")
    print("  - LocalGlobalViT架构")
    print("  - Mixup + CutMix")
    print("  - 标签平滑 (0.1)")
    print("  - 移除强数据增强")
    print("  - 学习率 1e-4")
    print("  - keep_ratio 0.1")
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
        print("\n生成的文件：")
        print("  - patch_layer_sensitivity_results.json: 原始结果")
        print("  - patch_layer_sensitivity_summary.csv: 汇总表格")
        print("  - patch_layer_heatmap.png: 热力图")
        print("  - patch_layer_sensitivity_curves.png: 敏感性曲线")
        print("  - efficiency_tradeoff.png: 效率-性能权衡图")
        print("  - patch_layer_sensitivity_report.md: 详细报告")
    except subprocess.CalledProcessError as e:
        print(f"\n[!] 分析失败，退出码: {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[!] 分析被用户中断")
        sys.exit(1)


if __name__ == "__main__":
    main()
