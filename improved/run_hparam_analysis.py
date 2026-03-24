"""
超参数敏感性分析一键脚本
改变Patch Size（16x16 vs 32x32）和Transformer层数（6 vs 12），记录结果变化

用法：
1. 运行超参数扫描：
   python run_hparam_analysis.py --mode sweep

2. 分析结果：
   python run_hparam_analysis.py --mode analyze

3. 一键运行（扫描+分析）：
   python run_hparam_analysis.py --mode both
"""
import argparse
import os
import subprocess
import sys


def run_sweep():
    """运行超参数扫描"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_script = os.path.join(script_dir, "train_improved_vit.py")
    
    if not os.path.exists(train_script):
        print(f"[!] 未找到训练脚本: {train_script}")
        sys.exit(1)
    
    print("=" * 80)
    print("开始超参数敏感性分析扫描")
    print("=" * 80)
    print("\n扫描配置:")
    print("  - Patch Size: 16x16, 32x32")
    print("  - Encoder Layers: 6, 12")
    print("  - 实验: A, C")
    print("=" * 80)
    
    base_cmd = [
        sys.executable,
        train_script,
        "--data-root", "../假冒",
        "--train-dir", "train_sample",  # 使用小样本快速测试
        "--val-dir", "test",
        "--image-size", "224",
        "--batch-size", "16",
        "--num-workers", "4",
        "--device", "auto",
        "--pretrained",
        "--epochs", "5",  # 快速测试用5个epoch
        "--metrics",
        "--save-dir", "../checkpoints/improved",
    ]
    
    # 检查CUDA
    try:
        import torch
        if torch.cuda.is_available():
            base_cmd.append("--use-amp")
    except:
        pass
    
    configs = [
        # (experiment, patch_size, encoder_layers, description)
        ("A", 16, 6, "实验A - Patch 16x16 - 6层"),
        ("A", 16, 12, "实验A - Patch 16x16 - 12层"),
        ("A", 32, 6, "实验A - Patch 32x32 - 6层"),
        ("A", 32, 12, "实验A - Patch 32x32 - 12层"),
        ("C", 16, 6, "实验C - Patch 16x16 - 6层"),
        ("C", 16, 12, "实验C - Patch 16x16 - 12层"),
        ("C", 32, 6, "实验C - Patch 32x32 - 6层"),
        ("C", 32, 12, "实验C - Patch 32x32 - 12层"),
    ]
    
    results = []
    for i, (exp, patch, layers, desc) in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] {desc}")
        print("-" * 80)
        
        cmd = base_cmd + [
            "--experiment", exp,
            "--patch-size", str(patch),
            "--encoder-layers", str(layers),
            "--log-file", os.path.join(
                "../checkpoints/improved",
                f"sweep_exp{exp}_patch{patch}_L{layers}_history.json"
            ),
        ]
        
        try:
            subprocess.run(cmd, check=True, cwd=script_dir)
            results.append((desc, True))
            print(f"[√] {desc} - 成功")
        except subprocess.CalledProcessError as e:
            results.append((desc, False))
            print(f"[!] {desc} - 失败，退出码: {e.returncode}")
        except KeyboardInterrupt:
            print(f"\n[!] 扫描被用户中断")
            sys.exit(1)
        except Exception as e:
            results.append((desc, False))
            print(f"[!] {desc} - 发生错误: {e}")
    
    # 总结
    print("\n" + "=" * 80)
    print("超参数扫描结果总结")
    print("=" * 80)
    for desc, success in results:
        status = "[√] 成功" if success else "[!] 失败"
        print(f"{desc:40s}: {status}")
    print("=" * 80)
    
    success_count = sum(1 for _, s in results if s)
    print(f"\n成功: {success_count}/{len(results)}")
    print(f"\n结果文件保存在: ../checkpoints/improved/sweep_*.json")
    print("\n下一步: 运行分析脚本")
    print("  python run_hparam_analysis.py --mode analyze")


def run_analyze():
    """分析超参数扫描结果"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    analyze_script = os.path.join(script_dir, "analyze_hparam_sweep.py")
    
    if not os.path.exists(analyze_script):
        print(f"[!] 未找到分析脚本: {analyze_script}")
        sys.exit(1)
    
    print("=" * 80)
    print("分析超参数敏感性扫描结果")
    print("=" * 80)
    
    cmd = [
        sys.executable,
        analyze_script,
        "--checkpoint-dir", "../checkpoints/improved",
        "--output-dir", "../checkpoints/improved/hparam_analysis",
    ]
    
    try:
        subprocess.run(cmd, check=True, cwd=script_dir)
        print("\n" + "=" * 80)
        print("[√] 分析完成！")
        print("=" * 80)
        print("\n生成的文件:")
        print("  - hparam_analysis/patch_size_sensitivity.png")
        print("  - hparam_analysis/layer_sensitivity.png")
        print("  - hparam_analysis/hparam_sweep_summary.md")
    except subprocess.CalledProcessError as e:
        print(f"[!] 分析失败，退出码: {e.returncode}")
        sys.exit(1)
    except Exception as e:
        print(f"[!] 分析过程发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="超参数敏感性分析（Patch Size & Transformer层数）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        default="sweep",
        choices=["sweep", "analyze", "both"],
        help="sweep: 运行扫描, analyze: 分析结果, both: 扫描+分析"
    )
    args = parser.parse_args()
    
    if args.mode in ["sweep", "both"]:
        run_sweep()
    
    if args.mode in ["analyze", "both"]:
        if args.mode == "analyze":
            print()  # 添加空行
        run_analyze()


if __name__ == "__main__":
    main()


