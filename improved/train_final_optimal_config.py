"""
训练最终最优配置模型（基于消融实验结果）

最优配置组合（基于消融实验结果）：
- LocalGlobalViT架构（实验D）
- Mixup + CutMix（保留，有效）
- 标签平滑（保留）
- 移除强数据增强（no_strong_aug表现更好）
- 移除对比损失（no_contrastive表现更好）
- 学习率改为1e-4（lr_1e-4表现最好）
- keep_ratio改为0.1（可选）

预期性能：
- 稳定准确率：~94.4%（比实验D提升1.7%）
- 最佳准确率：~97%
"""
import subprocess
import sys
import os
from pathlib import Path

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main():
    """训练最终最优配置模型"""
    print("=" * 80)
    print("训练最终最优配置模型（基于消融实验结果）")
    print("=" * 80)
    print("\n最优配置（基于消融实验结果）：")
    print("  ✅ LocalGlobalViT架构（实验D）")
    print("  ✅ Mixup + CutMix（保留，有效）")
    print("  ✅ 标签平滑（保留，0.1）")
    print("  ❌ 移除强数据增强（no_strong_aug表现更好）")
    print("  ❌ 移除对比损失（no_contrastive表现更好）")
    print("  ✅ 学习率改为1e-4（lr_1e-4表现最好）")
    print("  ✅ keep_ratio改为0.1（keep_ratio_0.1表现更好）")
    print("\n预期性能：")
    print("  - 稳定准确率：~94.4%（比实验D提升1.7%）")
    print("  - 最佳准确率：~97%")
    print("=" * 80)
    
    # 检查训练脚本是否存在
    train_script = os.path.join(CURRENT_DIR, "train_improved_vit.py")
    if not os.path.exists(train_script):
        print(f"[!] 训练脚本不存在: {train_script}")
        return
    
    # 构建训练命令
    save_dir = "../checkpoints/improved/final_optimal_config"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # 检查是否有现有的checkpoint可以恢复
    checkpoint_path = os.path.join(save_dir, "local_global_vit_expD_best.pth")
    resume_training = os.path.exists(checkpoint_path)
    
    if resume_training:
        print(f"\n[*] 发现现有checkpoint: {checkpoint_path}")
        print("[*] 将从checkpoint继续训练，增加epochs以确保充分收敛")
        
        # 读取当前训练历史，分析训练状态
        history_file = os.path.join(save_dir, "local_global_vit_expD_history.json")
        if os.path.exists(history_file):
            try:
                import json
                with open(history_file, 'r') as f:
                    history = json.load(f)
                if history:
                    current_epochs = len(history)
                    best_val_acc = max([h['val_acc'] for h in history])
                    best_epoch = next(i for i, h in enumerate(history) if h['val_acc'] == best_val_acc) + 1
                    last_val_acc = history[-1]['val_acc']
                    last_train_loss = history[-1]['train_loss']
                    last_val_loss = history[-1]['val_loss']
                    
                    print("\n当前训练状态分析：")
                    print(f"  - 已训练: {current_epochs} epochs")
                    print(f"  - 最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%) (epoch {best_epoch})")
                    print(f"  - 最后验证准确率: {last_val_acc:.4f} ({last_val_acc*100:.2f}%)")
                    print(f"  - 训练损失: {last_train_loss:.4f}")
                    print(f"  - 验证损失: {last_val_loss:.4f}")
                    
                    # 分析最后30个epoch的稳定性
                    if len(history) >= 30:
                        import numpy as np
                        last_30 = history[-30:]
                        val_accs = [h['val_acc'] for h in last_30]
                        std_val_acc = np.std(val_accs)
                        mean_val_acc = np.mean(val_accs)
                        print(f"  - 最后30个epoch: 均值={mean_val_acc:.4f}, 标准差={std_val_acc:.4f}")
                        
                        if std_val_acc < 0.01:
                            print("  - 状态: ✓ 收敛非常稳定")
                        elif std_val_acc < 0.015:
                            print("  - 状态: ⚠ 基本收敛，但仍有小幅波动")
                        else:
                            print("  - 状态: ⚠ 收敛不够稳定，需要继续训练")
            except Exception as e:
                print(f"[!] 无法读取训练历史: {e}")
        
        print("\n优化策略：")
        print("  ✓ 增加总epochs到400，给模型更多训练时间")
        print("  ✓ 增加早停patience到60，避免过早停止")
        print("  ✓ 降低min_delta到0.0001，能检测到微小的性能提升")
        print("  ✓ 使用CosineAnnealingLR，学习率会平滑衰减到接近0")
    
    # 充分收敛的配置参数
    total_epochs = 400  # 增加总epochs，确保充分收敛
    warmup_epochs = 10  # 增加warmup epochs，让学习率更平滑
    early_stop_patience = 60  # 增加早停patience，给模型更多时间找到最优解
    early_stop_min_delta = 0.0001  # 更小的min_delta，检测微小的改进
    
    cmd = [
        sys.executable,
        train_script,
        "--experiment", "D",  # 使用实验D（LocalGlobalViT + Mixup/CutMix）
        "--no-strong-aug",  # 禁用强数据增强
        "--lr", "1e-4",  # 学习率1e-4
        "--keep-ratio", "0.1",  # keep_ratio=0.1
        "--label-smoothing", "0.1",  # 标签平滑0.1
        "--epochs", str(total_epochs),  # 训练足够多的epochs确保充分收敛
        "--warmup-epochs", str(warmup_epochs),  # Warmup epochs
        "--pretrained",
        "--use-amp",
        "--metrics",
        "--plot",
        "--early-stop",
        "--early-stop-patience", str(early_stop_patience),  # 增加patience，给模型更多时间收敛
        "--early-stop-min-delta", str(early_stop_min_delta),  # 更小的min_delta，检测微小改进
        "--save-dir", save_dir,
    ]
    
    # 如果存在checkpoint，添加resume参数
    if resume_training:
        cmd.extend(["--resume", checkpoint_path])
        # 读取当前训练历史，获取已训练的epochs
        history_file = os.path.join(save_dir, "local_global_vit_expD_history.json")
        current_epochs = 0
        if os.path.exists(history_file):
            try:
                import json
                with open(history_file, 'r') as f:
                    history = json.load(f)
                if history:
                    current_epochs = len(history)
            except:
                pass
        
        print(f"\n[*] 将从checkpoint继续训练")
        if current_epochs > 0:
            print(f"[*] 当前已训练: {current_epochs} epochs")
            print(f"[*] 目标总epochs: {total_epochs}")
            print(f"[*] 还需训练: {max(0, total_epochs - current_epochs)} epochs")
        else:
            print(f"[*] 目标总epochs: {total_epochs}")
        print(f"[*] 早停patience: {early_stop_patience} epochs")
        print(f"[*] 早停min_delta: {early_stop_min_delta}")
        print(f"[*] 配置说明：")
        print(f"    - 总epochs设置为{total_epochs}，确保充分收敛")
        print(f"    - 早停patience设置为{early_stop_patience}，避免过早停止")
        print(f"    - min_delta设置为{early_stop_min_delta}，能检测到微小的性能提升")
    else:
        print(f"[*] 从头开始训练")
        print(f"[*] 目标总epochs: {total_epochs}")
        print(f"[*] Warmup epochs: {warmup_epochs}")
        print(f"[*] 早停patience: {early_stop_patience} epochs")
    
    # 注意：不使用 --use-contrastive-loss，所以对比损失默认禁用
    
    print("\n训练命令：")
    print(" ".join(cmd))
    print("\n" + "=" * 80)
    
    # 确认训练
    if sys.stdin.isatty():
        print("\n是否开始训练？(y/n): ", end="")
        response = input().strip().lower()
        if response != 'y':
            print("[*] 取消训练")
            return
    else:
        print("\n[*] 非交互模式，自动开始训练...")
    
    print("\n[*] 开始训练...")
    try:
        subprocess.run(cmd, cwd=CURRENT_DIR, check=True)
        print("\n" + "=" * 80)
        print("[√] 训练完成！")
        print("=" * 80)
        print(f"\n结果保存在：{save_dir}")
        print("请检查稳定准确率是否达到预期（~94.4%）")
    except subprocess.CalledProcessError as e:
        print(f"\n[!] 训练失败，退出码: {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[!] 训练被用户中断")
        sys.exit(1)


if __name__ == "__main__":
    main()
