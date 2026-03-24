"""检查消融实验完成情况"""
import json
import os
import glob
from pathlib import Path

ablation_dir = "../checkpoints/improved/ablation"

# 实验D的完整消融配置列表
expected_configs = [
    "baseline_full",
    "no_mixup",
    "no_cutmix",
    "no_mixup_cutmix",
    "no_contrastive",
    "keep_ratio_0.1",
    "keep_ratio_0.5",
    "local_blocks_1",
    "local_blocks_3",
    "no_strong_aug",
    "lr_1e-4",
    "lr_1e-3",
]

print("=" * 80)
print("实验D消融实验完成情况")
print("=" * 80)

completed = []
missing = []

for config_name in expected_configs:
    config_dir = os.path.join(ablation_dir, config_name)
    history_files = glob.glob(os.path.join(config_dir, "*_history.json"))
    
    if history_files:
        try:
            with open(history_files[0], 'r', encoding='utf-8') as f:
                data = json.load(f)
            epochs = len(data)
            last_epoch = data[-1]['epoch'] if data else 0
            last_val_acc = data[-1]['val_acc'] if data else 0.0
            
            # 检查是否有best.pth（说明训练完成）
            best_file = os.path.join(config_dir, "*_best.pth")
            has_best = len(glob.glob(best_file)) > 0
            
            status = "✓" if has_best and epochs > 50 else "⚠"
            completed.append({
                "name": config_name,
                "epochs": epochs,
                "last_epoch": last_epoch,
                "last_val_acc": last_val_acc,
                "has_best": has_best,
            })
            print(f"{status} {config_name:25s} - {epochs:3d} epochs, 最后val_acc: {last_val_acc:.4f}")
        except Exception as e:
            print(f"✗ {config_name:25s} - 读取失败: {e}")
            missing.append(config_name)
    else:
        print(f"✗ {config_name:25s} - 未开始")
        missing.append(config_name)

print("\n" + "=" * 80)
print(f"已完成: {len(completed)}/{len(expected_configs)} ({len(completed)*100//len(expected_configs)}%)")
print(f"剩余: {len(missing)} 个实验")
print("=" * 80)

if missing:
    print("\n待完成的实验:")
    for name in missing:
        print(f"  - {name}")
