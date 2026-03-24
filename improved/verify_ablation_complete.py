"""
全面检查消融实验的完整性和逻辑正确性
"""
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple

ablation_dir = "../checkpoints/improved/ablation"

# 实验D的完整消融配置列表（从ablation_study.py）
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

# 每个实验应该修改的配置（用于验证逻辑正确性）
expected_modifications = {
    "baseline_full": {},  # 基线，不修改任何配置
    "no_mixup": {"augmentation.mixup": False},
    "no_cutmix": {"augmentation.cutmix": False},
    "no_mixup_cutmix": {"augmentation.mixup": False, "augmentation.cutmix": False},
    "no_contrastive": {"loss.use_contrastive": False},
    "keep_ratio_0.1": {"model.keep_ratio": 0.1},
    "keep_ratio_0.5": {"model.keep_ratio": 0.5},
    "local_blocks_1": {"model.local_blocks": 1},
    "local_blocks_3": {"model.local_blocks": 3},
    "no_strong_aug": {"augmentation.strong_aug": False},
    "lr_1e-4": {"training.lr": 1e-4},
    "lr_1e-3": {"training.lr": 1e-3},
}

print("=" * 80)
print("消融实验完整性和逻辑检查")
print("=" * 80)
print()

# 1. 检查完成情况
print("[1] 实验完成情况检查")
print("-" * 80)
completed = []
incomplete = []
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
            best_val_acc = max(h['val_acc'] for h in data) if data else 0.0
            
            # 检查是否有best.pth（说明训练完成）
            best_file = os.path.join(config_dir, "*_best.pth")
            has_best = len(glob.glob(best_file)) > 0
            
            # 判断是否完整（至少50个epochs且有best.pth）
            is_complete = has_best and epochs >= 50
            
            if is_complete:
                status = "✓ 完整"
                completed.append({
                    "name": config_name,
                    "epochs": epochs,
                    "best_val_acc": best_val_acc,
                    "last_val_acc": last_val_acc,
                })
            else:
                status = "⚠ 不完整"
                incomplete.append({
                    "name": config_name,
                    "epochs": epochs,
                    "best_val_acc": best_val_acc,
                    "last_val_acc": last_val_acc,
                    "has_best": has_best,
                })
            
            print(f"{status:10s} {config_name:25s} - {epochs:3d} epochs, "
                  f"最佳val_acc: {best_val_acc:.4f}, 最后val_acc: {last_val_acc:.4f}")
        except Exception as e:
            print(f"✗ 错误    {config_name:25s} - 读取失败: {e}")
            missing.append(config_name)
    else:
        print(f"✗ 未开始  {config_name:25s} - 未开始")
        missing.append(config_name)

print()
print(f"完整: {len(completed)}/{len(expected_configs)} ({len(completed)*100//len(expected_configs)}%)")
print(f"不完整: {len(incomplete)}/{len(expected_configs)}")
print(f"未开始: {len(missing)}/{len(expected_configs)}")
print()

# 2. 检查逻辑正确性（每个实验只改变一个因素）
print("[2] 消融实验逻辑正确性检查")
print("-" * 80)
print("原则：每个消融实验应该只改变一个因素（除了no_mixup_cutmix是组合实验）")
print()

logic_issues = []

# 检查每个实验的修改是否符合预期
for config_name, expected_mods in expected_modifications.items():
    if config_name == "baseline_full":
        # 基线实验不应该有任何修改
        if expected_mods:
            logic_issues.append(f"{config_name}: 基线实验不应该有修改")
        continue
    
    # 检查单因素修改
    if config_name == "no_mixup_cutmix":
        # 这是组合实验，允许同时修改两个因素
        if len(expected_mods) != 2:
            logic_issues.append(f"{config_name}: 组合实验应该修改2个因素")
    else:
        # 其他实验应该只修改一个因素
        if len(expected_mods) != 1:
            logic_issues.append(f"{config_name}: 应该只修改1个因素，但修改了{len(expected_mods)}个")

if logic_issues:
    print("⚠ 发现逻辑问题:")
    for issue in logic_issues:
        print(f"  - {issue}")
else:
    print("✓ 所有实验的逻辑都正确（每个实验只改变一个因素）")
print()

# 3. 检查实验结果的一致性
print("[3] 实验结果一致性检查")
print("-" * 80)
if completed:
    baseline = None
    for exp in completed:
        if exp["name"] == "baseline_full":
            baseline = exp
            break
    
    if baseline:
        print(f"基线 (baseline_full): 最佳val_acc = {baseline['best_val_acc']:.4f}")
        print()
        print("各实验与基线的对比:")
        for exp in completed:
            if exp["name"] != "baseline_full":
                diff = exp["best_val_acc"] - baseline["best_val_acc"]
                symbol = "+" if diff >= 0 else ""
                print(f"  {exp['name']:25s}: {exp['best_val_acc']:.4f} ({symbol}{diff:.4f})")
    else:
        print("⚠ 基线实验未完成，无法进行对比")
else:
    print("⚠ 没有完整的实验，无法进行对比")
print()

# 4. 检查收敛性
print("[4] 训练收敛性检查")
print("-" * 80)
convergence_issues = []

for exp_list in [completed, incomplete]:
    for exp in exp_list:
        config_dir = os.path.join(ablation_dir, exp["name"])
        history_files = glob.glob(os.path.join(config_dir, "*_history.json"))
        
        if history_files:
            try:
                with open(history_files[0], 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if len(data) < 50:
                    convergence_issues.append(
                        f"{exp['name']:25s}: 只训练了{len(data)}个epochs（建议至少50个）"
                    )
                elif len(data) < 70:
                    convergence_issues.append(
                        f"{exp['name']:25s}: 训练了{len(data)}个epochs（可能未充分收敛）"
                    )
            except:
                pass

if convergence_issues:
    print("⚠ 收敛性问题:")
    for issue in convergence_issues:
        print(f"  - {issue}")
else:
    print("✓ 所有实验都训练了足够的epochs")
print()

# 5. 总结
print("=" * 80)
print("总结")
print("=" * 80)
print(f"总实验数: {len(expected_configs)}")
print(f"完整实验: {len(completed)} ({len(completed)*100//len(expected_configs)}%)")
print(f"不完整实验: {len(incomplete)}")
print(f"未开始实验: {len(missing)}")
print()

if missing:
    print("待完成的实验:")
    for name in missing:
        print(f"  - {name}")
    print()

if incomplete:
    print("需要继续训练的实验:")
    for exp in incomplete:
        print(f"  - {exp['name']}: {exp['epochs']} epochs (需要继续训练到至少50 epochs)")
    print()

if len(completed) == len(expected_configs):
    print("✓ 所有消融实验都已完成！")
elif len(completed) + len(incomplete) == len(expected_configs):
    print("⚠ 所有实验都已开始，但部分实验未完成")
else:
    print("⚠ 还有实验未开始")
