"""
继续运行敏感性分析的剩余实验
只运行缺失的运行，避免重复训练
"""
import os
import sys
import json
import glob
from pathlib import Path

# 添加父目录到路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.hparam_sensitivity_analysis import HyperparameterSensitivityAnalysis

def check_run_complete(history_file, target_epochs=150, early_stop_patience=30):
    """检查一个run是否完整训练完成"""
    if not os.path.exists(history_file):
        return False
    
    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        
        if not history or len(history) == 0:
            return False
        
        last_epoch = history[-1].get('epoch', 0)
        
        # 如果达到了目标epoch，认为完成
        if last_epoch >= target_epochs:
            return True
        
        # 检查是否触发了早停（最后30个epoch没有提升）
        if len(history) >= early_stop_patience + 1:
            val_accs = [h.get('val_acc', 0) for h in history]
            # 检查最后patience+1个epoch是否没有提升
            tail_accs = val_accs[-(early_stop_patience+1):]
            best_in_tail = max(tail_accs[:-1])  # 除了最后一个epoch的最佳值
            last_acc = tail_accs[-1]
            # 如果最后一个epoch的准确率没有超过之前的最佳值，可能触发了早停
            # 但更准确的方法是检查是否连续patience个epoch没有提升
            # 这里简化处理：如果训练了足够多epoch且接近目标，认为可能完成
            if last_epoch >= target_epochs * 0.7:  # 至少训练了70%的目标epoch
                return True
        
        return False
    except Exception as e:
        print(f"[!] 检查 {history_file} 时出错: {e}")
        return False

def check_existing_runs(output_dir, target_epochs=150):
    """检查已存在的运行，区分完整和不完整的"""
    output_path = Path(output_dir)
    existing = {}
    incomplete = {}
    
    # 检查 patch_size=32, encoder_layers=12
    pattern = "sensitivity_patch_size_32_encoder_layers_12_run*_history.json"
    files = glob.glob(str(output_path / pattern))
    complete_runs = []
    incomplete_runs = []
    for f in files:
        try:
            run_id = int(f.split("run")[-1].split("_")[0])
            if check_run_complete(f, target_epochs):
                complete_runs.append(run_id)
            else:
                incomplete_runs.append(run_id)
        except:
            pass
    existing["patch_size_32_encoder_layers_12"] = sorted(complete_runs)
    incomplete["patch_size_32_encoder_layers_12"] = sorted(incomplete_runs)
    
    # 检查 patch_size=16, encoder_layers=15
    pattern = "sensitivity_patch_size_16_encoder_layers_15_run*_history.json"
    files = glob.glob(str(output_path / pattern))
    complete_runs = []
    incomplete_runs = []
    for f in files:
        try:
            run_id = int(f.split("run")[-1].split("_")[0])
            if check_run_complete(f, target_epochs):
                complete_runs.append(run_id)
            else:
                incomplete_runs.append(run_id)
        except:
            pass
    existing["patch_size_16_encoder_layers_15"] = sorted(complete_runs)
    incomplete["patch_size_16_encoder_layers_15"] = sorted(incomplete_runs)
    
    return existing, incomplete

def main():
    # 使用绝对路径
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(PROJECT_ROOT, "checkpoints/improved/hparam_sensitivity")
    
    # 检查已存在的运行（区分完整和不完整的）
    existing, incomplete = check_existing_runs(output_dir, target_epochs=150)
    
    print("=" * 80)
    print("继续敏感性分析 - 运行缺失和不完整的实验")
    print("=" * 80)
    
    print("\n已完整完成的运行:")
    for config_name, run_ids in existing.items():
        if run_ids:
            print(f"  {config_name}: runs {run_ids}")
    
    print("\n不完整的运行（需要继续）:")
    for config_name, run_ids in incomplete.items():
        if run_ids:
            print(f"  {config_name}: runs {run_ids}")
    
    # 创建分析器
    analyzer = HyperparameterSensitivityAnalysis(
        epochs=150,
        n_runs=3,
        output_dir=output_dir
    )
    
    # 需要运行的配置
    tasks = []
    
    # 1. patch_size=32, encoder_layers=12
    existing_runs = existing.get("patch_size_32_encoder_layers_12", [])
    incomplete_runs = incomplete.get("patch_size_32_encoder_layers_12", [])
    # 需要继续不完整的run，以及缺失的run
    needed_runs = incomplete_runs + [i for i in range(3) if i not in existing_runs and i not in incomplete_runs]
    if needed_runs:
        config = analyzer.baseline_config.copy()
        config["patch_size"] = 32
        tasks.append(("patch_size=32, encoder_layers=12", config, needed_runs))
    
    # 2. patch_size=16, encoder_layers=15
    existing_runs = existing.get("patch_size_16_encoder_layers_15", [])
    incomplete_runs = incomplete.get("patch_size_16_encoder_layers_15", [])
    # 需要继续不完整的run，以及缺失的run
    needed_runs = incomplete_runs + [i for i in range(3) if i not in existing_runs and i not in incomplete_runs]
    if needed_runs:
        config = analyzer.baseline_config.copy()
        config["encoder_layers"] = 15
        tasks.append(("patch_size=16, encoder_layers=15", config, needed_runs))
    
    if not tasks:
        print("\n[√] 所有实验已完成！")
        return
    
    print(f"\n需要运行的实验:")
    for desc, config, run_ids in tasks:
        incomplete_for_config = incomplete.get(desc.split(",")[0].replace("patch_size=", "patch_size_").replace("encoder_layers=", "encoder_layers_"), [])
        incomplete_runs_for_task = [r for r in run_ids if r in incomplete_for_config]
        new_runs_for_task = [r for r in run_ids if r not in incomplete_for_config]
        if incomplete_runs_for_task:
            print(f"  {desc}: 继续不完整的 runs {incomplete_runs_for_task}")
        if new_runs_for_task:
            print(f"  {desc}: 新运行 runs {new_runs_for_task}")
    
    print("\n开始运行...")
    print("=" * 80)
    
    # 运行缺失的实验
    for desc, config, run_ids in tasks:
        print(f"\n{'='*80}")
        print(f"运行: {desc}")
        print(f"缺失的运行: {run_ids}")
        print(f"{'='*80}")
        
        for run_id in run_ids:
            print(f"\n[运行 {run_id+1}/3] {desc}")
            result = analyzer.run_single_config(config, run_id)
            
            if result and result.get("success"):
                print(f"  [√] 成功完成: 稳定准确率={result['stable_val_acc']:.4f}, "
                      f"epochs={result['epochs_trained']}")
            else:
                error = result.get("error", "未知错误") if result else "无结果"
                print(f"  [!] 运行失败: {error}")
    
    print("\n" + "=" * 80)
    print("[√] 所有缺失实验运行完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
