"""
检查敏感性分析的进度
"""
import os
import json
import glob
from pathlib import Path

def check_progress(output_dir="checkpoints/improved/hparam_sensitivity"):
    """检查敏感性分析进度"""
    # 获取脚本所在目录的父目录作为工作目录
    script_dir = Path(__file__).parent.parent
    output_path = script_dir / output_dir
    
    # 预期的配置
    expected_configs = {
        "baseline": {
            "patch_size": 16,
            "encoder_layers": 12,
            "runs": 3
        },
        "patch_size_32": {
            "patch_size": 32,
            "encoder_layers": 12,
            "runs": 3
        },
        "encoder_layers_15": {
            "patch_size": 16,
            "encoder_layers": 15,
            "runs": 3
        }
    }
    
    print("=" * 80)
    print("敏感性分析进度检查")
    print("=" * 80)
    
    all_files = glob.glob(str(output_path / "sensitivity_*.json"))
    history_files = [f for f in all_files if "history" in f]
    
    completed = {}
    for config_name, config in expected_configs.items():
        patch = config["patch_size"]
        layers = config["encoder_layers"]
        expected_runs = config["runs"]
        
        # 查找匹配的文件
        pattern = f"sensitivity_patch_size_{patch}_encoder_layers_{layers}_run*_history.json"
        matching_files = glob.glob(str(output_path / pattern))
        
        completed_runs = len(matching_files)
        status = "✓" if completed_runs >= expected_runs else f"{completed_runs}/{expected_runs}"
        
        completed[config_name] = {
            "completed": completed_runs,
            "expected": expected_runs,
            "status": status,
            "files": matching_files
        }
        
        print(f"\n{config_name}:")
        print(f"  配置: patch_size={patch}, encoder_layers={layers}")
        print(f"  完成: {status}")
        
        # 显示每个运行的详细信息
        for i, file_path in enumerate(sorted(matching_files)):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        epochs = len(data)
                        final_acc = data[-1].get("val_acc", 0)
                        print(f"    run{i}: {epochs} epochs, final val_acc={final_acc:.4f}")
            except Exception as e:
                print(f"    run{i}: 读取错误 - {e}")
    
    # 总结
    print("\n" + "=" * 80)
    total_expected = sum(c["expected"] for c in completed.values())
    total_completed = sum(c["completed"] for c in completed.values())
    if total_expected > 0:
        print(f"总进度: {total_completed}/{total_expected} 次运行完成 ({100*total_completed/total_expected:.1f}%)")
    else:
        print(f"总进度: {total_completed} 次运行完成")
    print("=" * 80)
    
    return completed

if __name__ == "__main__":
    check_progress()
