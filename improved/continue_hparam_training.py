"""
继续未完成的超参数敏感性分析训练

自动检测未完成的训练任务并继续训练
"""
import json
import os
import subprocess
import sys
import re
from pathlib import Path

def parse_history_filename(filename):
    """解析历史文件名，提取配置信息"""
    # sensitivity_patch_size_16_encoder_layers_15_run0_history.json
    pattern = r'sensitivity_patch_size_(\d+)_encoder_layers_(\d+)_run(\d+)_history\.json'
    match = re.match(pattern, filename)
    if match:
        patch_size = int(match.group(1))
        encoder_layers = int(match.group(2))
        run_id = int(match.group(3))
        return {
            'patch_size': patch_size,
            'encoder_layers': encoder_layers,
            'run_id': run_id,
            'filename': filename
        }
    return None

def check_early_stop(history, patience=30, min_delta=0.0001):
    """检查是否满足早停条件"""
    if not history or len(history) < patience + 1:
        return False
    
    val_accs = [h.get('val_acc', 0) for h in history]
    best_acc = max(val_accs)
    best_epoch = val_accs.index(best_acc) + 1
    
    for i in range(best_epoch, len(val_accs)):
        if i + patience <= len(val_accs):
            window = val_accs[i:i+patience]
            if all(acc < best_acc + min_delta for acc in window):
                return True
    return False

def check_training_status(history_file, target_epochs=150, patience=30, min_delta=0.0001):
    """检查训练状态和早停条件"""
    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        if isinstance(history, list) and len(history) > 0:
            last_epoch = history[-1].get('epoch', 0)
            early_stopped = check_early_stop(history, patience, min_delta)
            return {
                'completed': last_epoch >= target_epochs,
                'early_stopped': early_stopped,
                'current_epoch': last_epoch,
                'target_epochs': target_epochs,
                'last_val_acc': history[-1].get('val_acc', 0)
            }
    except Exception as e:
        print(f"[!] 无法读取 {history_file}: {e}")
    return None

def continue_training(config_info, history_dir, data_root="../假冒", train_dir="train", val_dir="test", epochs=150):
    """继续单个配置的训练"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_script = os.path.join(script_dir, "train_improved_vit.py")
    history_file = os.path.join(history_dir, config_info['filename'])
    
    # 构建训练命令（与hparam_sensitivity_analysis.py保持一致）
    cmd = [
        sys.executable,
        train_script,
        "--data-root", data_root,
        "--train-dir", train_dir,
        "--val-dir", val_dir,
        "--experiment", "D",  # 使用实验D（LocalGlobalViT）
        "--lr", "1e-4",
        "--keep-ratio", "0.1",
        "--label-smoothing", "0.1",
        "--mixup-alpha", "0.8",
        "--cutmix-alpha", "1.0",
        "--weight-decay", "1e-4",
        "--patch-size", str(config_info['patch_size']),
        "--encoder-layers", str(config_info['encoder_layers']),
        "--epochs", str(epochs),
        "--warmup-epochs", "10",
        "--pretrained",
        "--use-amp",
        "--compile",
        "--metrics",
        "--early-stop",
        "--early-stop-patience", "30",
        "--early-stop-min-delta", "0.0001",
        "--no-save-model",
        "--save-dir", history_dir,
        "--seed", str(42 + config_info['run_id']),
        "--log-file", history_file,
        "--no-strong-aug",
    ]
    
    # 自动优化batch_size和num_workers
    try:
        import torch
        if torch.cuda.is_available():
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if gpu_memory_gb >= 23:
                cmd.extend(["--batch-size", "128"])
            elif gpu_memory_gb >= 16:
                cmd.extend(["--batch-size", "64"])
            else:
                cmd.extend(["--batch-size", "48"])
    except:
        pass
    
    cpu_count = os.cpu_count() or 4
    if cpu_count >= 32:
        cmd.extend(["--num-workers", "12"])
    elif cpu_count >= 16:
        cmd.extend(["--num-workers", "10"])
    elif cpu_count >= 8:
        cmd.extend(["--num-workers", "8"])
    else:
        cmd.extend(["--num-workers", "6"])
    
    print(f"\n{'='*80}")
    print(f"继续训练: {config_info['filename']}")
    print(f"配置: patch_size={config_info['patch_size']}, encoder_layers={config_info['encoder_layers']}, run={config_info['run_id']}")
    print(f"{'='*80}")
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            cwd=script_dir,
            timeout=3600 * 2  # 2小时超时
        )
        print(f"[√] 训练完成: {config_info['filename']}")
        return True
    except subprocess.TimeoutExpired:
        print(f"[!] 训练超时: {config_info['filename']}")
        return False
    except subprocess.CalledProcessError as e:
        print(f"[!] 训练失败: {config_info['filename']}, 退出码: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n[!] 训练被用户中断: {config_info['filename']}")
        return False

def main():
    history_dir = "../checkpoints/improved/hparam_sensitivity"
    history_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), history_dir))
    
    if not os.path.exists(history_dir):
        print(f"[!] 历史文件目录不存在: {history_dir}")
        return
    
    # 查找所有历史文件
    history_files = [f for f in os.listdir(history_dir) if f.endswith('_history.json')]
    
    if not history_files:
        print("[!] 未找到历史文件")
        return
    
    # 检查每个训练的状态
    incomplete_trainings = []
    early_stopped_trainings = []
    print("检查训练状态和早停条件...")
    print("=" * 80)
    
    for filename in sorted(history_files):
        config_info = parse_history_filename(filename)
        if config_info is None:
            continue
        
        history_file = os.path.join(history_dir, filename)
        status = check_training_status(history_file, target_epochs=150, patience=30, min_delta=0.0001)
        
        if status:
            if status['early_stopped']:
                early_stopped_trainings.append({
                    **config_info,
                    'status': status
                })
                print(f"{filename}: ✓ 已满足早停条件，跳过训练")
            elif not status['completed']:
                incomplete_trainings.append({
                    **config_info,
                    'status': status
                })
                print(f"{filename}: {status['current_epoch']}/150 epochs, "
                      f"最后验证准确率: {status['last_val_acc']:.4f}, 未满足早停条件，需要继续训练")
    
    print("=" * 80)
    
    if early_stopped_trainings:
        print(f"\n已满足早停条件的训练（跳过）: {len(early_stopped_trainings)} 个")
    
    if not incomplete_trainings:
        print("[√] 所有需要训练的任务都已完成或已满足早停条件！")
        return
    
    print(f"\n找到 {len(incomplete_trainings)} 个未完成且未满足早停条件的训练任务")
    print("开始继续训练...\n")
    
    # 继续每个未完成的训练
    for training in incomplete_trainings:
        success = continue_training(training, history_dir)
        if not success:
            print(f"[!] 训练失败，跳过: {training['filename']}")
    
    print("\n" + "=" * 80)
    print("所有训练任务处理完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
