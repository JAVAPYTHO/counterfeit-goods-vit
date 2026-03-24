"""
训练监控和日志系统
支持TensorBoard、CSV日志、实时GPU监控
"""
import os
import json
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
import csv

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None  # type: ignore
    print("[!] TensorBoard未安装，将跳过TensorBoard日志")
    print("[!] 安装TensorBoard: pip install tensorboard")

import torch
import numpy as np


class TrainingMonitor:
    """训练监控器"""
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        use_tensorboard: bool = True,
        use_csv: bool = True,
        monitor_gpu: bool = True,
    ):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        self.use_csv = use_csv
        self.monitor_gpu = monitor_gpu
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # TensorBoard writer
        self.writer = None
        if self.use_tensorboard and TENSORBOARD_AVAILABLE and SummaryWriter is not None:
            tb_dir = os.path.join(log_dir, "tensorboard", experiment_name)
            os.makedirs(tb_dir, exist_ok=True)
            self.writer = SummaryWriter(tb_dir)
            print(f"[*] TensorBoard日志目录: {tb_dir}")
            print(f"[*] 查看日志: tensorboard --logdir {os.path.dirname(tb_dir)}")
        
        # CSV日志
        self.csv_path = None
        self.csv_writer = None
        if self.use_csv:
            self.csv_path = os.path.join(log_dir, f"{experiment_name}_training_log.csv")
            csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(csv_file)
            # 写入表头
            headers = [
                'epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc',
                'learning_rate', 'epoch_time', 'gpu_memory_mb', 'gpu_utilization'
            ]
            self.csv_writer.writerow(headers)
            csv_file.flush()
            self.csv_file = csv_file
        
        # GPU监控
        self.gpu_stats = []
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'epoch_time': [],
        }
        
        self.start_time = time.time()
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        learning_rate: float,
        epoch_time: float,
    ):
        """记录一个epoch的训练结果"""
        # 记录到历史
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        self.history['learning_rate'].append(learning_rate)
        self.history['epoch_time'].append(epoch_time)
        
        # TensorBoard日志
        if self.writer:
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            self.writer.add_scalar('LearningRate', learning_rate, epoch)
            self.writer.add_scalar('Time/Epoch', epoch_time, epoch)
        
        # GPU统计
        gpu_memory_mb = 0.0
        gpu_utilization = 0.0
        
        if self.monitor_gpu and torch.cuda.is_available():
            gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
            torch.cuda.reset_peak_memory_stats()
            
            # 获取GPU利用率（通过nvidia-smi）
            try:
                import subprocess
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                    capture_output=True,
                    text=True,
                    timeout=1
                )
                if result.returncode == 0:
                    gpu_utilization = float(result.stdout.strip())
            except:
                pass
            
            if self.writer:
                self.writer.add_scalar('GPU/Memory_MB', gpu_memory_mb, epoch)
                self.writer.add_scalar('GPU/Utilization', gpu_utilization, epoch)
        
        # CSV日志
        if self.csv_writer:
            self.csv_writer.writerow([
                epoch, train_loss, train_acc, val_loss, val_acc,
                learning_rate, epoch_time, gpu_memory_mb, gpu_utilization
            ])
            self.csv_file.flush()
    
    def log_hyperparameters(self, hyperparams: Dict[str, Any]):
        """记录超参数"""
        if self.writer:
            self.writer.add_hparams(hyperparams, {})
        
        # 保存为JSON
        hparam_path = os.path.join(self.log_dir, f"{self.experiment_name}_hyperparams.json")
        with open(hparam_path, 'w', encoding='utf-8') as f:
            json.dump(hyperparams, f, ensure_ascii=False, indent=2)
    
    def log_model_graph(self, model: torch.nn.Module, input_shape: tuple):
        """记录模型结构图（TensorBoard）"""
        if self.writer:
            try:
                dummy_input = torch.randn(1, *input_shape).to(next(model.parameters()).device)
                self.writer.add_graph(model, dummy_input)
            except Exception as e:
                print(f"[!] 无法记录模型图: {e}")
    
    def log_images(self, tag: str, images: torch.Tensor, epoch: int, n_images: int = 8):
        """记录图像（TensorBoard）"""
        if self.writer:
            # 限制图像数量
            images_to_log = images[:n_images]
            self.writer.add_images(tag, images_to_log, epoch)
    
    def log_gradients(self, model: torch.nn.Module, epoch: int):
        """记录梯度（TensorBoard）"""
        if self.writer:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    self.writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
                    self.writer.add_histogram(f'Weights/{name}', param.data, epoch)
    
    def get_best_epoch(self) -> int:
        """获取最佳验证准确率对应的epoch"""
        if len(self.history['val_acc']) == 0:
            return 0
        return int(np.argmax(self.history['val_acc']) + 1)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if len(self.history['val_acc']) == 0:
            return {}
        
        total_time = time.time() - self.start_time
        
        return {
            'experiment_name': self.experiment_name,
            'total_epochs': len(self.history['val_acc']),
            'best_val_acc': max(self.history['val_acc']),
            'best_epoch': self.get_best_epoch(),
            'final_train_acc': self.history['train_acc'][-1],
            'final_val_acc': self.history['val_acc'][-1],
            'total_time_seconds': total_time,
            'avg_epoch_time': np.mean(self.history['epoch_time']),
        }
    
    def save_summary(self, filepath: Optional[str] = None):
        """保存训练摘要"""
        summary = self.get_summary()
        
        if filepath is None:
            filepath = os.path.join(self.log_dir, f"{self.experiment_name}_summary.json")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"[*] 训练摘要已保存: {filepath}")
    
    def close(self):
        """关闭监控器"""
        if self.writer:
            self.writer.close()
        
        if self.csv_file:
            self.csv_file.close()
        
        print(f"[*] 训练监控器已关闭")


class GPUMonitor:
    """GPU监控器（集成到训练过程中）"""
    
    def __init__(self, device_id: int = 0, interval: float = 1.0):
        self.device_id = device_id
        self.interval = interval
        self.monitoring = False
        self.stats_history = []
    
    def start_monitoring(self):
        """开始监控"""
        self.monitoring = True
        self.stats_history = []
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
    
    def get_gpu_stats(self) -> Dict[str, float]:
        """获取当前GPU统计信息"""
        if not torch.cuda.is_available():
            return {}
        
        stats = {}
        
        # PyTorch统计
        stats['memory_allocated_mb'] = torch.cuda.memory_allocated(self.device_id) / (1024 ** 2)
        stats['memory_reserved_mb'] = torch.cuda.memory_reserved(self.device_id) / (1024 ** 2)
        stats['memory_max_allocated_mb'] = torch.cuda.max_memory_allocated(self.device_id) / (1024 ** 2)
        
        # nvidia-smi统计
        try:
            import subprocess
            result = subprocess.run(
                [
                    'nvidia-smi',
                    f'--id={self.device_id}',
                    '--query-gpu=utilization.gpu,utilization.memory,temperature.gpu',
                    '--format=csv,noheader,nounits'
                ],
                capture_output=True,
                text=True,
                timeout=1
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(', ')
                if len(parts) >= 3:
                    stats['gpu_utilization'] = float(parts[0])
                    stats['memory_utilization'] = float(parts[1])
                    stats['temperature'] = float(parts[2])
        except:
            pass
        
        return stats
    
    def log_stats(self):
        """记录当前统计信息"""
        if self.monitoring:
            stats = self.get_gpu_stats()
            stats['timestamp'] = time.time()
            self.stats_history.append(stats)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取GPU使用摘要"""
        if len(self.stats_history) == 0:
            return {}
        
        gpu_utils = [s.get('gpu_utilization', 0) for s in self.stats_history if 'gpu_utilization' in s]
        memory_utils = [s.get('memory_utilization', 0) for s in self.stats_history if 'memory_utilization' in s]
        temps = [s.get('temperature', 0) for s in self.stats_history if 'temperature' in s]
        
        return {
            'avg_gpu_utilization': np.mean(gpu_utils) if gpu_utils else 0,
            'max_gpu_utilization': np.max(gpu_utils) if gpu_utils else 0,
            'avg_memory_utilization': np.mean(memory_utils) if memory_utils else 0,
            'max_memory_utilization': np.max(memory_utils) if memory_utils else 0,
            'avg_temperature': np.mean(temps) if temps else 0,
            'max_temperature': np.max(temps) if temps else 0,
            'max_memory_allocated_mb': max([s.get('memory_max_allocated_mb', 0) for s in self.stats_history]),
        }


if __name__ == "__main__":
    # 测试代码
    monitor = TrainingMonitor(
        log_dir="../logs",
        experiment_name="test_experiment",
        use_tensorboard=True,
        use_csv=True,
    )
    
    # 模拟训练过程
    for epoch in range(1, 6):
        train_loss = 1.0 - epoch * 0.1
        train_acc = epoch * 0.15
        val_loss = 1.2 - epoch * 0.12
        val_acc = epoch * 0.14
        lr = 3e-4 * (0.9 ** epoch)
        epoch_time = 10.0
        
        monitor.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time)
        time.sleep(0.1)
    
    summary = monitor.get_summary()
    print("\n训练摘要:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    
    monitor.save_summary()
    monitor.close()



