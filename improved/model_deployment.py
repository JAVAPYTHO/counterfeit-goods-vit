"""
模型部署工具：ONNX导出、量化、优化
支持模型转换、量化、性能测试等功能
"""
import argparse
import os
import sys
import time
from typing import Optional, Tuple, Dict
import numpy as np

import torch
import torch.nn as nn
import torch.onnx
from torch.quantization import quantize_dynamic, quantize_fx
import onnx
import onnxruntime as ort
from PIL import Image
import torchvision.transforms as transforms

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.models.model_local_vit import LocalGlobalViT
from improved.train_improved_vit import build_transforms


class ModelDeployment:
    """模型部署工具类"""
    
    def __init__(self, model_path: str, num_classes: int, device: str = "cpu"):
        """
        Args:
            model_path: 模型权重路径
            num_classes: 类别数
            device: 设备（cpu/cuda）
        """
        self.model_path = model_path
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.model = None
        self.load_model()
    
    def load_model(self):
        """加载模型"""
        print(f"[*] 加载模型: {self.model_path}")
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # 检测模型配置
        if 'experiment' in checkpoint:
            experiment = checkpoint['experiment']
        else:
            experiment = 'C'  # 默认实验C
        
        # 构建模型
        if experiment == 'C':
            self.model = LocalGlobalViT(
                num_classes=self.num_classes,
                pretrained=False,
                patch_size=checkpoint.get('patch_size', 16),
                encoder_layers=checkpoint.get('encoder_layers', 12),
                keep_ratio=checkpoint.get('keep_ratio', 0.25),
                local_blocks=checkpoint.get('local_blocks', 2),
            )
        else:
            from improved.train_improved_vit import build_model
            self.model = build_model(
                experiment=experiment,
                num_classes=self.num_classes,
                pretrained=False,
                patch_size=checkpoint.get('patch_size', 16),
                encoder_layers=checkpoint.get('encoder_layers', 12),
            )
        
        # 加载权重
        if 'model_state' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state'], strict=False)
        elif 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[√] 模型加载完成")
    
    def export_onnx(
        self,
        output_path: str,
        image_size: int = 224,
        opset_version: int = 13,
        dynamic_axes: bool = False,
    ) -> str:
        """
        导出ONNX模型
        
        Args:
            output_path: 输出路径
            image_size: 输入图像尺寸
            opset_version: ONNX opset版本
            dynamic_axes: 是否使用动态轴（支持不同batch size）
        
        Returns:
            导出的ONNX模型路径
        """
        print(f"\n[*] 开始导出ONNX模型...")
        print(f"  - 输出路径: {output_path}")
        print(f"  - 图像尺寸: {image_size}x{image_size}")
        print(f"  - Opset版本: {opset_version}")
        print(f"  - 动态轴: {dynamic_axes}")
        
        # 创建示例输入
        dummy_input = torch.randn(1, 3, image_size, image_size).to(self.device)
        
        # 处理模型输出（如果是元组，只取logits）
        class WrappedModel(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, x):
                output = self.model(x)
                if isinstance(output, tuple):
                    return output[0]  # 只返回logits
                return output
        
        wrapped_model = WrappedModel(self.model)
        
        # 设置动态轴
        if dynamic_axes:
            dynamic_axes_dict = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        else:
            dynamic_axes_dict = None
        
        # 导出ONNX
        try:
            torch.onnx.export(
                wrapped_model,
                dummy_input,
                output_path,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes=dynamic_axes_dict,
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False,
            )
            print(f"[√] ONNX模型导出成功: {output_path}")
            
            # 验证ONNX模型
            onnx_model = onnx.load(output_path)
            onnx.checker.check_model(onnx_model)
            print(f"[√] ONNX模型验证通过")
            
            return output_path
        except Exception as e:
            print(f"[!] ONNX导出失败: {e}")
            raise
    
    def quantize_dynamic_int8(self, output_path: Optional[str] = None) -> nn.Module:
        """
        动态INT8量化
        
        Args:
            output_path: 保存路径（可选）
        
        Returns:
            量化后的模型
        """
        print(f"\n[*] 开始动态INT8量化...")
        
        # 量化所有Linear层
        quantized_model = quantize_dynamic(
            self.model,
            {nn.Linear},
            dtype=torch.qint8
        )
        
        print(f"[√] 动态量化完成")
        print(f"  - 参数量: {sum(p.numel() for p in quantized_model.parameters())}")
        
        if output_path:
            torch.save(quantized_model.state_dict(), output_path)
            print(f"[√] 量化模型已保存: {output_path}")
        
        return quantized_model
    
    def quantize_static_int8(
        self,
        calibration_data_loader,
        output_path: Optional[str] = None,
    ) -> nn.Module:
        """
        静态INT8量化（需要校准数据）
        
        Args:
            calibration_data_loader: 校准数据加载器
            output_path: 保存路径（可选）
        
        Returns:
            量化后的模型
        """
        print(f"\n[*] 开始静态INT8量化...")
        print(f"[*] 需要校准数据，请确保提供calibration_data_loader")
        
        # 设置量化配置
        self.model.eval()
        self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        # 准备模型
        torch.quantization.prepare(self.model, inplace=True)
        
        # 校准（使用校准数据）
        print(f"[*] 进行校准...")
        with torch.no_grad():
            for i, (images, _) in enumerate(calibration_data_loader):
                if i >= 100:  # 使用100个batch进行校准
                    break
                images = images.to(self.device)
                _ = self.model(images)
        
        # 转换模型
        quantized_model = torch.quantization.convert(self.model, inplace=False)
        
        print(f"[√] 静态量化完成")
        
        if output_path:
            torch.save(quantized_model.state_dict(), output_path)
            print(f"[√] 量化模型已保存: {output_path}")
        
        return quantized_model
    
    def benchmark_model(
        self,
        model: nn.Module,
        input_shape: Tuple[int, ...] = (1, 3, 224, 224),
        num_runs: int = 100,
        warmup: int = 10,
    ) -> Dict[str, float]:
        """
        性能基准测试
        
        Args:
            model: 要测试的模型
            input_shape: 输入形状
            num_runs: 运行次数
            warmup: 预热次数
        
        Returns:
            性能指标字典
        """
        print(f"\n[*] 开始性能基准测试...")
        print(f"  - 输入形状: {input_shape}")
        print(f"  - 运行次数: {num_runs}")
        print(f"  - 预热次数: {warmup}")
        
        model.eval()
        dummy_input = torch.randn(*input_shape).to(self.device)
        
        # 预热
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy_input)
        
        # 同步GPU
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        # 测试推理时间
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(dummy_input)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / num_runs
        fps = 1.0 / avg_time
        
        # 计算参数量
        num_params = sum(p.numel() for p in model.parameters())
        
        # 计算模型大小（MB）
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        model_size_mb = (param_size + buffer_size) / (1024 ** 2)
        
        results = {
            'avg_inference_time_ms': avg_time * 1000,
            'fps': fps,
            'num_parameters': num_params,
            'model_size_mb': model_size_mb,
        }
        
        print(f"\n[√] 性能测试完成:")
        print(f"  - 平均推理时间: {results['avg_inference_time_ms']:.2f} ms")
        print(f"  - FPS: {results['fps']:.2f}")
        print(f"  - 参数量: {results['num_parameters']:,}")
        print(f"  - 模型大小: {results['model_size_mb']:.2f} MB")
        
        return results
    
    def test_onnx_model(
        self,
        onnx_path: str,
        input_shape: Tuple[int, ...] = (1, 3, 224, 224),
        num_runs: int = 100,
    ) -> Dict[str, float]:
        """
        测试ONNX模型性能
        
        Args:
            onnx_path: ONNX模型路径
            input_shape: 输入形状
            num_runs: 运行次数
        
        Returns:
            性能指标字典
        """
        print(f"\n[*] 测试ONNX模型性能...")
        
        # 创建ONNX Runtime会话
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        
        # 准备输入
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        # 预热
        for _ in range(10):
            _ = session.run(None, {input_name: dummy_input})
        
        # 测试
        start_time = time.time()
        for _ in range(num_runs):
            _ = session.run(None, {input_name: dummy_input})
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / num_runs
        fps = 1.0 / avg_time
        
        # 模型大小
        model_size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
        
        results = {
            'avg_inference_time_ms': avg_time * 1000,
            'fps': fps,
            'model_size_mb': model_size_mb,
        }
        
        print(f"\n[√] ONNX模型测试完成:")
        print(f"  - 平均推理时间: {results['avg_inference_time_ms']:.2f} ms")
        print(f"  - FPS: {results['fps']:.2f}")
        print(f"  - 模型大小: {results['model_size_mb']:.2f} MB")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="模型部署工具：ONNX导出、量化")
    parser.add_argument("--model-path", required=True, help="模型权重路径")
    parser.add_argument("--num-classes", type=int, required=True, help="类别数")
    parser.add_argument("--output-dir", default="./deployed_models", help="输出目录")
    parser.add_argument("--image-size", type=int, default=224, help="图像尺寸")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="设备")
    parser.add_argument("--export-onnx", action="store_true", help="导出ONNX模型")
    parser.add_argument("--quantize-dynamic", action="store_true", help="动态量化")
    parser.add_argument("--benchmark", action="store_true", help="性能基准测试")
    parser.add_argument("--opset-version", type=int, default=13, help="ONNX opset版本")
    parser.add_argument("--dynamic-axes", action="store_true", help="使用动态轴")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 创建部署工具
    deployer = ModelDeployment(
        model_path=args.model_path,
        num_classes=args.num_classes,
        device=args.device,
    )
    
    # 导出ONNX
    if args.export_onnx:
        onnx_path = os.path.join(
            args.output_dir,
            os.path.basename(args.model_path).replace('.pth', '.onnx')
        )
        deployer.export_onnx(
            output_path=onnx_path,
            image_size=args.image_size,
            opset_version=args.opset_version,
            dynamic_axes=args.dynamic_axes,
        )
        
        # 测试ONNX模型
        if args.benchmark:
            deployer.test_onnx_model(onnx_path)
    
    # 动态量化
    if args.quantize_dynamic:
        quantized_path = os.path.join(
            args.output_dir,
            os.path.basename(args.model_path).replace('.pth', '_quantized.pth')
        )
        quantized_model = deployer.quantize_dynamic_int8(quantized_path)
        
        # 性能测试
        if args.benchmark:
            print("\n" + "="*80)
            print("原始模型性能:")
            print("="*80)
            deployer.benchmark_model(deployer.model)
            
            print("\n" + "="*80)
            print("量化模型性能:")
            print("="*80)
            deployer.benchmark_model(quantized_model)
    
    # 仅性能测试
    if args.benchmark and not args.export_onnx and not args.quantize_dynamic:
        deployer.benchmark_model(deployer.model)
    
    print("\n" + "="*80)
    print("[√] 模型部署完成！")
    print("="*80)


if __name__ == "__main__":
    main()











