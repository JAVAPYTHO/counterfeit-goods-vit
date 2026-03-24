"""
测试部署功能：快速验证ONNX导出和量化
"""
import argparse
import os
import sys
import subprocess

def test_onnx_export(model_path, num_classes, output_dir):
    """测试ONNX导出"""
    print("="*80)
    print("测试ONNX导出")
    print("="*80)
    
    cmd = [
        sys.executable,
        "model_deployment.py",
        "--model-path", model_path,
        "--num-classes", str(num_classes),
        "--export-onnx",
        "--benchmark",
        "--output-dir", output_dir,
    ]
    
    try:
        subprocess.run(cmd, check=True, cwd=os.path.dirname(__file__))
        print("\n[√] ONNX导出测试通过")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[!] ONNX导出测试失败: {e}")
        return False


def test_quantization(model_path, num_classes, output_dir):
    """测试量化"""
    print("\n" + "="*80)
    print("测试模型量化")
    print("="*80)
    
    cmd = [
        sys.executable,
        "model_deployment.py",
        "--model-path", model_path,
        "--num-classes", str(num_classes),
        "--quantize-dynamic",
        "--benchmark",
        "--output-dir", output_dir,
    ]
    
    try:
        subprocess.run(cmd, check=True, cwd=os.path.dirname(__file__))
        print("\n[√] 量化测试通过")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[!] 量化测试失败: {e}")
        return False



def main():
    parser = argparse.ArgumentParser(description="测试部署功能")
    parser.add_argument("--model-path", required=True, help="模型权重路径")
    parser.add_argument("--num-classes", type=int, required=True, help="类别数")
    parser.add_argument("--output-dir", default="./test_deployment", help="输出目录")
    parser.add_argument("--test-onnx", action="store_true", help="测试ONNX导出")
    parser.add_argument("--test-quantization", action="store_true", help="测试量化")
    parser.add_argument("--test-all", action="store_true", help="测试所有功能")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    results = {}
    
    if args.test_all or args.test_onnx:
        results['onnx'] = test_onnx_export(
            args.model_path,
            args.num_classes,
            args.output_dir
        )
    
    if args.test_all or args.test_quantization:
        results['quantization'] = test_quantization(
            args.model_path,
            args.num_classes,
            args.output_dir
        )
    
    # 总结
    print("\n" + "="*80)
    print("测试结果总结")
    print("="*80)
    for test_name, passed in results.items():
        status = "[√] 通过" if passed else "[!] 失败"
        print(f"{test_name:20s}: {status}")
    print("="*80)


if __name__ == "__main__":
    main()











