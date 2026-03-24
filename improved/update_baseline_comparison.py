"""
更新基准模型对比图的数据
从实际结果文件加载数据并重新生成图表
"""
import os
import sys
import json

# 添加项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from improved.reports.generate_paper_figures import (
    load_baseline_results,
    plot_baseline_comparison,
    plot_confusion_matrix_heatmap,
    OUTPUT_DIR
)


def count_model_parameters(model_path: str, num_classes: int = 103) -> int:
    """计算模型参数量"""
    try:
        import torch
        from improved.models.model_local_vit import LocalGlobalViT
        from torchvision.models import resnet50, efficientnet_b0
        from torchvision.models.vision_transformer import vit_b_16
        
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        
        # 根据模型路径判断模型类型
        if "resnet50" in model_path.lower():
            model = resnet50(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif "efficientnet" in model_path.lower():
            model = efficientnet_b0(weights=None)
            model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
        elif "vit_b16" in model_path.lower() or "vit_b_16" in model_path.lower():
            model = vit_b_16(weights=None)
            model.heads = torch.nn.Linear(model.heads.in_features, num_classes)
        elif "local_global_vit" in model_path.lower():
            model = LocalGlobalViT(
                num_classes=num_classes,
                pretrained=False,
                patch_size=16,
                encoder_layers=12,
            )
        else:
            return 0
        
        # 加载权重（如果可能）
        try:
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            elif "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"], strict=False)
        except:
            pass  # 如果加载失败，使用默认模型
        
        num_params = sum(p.numel() for p in model.parameters())
        return num_params / 1e6  # 转换为百万
    except Exception as e:
        print(f"[!] 计算参数量失败 {model_path}: {e}")
        return 0


def main():
    """更新基准模型对比图"""
    print("=" * 80)
    print("更新基准模型对比图数据")
    print("=" * 80)
    
    # 加载实际数据
    print("\n[*] 加载基准模型数据...")
    results = load_baseline_results()
    
    print("\n[*] 加载的数据:")
    for model_name, data in results.items():
        print(f"  {model_name}:")
        print(f"    Accuracy: {data['accuracy']:.4f} ({data['accuracy']*100:.2f}%)")
        print(f"    F1 Score: {data['f1']:.4f} ({data['f1']*100:.2f}%)")
        print(f"    Recall: {data['recall']:.4f} ({data['recall']*100:.2f}%)")
    
    # 计算参数量
    print("\n[*] 计算模型参数量...")
    model_paths = {
        "ResNet50": "../checkpoints/baseline/resnet50_best.pth",
        "EfficientNet": "../checkpoints/baseline/efficientnet_b0_best.pth",
        "ViT-Base": "../checkpoints/baseline/vit_b16_best.pth",
        "Improved ViT": "../checkpoints/improved/local_global_vit_expD_best.pth",
    }
    
    params = {}
    for model_name, path in model_paths.items():
        if os.path.exists(path):
            num_params = count_model_parameters(path)
            params[model_name] = num_params
            print(f"  {model_name}: {num_params:.1f}M 参数")
        else:
            # 使用标准值
            default_params = {
                "ResNet50": 25.6,
                "EfficientNet": 11.8,
                "ViT-Base": 86.6,
                "Improved ViT": 88.2,
            }
            params[model_name] = default_params.get(model_name, 0)
            print(f"  {model_name}: {params[model_name]:.1f}M 参数 (默认值，文件不存在)")
    
    # 生成图表
    print("\n[*] 生成基准模型对比图...")
    plot_baseline_comparison(OUTPUT_DIR)
    
    print("\n[*] 生成混淆矩阵图...")
    plot_confusion_matrix_heatmap(OUTPUT_DIR)
    
    print("\n" + "=" * 80)
    print("[√] 基准模型对比图更新完成！")
    print("=" * 80)
    print(f"\n图表保存在: {OUTPUT_DIR}")
    print("\n生成的文件:")
    print(f"  - figure_4_1_baseline_comparison.png")
    print(f"  - table_4_1_baseline_results.csv")
    print(f"  - figure_4_6_confusion_matrix.png")


if __name__ == "__main__":
    main()
