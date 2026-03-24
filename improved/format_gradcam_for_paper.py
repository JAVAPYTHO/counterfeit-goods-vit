"""
格式化Grad-CAM结果为论文要求的2行2列布局（图4-4）

布局：
- 第一行：真货原图 + 真货热力图
- 第二行：假货原图 + 假货热力图
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# 设置学术风格
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12

def load_image(image_path):
    """加载图片"""
    img = cv2.imread(str(image_path))
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def load_gradcam(gradcam_path):
    """加载Grad-CAM热力图"""
    img = cv2.imread(str(gradcam_path))
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def create_paper_figure(true_img_path, true_gradcam_path, 
                       false_img_path, false_gradcam_path,
                       output_path):
    """创建论文格式的Grad-CAM对比图"""
    
    # 加载图片
    true_img = load_image(true_img_path)
    true_gradcam = load_gradcam(true_gradcam_path)
    false_img = load_image(false_img_path)
    false_gradcam = load_gradcam(false_gradcam_path)
    
    if true_img is None or true_gradcam is None or false_img is None or false_gradcam is None:
        print(f"[!] 无法加载图片，跳过")
        return
    
    # 创建2行2列子图
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 第一行：真货
    ax1 = axes[0, 0]
    ax1.imshow(true_img)
    ax1.set_title('(a) Genuine Product', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2 = axes[0, 1]
    ax2.imshow(true_gradcam)
    ax2.set_title('(b) Grad-CAM Heatmap (Genuine)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # 第二行：假货
    ax3 = axes[1, 0]
    ax3.imshow(false_img)
    ax3.set_title('(c) Counterfeit Product', fontsize=14, fontweight='bold')
    ax3.axis('off')
    
    ax4 = axes[1, 1]
    ax4.imshow(false_gradcam)
    ax4.set_title('(d) Grad-CAM Heatmap (Counterfeit)', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[*] 论文格式Grad-CAM图已保存: {output_path}")
    plt.close()

def main():
    """主函数"""
    import glob
    
    gradcam_dir = "../checkpoints/improved/paper_figures/gradcam"
    output_dir = "../checkpoints/improved/paper_figures"
    
    # 查找真货和假货的Grad-CAM结果
    true_gradcam_files = glob.glob(os.path.join(gradcam_dir, "*_gradcam.png"))
    
    # 分离真货和假货
    true_files = [f for f in true_gradcam_files if 'True' in f or '0999bde1729ed422' in f]
    false_files = [f for f in true_gradcam_files if 'False' in f or '@' in f]
    
    if len(true_files) == 0 or len(false_files) == 0:
        print("[!] 未找到足够的Grad-CAM结果文件")
        print(f"    真货文件: {len(true_files)}")
        print(f"    假货文件: {len(false_files)}")
        return
    
    # 使用第一个真货和假货
    true_gradcam = true_files[0]
    false_gradcam = false_files[0]
    
    # 找到对应的原图
    true_img_name = os.path.basename(true_gradcam).replace('_gradcam.png', '')
    false_img_name = os.path.basename(false_gradcam).replace('_gradcam.png', '')
    
    # 在原图路径中查找
    import glob as gb
    true_img_paths = gb.glob(f"../假冒/test/True Adidas/{true_img_name}*")
    false_img_paths = gb.glob(f"../假冒/test/False Adidas/{false_img_name}*")
    
    if not true_img_paths:
        # 尝试其他方式
        true_img_paths = [f.replace('_gradcam.png', '').replace('gradcam/', 'test/True Adidas/') for f in true_files]
    
    if not false_img_paths:
        false_img_paths = [f.replace('_gradcam.png', '').replace('gradcam/', 'test/False Adidas/') for f in false_files]
    
    if true_img_paths and false_img_paths:
        true_img_path = true_img_paths[0]
        false_img_path = false_img_paths[0]
        
        output_path = os.path.join(output_dir, 'figure_4_4_gradcam_comparison.png')
        create_paper_figure(true_img_path, true_gradcam,
                          false_img_path, false_gradcam,
                          output_path)
    else:
        print("[!] 无法找到对应的原图文件")
        print(f"    真货原图: {true_img_paths}")
        print(f"    假货原图: {false_img_paths}")

if __name__ == "__main__":
    main()
