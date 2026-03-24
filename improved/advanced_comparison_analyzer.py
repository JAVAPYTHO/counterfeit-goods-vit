"""
高级对比分析器：提供更详细的真货/假货对比分析
包括区域检测、定量分析、详细标注等功能
"""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import ndimage
import matplotlib.pyplot as plt
import matplotlib.patches as patches


@dataclass
class AnomalyRegion:
    """异常区域数据类"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]
    area: int
    intensity: float
    confidence: float
    description: str
    category: str  # "鞋标", "皮质纹理", "缝线", "Logo", "其他"


class AdvancedComparisonAnalyzer:
    """高级对比分析器"""
    
    def __init__(self, model, target_layer_name: str = "backbone.encoder.layers.11"):
        self.model = model
        self.model.eval()
        self.target_layer = self._get_target_layer(target_layer_name)
        self.gradients = None
        self.activations = None
        
        if self.target_layer:
            self.target_layer.register_forward_hook(self._save_activation)
            self.target_layer.register_full_backward_hook(self._save_gradient)
    
    def _get_target_layer(self, layer_name: str):
        """获取目标层"""
        parts = layer_name.split('.')
        layer = self.model
        for part in parts:
            if hasattr(layer, part):
                layer = getattr(layer, part)
            else:
                return None
        return layer
    
    def _save_activation(self, module, input, output):
        self.activations = output
    
    def _save_gradient(self, module, grad_input, grad_output):
        if grad_output[0] is not None:
            self.gradients = grad_output[0]
    
    def generate_detailed_heatmap(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Dict:
        """
        生成详细热力图（包含多尺度信息）
        
        Returns:
            {
                'heatmap': 主热力图,
                'fine_heatmap': 细节热力图,
                'coarse_heatmap': 粗糙热力图,
                'attention_weights': 注意力权重
            }
        """
        self.model.zero_grad()
        
        output = self.model(input_tensor)
        if isinstance(output, tuple):
            logits = output[0]
            extras = output[1] if len(output) > 1 else {}
        else:
            logits = output
            extras = {}
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        
        loss = logits[0, target_class]
        loss.backward()
        
        # 主热力图
        main_heatmap = self._compute_heatmap_from_gradients()
        
        # 多尺度热力图
        fine_heatmap = self._generate_fine_scale_heatmap(main_heatmap)
        coarse_heatmap = self._generate_coarse_scale_heatmap(main_heatmap)
        
        # 注意力权重（如果可用）
        attention_weights = None
        if 'vca_attn' in extras:
            attention_weights = extras['vca_attn']
            if isinstance(attention_weights, torch.Tensor):
                attention_weights = attention_weights.mean(dim=1).squeeze().cpu().detach().numpy()
        
        return {
            'heatmap': main_heatmap,
            'fine_heatmap': fine_heatmap,
            'coarse_heatmap': coarse_heatmap,
            'attention_weights': attention_weights,
            'confidence': F.softmax(logits, dim=1)[0, target_class].item()
        }
    
    def _compute_heatmap_from_gradients(self) -> np.ndarray:
        """从梯度计算热力图"""
        if self.gradients is None or self.activations is None:
            return np.ones((224, 224)) * 0.5
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        if len(gradients.shape) == 2:
            weights = gradients.mean(dim=0)
            cam = torch.zeros(activations.shape[0], dtype=torch.float32, device=activations.device)
            for i, w in enumerate(weights):
                cam += w * activations[:, i]
        elif len(gradients.shape) == 3:
            weights = gradients.mean(dim=1).mean(dim=0)
            cam = torch.zeros(activations.shape[1], dtype=torch.float32, device=activations.device)
            for i, w in enumerate(weights):
                cam += w * activations[0, :, i]
        else:
            return np.ones((224, 224)) * 0.5
        
        cam = F.relu(cam)
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        cam_np = cam.cpu().detach().numpy()
        
        # 映射到图像空间
        if hasattr(self.model, 'backbone') and hasattr(self.model.backbone, 'patch_size'):
            patch_size = self.model.backbone.patch_size
            num_patches = int(np.sqrt(len(cam_np)))
            cam_2d = cam_np.reshape(num_patches, num_patches)
            img_size = 224
            cam_2d = cv2.resize(cam_2d, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
            return cam_2d
        
        return cam_np
    
    def _generate_fine_scale_heatmap(self, base_heatmap: np.ndarray) -> np.ndarray:
        """生成细节热力图（使用高斯滤波）"""
        # 使用小核进行边缘增强
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        fine = cv2.filter2D(base_heatmap, -1, kernel)
        fine = np.clip(fine, 0, 1)
        return fine
    
    def _generate_coarse_scale_heatmap(self, base_heatmap: np.ndarray) -> np.ndarray:
        """生成粗糙热力图（使用大核平滑）"""
        coarse = cv2.GaussianBlur(base_heatmap, (15, 15), 5)
        return coarse
    
    def detect_anomaly_regions(
        self,
        diff_heatmap: np.ndarray,
        min_area: int = 100,
        threshold: float = 0.3
    ) -> List[AnomalyRegion]:
        """
        检测异常区域
        
        Args:
            diff_heatmap: 差异热力图
            min_area: 最小区域面积
            threshold: 阈值
        
        Returns:
            异常区域列表
        """
        # 二值化
        binary = (diff_heatmap > threshold).astype(np.uint8)
        
        # 形态学操作
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        regions = []
        for i in range(1, num_labels):  # 跳过背景
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            
            x1 = stats[i, cv2.CC_STAT_LEFT]
            y1 = stats[i, cv2.CC_STAT_TOP]
            x2 = x1 + stats[i, cv2.CC_STAT_WIDTH]
            y2 = y1 + stats[i, cv2.CC_STAT_HEIGHT]
            
            # 计算区域内的平均强度
            mask = (labels == i)
            intensity = diff_heatmap[mask].mean()
            confidence = min(intensity * 2, 1.0)  # 归一化到[0,1]
            
            # 分类区域
            center = (int(centroids[i][0]), int(centroids[i][1]))
            category, description = self._classify_region(center, diff_heatmap.shape, intensity)
            
            regions.append(AnomalyRegion(
                bbox=(x1, y1, x2, y2),
                center=center,
                area=area,
                intensity=intensity,
                confidence=confidence,
                description=description,
                category=category
            ))
        
        # 按置信度排序
        regions.sort(key=lambda x: x.confidence, reverse=True)
        
        return regions
    
    def _classify_region(self, center: Tuple[int, int], img_shape: Tuple[int, int], intensity: float) -> Tuple[str, str]:
        """分类异常区域"""
        h, w = img_shape
        x, y = center
        
        # 根据位置和强度分类
        if x < w * 0.3 and y < h * 0.3:
            return "Logo", f"Logo区域异常（置信度: {intensity:.2f}）"
        elif x > w * 0.7 and y < h * 0.3:
            return "鞋标", f"鞋标区域异常（置信度: {intensity:.2f}）"
        elif 0.3 < y / h < 0.7:
            return "皮质纹理", f"皮质纹理异常（置信度: {intensity:.2f}）"
        elif y > h * 0.7:
            return "缝线", f"缝线工艺异常（置信度: {intensity:.2f}）"
        else:
            return "其他", f"细节异常（置信度: {intensity:.2f}）"
    
    def calculate_quantitative_metrics(
        self,
        real_heatmap: np.ndarray,
        fake_heatmap: np.ndarray,
        diff_heatmap: np.ndarray
    ) -> Dict:
        """计算定量指标"""
        # 差异统计
        diff_mean = diff_heatmap.mean()
        diff_std = diff_heatmap.std()
        diff_max = diff_heatmap.max()
        diff_area = (diff_heatmap > 0.3).sum() / diff_heatmap.size
        
        # 关注度统计
        real_focus = (real_heatmap > 0.5).sum() / real_heatmap.size
        fake_focus = (fake_heatmap > 0.5).sum() / fake_heatmap.size
        
        # 差异度
        difference_score = diff_mean * 100
        
        return {
            'difference_mean': float(diff_mean),
            'difference_std': float(diff_std),
            'difference_max': float(diff_max),
            'difference_area_ratio': float(diff_area),
            'real_focus_ratio': float(real_focus),
            'fake_focus_ratio': float(fake_focus),
            'difference_score': float(difference_score),
            'anomaly_level': self._get_anomaly_level(difference_score)
        }
    
    def _get_anomaly_level(self, score: float) -> str:
        """获取异常等级"""
        if score > 50:
            return "严重异常"
        elif score > 30:
            return "明显异常"
        elif score > 15:
            return "轻微异常"
        else:
            return "正常"
    
    def generate_detailed_comparison(
        self,
        real_image: Image.Image,
        fake_image: Image.Image,
        preprocess_fn
    ) -> Dict:
        """
        生成详细对比分析
        
        Returns:
            包含所有分析结果的字典
        """
        # 预处理
        real_tensor = preprocess_fn(real_image).unsqueeze(0)
        fake_tensor = preprocess_fn(fake_image).unsqueeze(0)
        
        # 生成详细热力图
        real_details = self.generate_detailed_heatmap(real_tensor)
        fake_details = self.generate_detailed_heatmap(fake_tensor)
        
        # 调整大小
        real_size = real_image.size
        fake_size = fake_image.size
        
        real_heatmap = cv2.resize(real_details['heatmap'], real_size, interpolation=cv2.INTER_CUBIC)
        fake_heatmap = cv2.resize(fake_details['heatmap'], fake_size, interpolation=cv2.INTER_CUBIC)
        
        # 计算差异热力图
        diff_heatmap = fake_heatmap - real_heatmap
        diff_heatmap = np.clip(diff_heatmap, 0, 1)
        diff_heatmap = (diff_heatmap - diff_heatmap.min()) / (diff_heatmap.max() - diff_heatmap.min() + 1e-8)
        
        # 检测异常区域
        anomaly_regions = self.detect_anomaly_regions(diff_heatmap)
        
        # 计算定量指标
        metrics = self.calculate_quantitative_metrics(real_heatmap, fake_heatmap, diff_heatmap)
        
        # 生成标注图像
        annotated_image = self._annotate_image(
            np.array(fake_image),
            diff_heatmap,
            anomaly_regions
        )
        
        return {
            'real_image': np.array(real_image),
            'fake_image': np.array(fake_image),
            'real_heatmap': real_heatmap,
            'fake_heatmap': fake_heatmap,
            'diff_heatmap': diff_heatmap,
            'anomaly_regions': anomaly_regions,
            'metrics': metrics,
            'annotated_image': annotated_image,
            'real_confidence': real_details['confidence'],
            'fake_confidence': fake_details['confidence'],
        }
    
    def _annotate_image(
        self,
        image: np.ndarray,
        diff_heatmap: np.ndarray,
        regions: List[AnomalyRegion]
    ) -> np.ndarray:
        """在图像上标注异常区域"""
        img_pil = Image.fromarray(image)
        draw = ImageDraw.Draw(img_pil)
        
        # 尝试加载字体
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # 绘制区域
        for i, region in enumerate(regions[:5]):  # 只标注前5个最重要的区域
            x1, y1, x2, y2 = region.bbox
            
            # 绘制边界框
            color = (255, 0, 0) if region.confidence > 0.5 else (255, 165, 0)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # 绘制标签
            label = f"{region.category}\n{region.confidence:.2f}"
            text_bbox = draw.textbbox((x1, y1), label, font=font)
            text_bg = [text_bbox[0] - 2, text_bbox[1] - 2, text_bbox[2] + 2, text_bbox[3] + 2]
            draw.rectangle(text_bg, fill=color)
            draw.text((x1, y1), label, fill=(255, 255, 255), font=font)
        
        return np.array(img_pil)
    
    def create_comprehensive_visualization(
        self,
        results: Dict,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """创建综合可视化"""
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # 第一行：原始图像和热力图
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(results['real_image'])
        ax1.set_title('真货图像', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(self._overlay_heatmap(results['real_image'], results['real_heatmap']))
        ax2.set_title(f'真货热力图\n(置信度: {results["real_confidence"]:.2%})', fontsize=12)
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(results['fake_image'])
        ax3.set_title('假货图像', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        ax4 = fig.add_subplot(gs[0, 3])
        ax4.imshow(self._overlay_heatmap(results['fake_image'], results['fake_heatmap']))
        ax4.set_title(f'假货热力图\n(置信度: {results["fake_confidence"]:.2%})', fontsize=12)
        ax4.axis('off')
        
        # 第二行：差异分析和标注
        ax5 = fig.add_subplot(gs[1, 0])
        ax5.imshow(self._overlay_heatmap(results['fake_image'], results['diff_heatmap'], alpha=0.6))
        ax5.set_title('差异热力图\n(假货异常区域)', fontsize=12, fontweight='bold', color='red')
        ax5.axis('off')
        
        ax6 = fig.add_subplot(gs[1, 1])
        ax6.imshow(results['annotated_image'])
        ax6.set_title('异常区域标注', fontsize=12, fontweight='bold')
        ax6.axis('off')
        
        # 定量指标
        ax7 = fig.add_subplot(gs[1, 2:])
        metrics = results['metrics']
        metric_names = ['差异均值', '差异标准差', '差异最大值', '差异区域比例']
        metric_values = [
            metrics['difference_mean'],
            metrics['difference_std'],
            metrics['difference_max'],
            metrics['difference_area_ratio']
        ]
        bars = ax7.bar(metric_names, metric_values, color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24'])
        ax7.set_ylabel('数值', fontsize=10)
        ax7.set_title('定量分析指标', fontsize=12, fontweight='bold')
        ax7.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 第三行：异常区域详情
        ax8 = fig.add_subplot(gs[2, :2])
        regions = results['anomaly_regions'][:5]  # 前5个区域
        if regions:
            categories = [r.category for r in regions]
            confidences = [r.confidence for r in regions]
            colors_map = {'鞋标': '#ff6b6b', '皮质纹理': '#4ecdc4', '缝线': '#45b7d1', 'Logo': '#f9ca24', '其他': '#95a5a6'}
            colors = [colors_map.get(cat, '#95a5a6') for cat in categories]
            bars = ax8.barh(categories, confidences, color=colors)
            ax8.set_xlabel('置信度', fontsize=10)
            ax8.set_title('异常区域详情（Top 5）', fontsize=12, fontweight='bold')
            ax8.set_xlim(0, 1)
            for bar, conf, region in zip(bars, confidences, regions):
                ax8.text(conf, bar.get_y() + bar.get_height()/2,
                         f'{conf:.2f} ({region.description})',
                         ha='left', va='center', fontsize=9)
        else:
            ax8.text(0.5, 0.5, '未检测到明显异常区域', ha='center', va='center', fontsize=12)
            ax8.axis('off')
        
        # 总结信息
        ax9 = fig.add_subplot(gs[2, 2:])
        ax9.axis('off')
        summary_text = f"""
        分析总结
        ==========
        异常等级: {metrics['anomaly_level']}
        差异评分: {metrics['difference_score']:.2f}
        检测到异常区域: {len(results['anomaly_regions'])} 个
        
        主要异常类型:
        """
        for region in results['anomaly_regions'][:3]:
            summary_text += f"\n  • {region.category}: {region.description}"
        
        ax9.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('真货/假货详细对比分析', fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            return None
        
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tobuffer_rgba(), dtype=np.uint8)
        width, height = fig.canvas.get_width_height()
        buf = buf.reshape((height, width, 4))
        plt.close()
        
        return buf[:, :, :3]
    
    def _overlay_heatmap(self, image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """叠加热力图"""
        if image.max() > 1:
            image = image.astype(np.float32) / 255.0
        
        import matplotlib.cm as cm
        heatmap_colored = cm.jet(heatmap)[:, :, :3]
        overlayed = alpha * heatmap_colored + (1 - alpha) * image
        return (overlayed * 255).astype(np.uint8)

