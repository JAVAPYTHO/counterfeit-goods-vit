"""
实验配置管理系统
支持YAML/JSON配置文件，统一管理所有超参数
"""
import yaml
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any


@dataclass
class DataConfig:
    """数据配置"""
    data_root: str = "../假冒"
    train_dir: str = "train"
    val_dir: str = "test"
    image_size: int = 224
    num_workers: Optional[int] = None
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2


@dataclass
class ModelConfig:
    """模型配置"""
    experiment: str = "C"  # A, B, C, or D
    pretrained: bool = True
    patch_size: int = 16
    encoder_layers: int = 12
    keep_ratio: float = 0.25
    local_blocks: int = 2


@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 150  # 默认150轮，确保充分收敛
    batch_size: Optional[int] = None
    lr: float = 0.0003
    weight_decay: float = 0.0001
    use_amp: bool = True
    compile: bool = False
    warmup_epochs: int = 5
    lr_scheduler: str = "cosine"  # cosine, step, or none
    lr_decay: float = 0.1
    lr_step_size: int = 30
    layer_decay: float = 1.0
    early_stop: bool = True
    early_stop_patience: int = 30  # 默认30，确保充分收敛（与baseline一致）
    early_stop_min_delta: float = 0.001  # 默认0.001，准确率改善至少0.1%才算改善


@dataclass
class AugmentationConfig:
    """数据增强配置"""
    strong_aug: bool = True
    mixup: bool = True
    mixup_alpha: float = 0.8
    cutmix: bool = True
    cutmix_alpha: float = 1.0
    random_erasing: bool = True
    random_erasing_p: float = 0.25


@dataclass
class LossConfig:
    """损失函数配置"""
    loss_type: str = "combined"  # ce, focal, label_smoothing, combined
    label_smoothing: float = 0.1
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    use_contrastive: bool = True
    contrastive_weight: float = 0.1
    class_weights: bool = False


@dataclass
class ExperimentConfig:
    """实验配置主类"""
    name: str = "experiment_C"
    description: str = "实验C：LocalGlobalViT + 强增强 + 对比损失"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    seed: int = 42
    device: str = "auto"
    save_dir: str = "../checkpoints/improved"
    log_dir: str = "../logs"
    use_tensorboard: bool = True
    save_metrics: bool = True
    save_plots: bool = True
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'ExperimentConfig':
        """从字典创建配置"""
        config = cls()
        for key, value in d.items():
            if key == "data":
                config.data = DataConfig(**value)
            elif key == "model":
                config.model = ModelConfig(**value)
            elif key == "training":
                config.training = TrainingConfig(**value)
            elif key == "augmentation":
                config.augmentation = AugmentationConfig(**value)
            elif key == "loss":
                config.loss = LossConfig(**value)
            else:
                setattr(config, key, value)
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def load_yaml(cls, path: str) -> 'ExperimentConfig':
        """从YAML文件加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    def save_yaml(self, path: str):
        """保存为YAML文件"""
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    @classmethod
    def load_json(cls, path: str) -> 'ExperimentConfig':
        """从JSON文件加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def save_json(self, path: str):
        """保存为JSON文件"""
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def get_default_configs() -> Dict[str, ExperimentConfig]:
    """获取默认实验配置（A/B/C/D）- 消融实验设计
    
    消融实验用于证明改进的有效性：
    - 实验A：原生ViT（基线）
    - 实验B：原生ViT + 特殊数据增强（测试数据增强效果）
    - 实验C：原生ViT + 局部注意力模块（测试局部注意力效果）
    - 实验D：LocalGlobalViT + 强数据增强（最终最佳模型）
    """
    # 实验A：原生ViT（基线）
    # 确保稳定收敛：增加epochs、增加早停patience、降低学习率
    config_a = ExperimentConfig(
        name="experiment_A",
        description="实验A：原生ViT（基线）",
        data=DataConfig(),
        model=ModelConfig(experiment="A", patch_size=16, encoder_layers=12),
        training=TrainingConfig(
            epochs=150,  # 增加训练轮数，确保充分收敛
            lr=0.0002,  # 降低学习率，提高稳定性
            weight_decay=0.0001,
            early_stop_patience=30,  # 增加早停patience，确保稳定收敛（与baseline一致）
            early_stop_min_delta=0.001,  # 准确率改善至少0.1%才算改善
            warmup_epochs=8,  # 增加warmup
        ),
        augmentation=AugmentationConfig(
            strong_aug=False,
            mixup=False,
            cutmix=False,
            random_erasing=True,
        ),
        loss=LossConfig(loss_type="ce", label_smoothing=0.0, use_contrastive=False),
    )
    
    # 实验B：原生ViT + 特殊数据增强（测试数据增强效果）
    # 确保稳定收敛：增加epochs、增加早停patience、降低学习率
    config_b = ExperimentConfig(
        name="experiment_B",
        description="实验B：原生ViT + 特殊数据增强（Mixup/CutMix + 强增强）",
        data=DataConfig(),
        model=ModelConfig(experiment="B", patch_size=16, encoder_layers=12),
        training=TrainingConfig(
            epochs=150,  # 增加训练轮数，确保充分收敛
            lr=0.0002,  # 降低学习率，提高稳定性
            weight_decay=0.0001,
            early_stop_patience=30,  # 增加早停patience，确保稳定收敛（与baseline一致）
            early_stop_min_delta=0.001,  # 准确率改善至少0.1%才算改善
            warmup_epochs=8,  # 增加warmup
        ),
        augmentation=AugmentationConfig(
            strong_aug=True,
            mixup=True,
            cutmix=True,
            random_erasing=True,
        ),
        loss=LossConfig(loss_type="label_smoothing", label_smoothing=0.1, use_contrastive=False),
    )
    
    # 实验C：原生ViT + 局部注意力模块（测试局部注意力效果）
    # 注意：为了公平对比，使用与实验A相同的数据增强配置
    # 确保稳定收敛：增加epochs、增加早停patience、降低学习率
    config_c = ExperimentConfig(
        name="experiment_C",
        description="实验C：原生ViT + 局部注意力模块（LocalGlobalViT）",
        data=DataConfig(),
        model=ModelConfig(experiment="C", patch_size=16, encoder_layers=12, keep_ratio=0.25, local_blocks=2),
        training=TrainingConfig(
            epochs=150,  # 训练轮数150，确保充分收敛
            lr=0.00015,  # 进一步降低学习率，因为实验C之前不稳定
            weight_decay=0.0001,
            early_stop_patience=30,  # 早停patience=30，与baseline一致，确保充分收敛
            early_stop_min_delta=0.001,  # min_delta=0.001，准确率改善至少0.1%才算改善
            warmup_epochs=10,  # 增加warmup，因为实验C需要更稳定的训练
        ),
        augmentation=AugmentationConfig(
            strong_aug=False,  # 与实验A相同，只测试局部注意力效果
            mixup=False,
            cutmix=False,
            random_erasing=True,
        ),
        loss=LossConfig(loss_type="ce", label_smoothing=0.0, use_contrastive=False),  # 与实验A相同
    )
    
    # 实验D：LocalGlobalViT + 强数据增强（最终最佳模型）
    # 结合实验C的架构和实验B的数据增强，预期达到最佳性能
    config_d = ExperimentConfig(
        name="experiment_D",
        description="实验D：LocalGlobalViT + 强数据增强 + 对比损失（最终最佳模型）",
        data=DataConfig(),
        model=ModelConfig(experiment="D", patch_size=16, encoder_layers=12, keep_ratio=0.25, local_blocks=2),
        training=TrainingConfig(
            epochs=150,  # 训练轮数150，确保充分收敛
            lr=0.0003,  # 使用与实验B相似的学习率
            weight_decay=0.0001,
            early_stop_patience=30,  # 早停patience=30，确保充分收敛
            early_stop_min_delta=0.001,  # min_delta=0.001，准确率改善至少0.1%才算改善
            warmup_epochs=8,  # 与实验B相同的warmup
        ),
        augmentation=AugmentationConfig(
            strong_aug=True,  # 使用强数据增强
            mixup=True,
            cutmix=True,
            random_erasing=True,
        ),
        loss=LossConfig(
            loss_type="combined",  # 使用combined类型以启用对比损失
            label_smoothing=0.1, 
            use_contrastive=True,  # 启用对比损失
            contrastive_weight=0.1
        ),
    )
    
    return {
        "A": config_a,
        "B": config_b,
        "C": config_c,
        "D": config_d,
    }


if __name__ == "__main__":
    # 创建默认配置并保存
    configs = get_default_configs()
    import os
    os.makedirs("../configs", exist_ok=True)
    
    for exp_type, config in configs.items():
        config_path = f"../configs/experiment_{exp_type}.yaml"
        config.save_yaml(config_path)
        print(f"[*] 已创建配置: {config_path}")

