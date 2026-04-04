# GL-ViT 训练与实验指南（论文对齐版）

本目录对应论文《基于VIT的假冒伪劣商品识别》的核心实现与实验流程。  
目标是复现并验证 **GL-ViT（LocalGlobalViT）** 在细粒度真假商品识别中的效果。

---

## 1. 论文方法对应关系

- **全局特征提取**：ViT Backbone
- **局部关键区域建模**：Local Token Selector + Local Attention Blocks
- **视觉对比注意力**：VCA（Visual Contrast Attention）
- **融合分类**：全局特征 + 局部池化特征 + 对比特征

代码入口：`models/model_local_vit.py`（`LocalGlobalViT`）

---

## 2. 消融实验设置（A/B/C/D）

与论文一致：

- **实验A**：原生 ViT + 基础增强（基线）
- **实验B**：原生 ViT + 强增强（Mixup/CutMix）
- **实验C**：GL-ViT + 基础增强（仅结构改进）
- **实验D**：GL-ViT + 强增强 + 对比损失（论文主模型）

默认口径（已在训练脚本中对齐）：

- Epochs：150
- Patch size：16
- Encoder layers：12
- Keep ratio：0.25（C/D）
- Local blocks：2（C/D）
- Label smoothing：A/C=0.0，B/D=0.1
- Contrastive loss：默认仅 D 启用

---

## 3. 论文表格引用与结果口径

为避免多处维护导致数值不一致，本目录不重复粘贴论文表格，统一引用根目录 `README.md`：

- **表5-0 训练超参数设置（论文）**
- **表5-1 不同模型在测试集上的性能对比（论文）**
- **表5-2 消融实验结果（论文）**

请以根目录 `README.md` 的上述表格为唯一权威版本。

### 3.1 Reproduced-on-this-repo（仓库复现实验口径）

本仓库的复现实验结果以 `checkpoints/` 下实际导出的 `*_history.json`、`*_metrics.json` 为准。  
对比论文数据时建议同时说明：数据划分、随机种子、训练轮数、硬件与软件版本。

---

## 4. 指标定义（统一口径）

- Accuracy：Top-1 分类准确率
- F1-score：Macro-F1
- AUC：多分类 OVR 宏平均

---

## 5. 快速开始

### 5.1 训练论文主模型（实验D）

```bash
cd improved
python train_improved_vit.py --experiment D --pretrained
```

### 5.2 复现实验A/B/C/D

```bash
cd improved
python train_improved_vit.py --experiment A --pretrained
python train_improved_vit.py --experiment B --pretrained
python train_improved_vit.py --experiment C --pretrained
python train_improved_vit.py --experiment D --pretrained
```

### 5.3 一键训练

```bash
cd improved
python train_optimal.py
python train_optimal.py --all
```

---

## 6. 可解释性分析

```bash
cd improved
python visualization/visualize_gradcam.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_attention.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth
python visualization/visualize_tsne.py --ckpt ../checkpoints/improved/local_global_vit_expD_best.pth --data-root ../假冒 --val-dir test
```

---

## 7. 关键文件说明

- `train_improved_vit.py`：主训练脚本（A/B/C/D）
- `train_optimal.py`：一键训练入口
- `ablation_study.py`：消融实验自动化
- `models/model_local_vit.py`：GL-ViT 模型实现
- `models/losses.py`：分类/组合/对比损失
- `models/data_augmentation.py`：数据增强策略
- `visualization/`：Grad-CAM/Attention/t-SNE 可视化

---

## 8. 数据目录约定

```text
假冒/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── test/
    ├── class_1/
    ├── class_2/
    └── ...
```

训练脚本基于 `ImageFolder` 读取数据。

---

## 9. 说明

本目录文档与论文口径保持一致，优先用于复现实验与论文写作。