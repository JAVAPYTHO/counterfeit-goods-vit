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

> **口径提醒**：上述 `Epochs=150` 是**复现口径**，与论文表 5-0 的 50 epochs 不同；学习率也不同（论文 1e-4，配置为 A/B 2e-4、C 1.5e-4、D 3e-4）。完整差异见根目录 `README.md` 第 4.5 节，不要在论文与文档中混用两套口径。

---

## 3. 论文表格引用与结果口径

为避免多处维护导致数值不一致，本目录不重复粘贴论文表格，统一引用根目录 `README.md`：

- **表5-0 训练超参数设置（论文）**
- **表5-1 不同模型在测试集上的性能对比（论文）**
- **表5-2 消融实验结果（论文）**

请以根目录 `README.md` 的上述表格为唯一权威版本。

### 3.1 Reproduced-on-this-repo（仓库复现实验口径）

训练脚本会在 `checkpoints/` 下导出 `*_history.json` 与 `*_metrics.json`，若本地实际产出这些文件，则以它们作为复现指标。

> **实际情况**：当前仓库的 `checkpoints/` 仅含 `.gitkeep` 占位，**并未提交任何 `*_metrics.json`**。因此根 README 表 5-1 / 5-2 的数值属**论文实验口径**，不是仓库内可验证的复现指标。对比论文数据时建议同时说明：数据划分、随机种子、训练轮数、硬件与软件版本。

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

> 仓库不包含数据集本身，也没有提交数据条数与类别数统计；如需要引用数据规模，需按实际数据目录自行统计。

---

## 9. 说明

本目录文档与论文的方法描述保持一致，但**超参与结果口径属复现口径**：预训练权重（代码为 ImageNet-1k `ViT_B_16_Weights.IMAGENET1K_V1`，论文表 5-0 写 ImageNet-21k）、轮数与学习率、结果文件来源的差异以根目录 `README.md` 第 4.5 节为准。
