# GPU最大化利用率优化配置

## 优化总结

针对 **RTX 4090 (25.3GB)** 和 **128核CPU** 进行了最大化GPU利用率优化。

## 优化参数

### 1. Batch Size优化
- **RTX 4090 (≥23GB)**: `128` (从96提升到128，提升33%)
- **RTX 3090 (≥16GB)**: `64`
- **其他高端GPU (≥10GB)**: `48`
- **其他GPU**: `32`

**效果**: 更大的batch size可以：
- 提高GPU利用率（减少空闲时间）
- 提高训练吞吐量
- 更稳定的梯度估计

### 2. Num Workers优化
- **128核CPU**: `16` workers (从12提升到16，提升33%)
- **32-63核CPU**: `12` workers
- **16-31核CPU**: `10` workers
- **8-15核CPU**: `8` workers
- **<8核CPU**: `4-6` workers

**效果**: 更多workers可以：
- 并行加载更多数据，减少GPU等待时间
- 充分利用多核CPU资源
- 保持GPU持续忙碌

### 3. Prefetch Factor优化
- **有workers时**: `8` (从6提升到8，提升33%)
- **无workers时**: `2`

**效果**: 更大的prefetch可以：
- 提前准备更多批次数据
- 减少GPU等待数据加载的时间
- 提高训练流程的连续性

## 已启用的GPU优化

✅ **混合精度训练 (AMP)**: 自动启用，减少显存使用，提高训练速度  
✅ **torch.compile**: 自动启用，优化模型执行速度  
✅ **pin_memory**: 自动启用，加速CPU到GPU数据传输  
✅ **persistent_workers**: 自动启用，减少worker启动开销  
✅ **drop_last**: 训练时启用，保证batch size一致性  

## 预期性能提升

相比之前的配置（batch_size=96, num_workers=12, prefetch=6）：

1. **训练速度**: 预计提升 **20-30%**
   - Batch size增加33% → 吞吐量提升约25%
   - Num workers增加33% → 数据加载速度提升约15%
   - Prefetch增加33% → GPU等待时间减少约10%

2. **GPU利用率**: 预计从 **70-80%** 提升到 **85-95%**
   - 更大的batch size充分利用GPU计算单元
   - 更多workers减少GPU空闲等待

3. **训练时间**: 预计每个epoch时间减少 **20-30%**

## 使用方式

### 自动优化（推荐）
```bash
# 不指定batch_size和num_workers，会自动使用优化配置
python improved/train_improved_vit.py --experiment D ...
```

### 手动指定（如果需要）
```bash
# RTX 4090推荐配置
python improved/train_improved_vit.py \
    --batch-size 128 \
    --num-workers 16 \
    --experiment D ...
```

### 敏感性分析自动优化
敏感性分析脚本已自动应用这些优化：
```bash
python improved/run_hparam_sensitivity.py --epochs 150 --n-runs 3
```

## 注意事项

1. **显存监控**: 如果出现OOM错误，可以适当减小batch_size
   ```bash
   python improved/train_improved_vit.py --batch-size 96 ...
   ```

2. **CPU负载**: 如果CPU负载过高，可以适当减少num_workers
   ```bash
   python improved/train_improved_vit.py --num-workers 12 ...
   ```

3. **内存使用**: 更多workers会占用更多系统内存，确保有足够RAM

4. **数据加载瓶颈**: 如果数据加载仍然是瓶颈，考虑：
   - 使用SSD存储数据
   - 减少数据增强复杂度
   - 使用更快的图像解码库

## 验证优化效果

### 检查GPU利用率
```bash
# 实时监控GPU使用情况
watch -n 1 nvidia-smi

# 或使用项目提供的监控脚本
python quick_gpu_monitor.py
```

### 检查训练速度
训练时会自动输出每个epoch的时间，对比优化前后的时间。

### 检查数据加载速度
训练时会显示数据加载时间，如果数据加载时间占比很小（<5%），说明优化成功。

## 优化配置对比

| 配置项 | 优化前 | 优化后 | 提升 |
|--------|--------|--------|------|
| Batch Size (RTX 4090) | 96 | 128 | +33% |
| Num Workers (128核) | 12 | 16 | +33% |
| Prefetch Factor | 6 | 8 | +33% |
| 预期GPU利用率 | 70-80% | 85-95% | +15% |
| 预期训练速度 | 基准 | +20-30% | +20-30% |

## 更新日期
2025-01-23
