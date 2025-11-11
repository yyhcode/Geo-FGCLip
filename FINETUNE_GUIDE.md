# GeoText-1652 微调指南

## ✅ 已完成的准备工作

1. **数据转换完成** ✓
   - 原始数据: 150,654 条
   - 转换成功: 9,966 条（含有效bbox的样本）
   - 输出文件: `/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format.json`

2. **模型准备** ✓
   - 模型路径: `/media/data5/zhangquan/yyh/data/fg-clip2-base`
   - 零样本评测已完成

3. **训练脚本准备** ✓
   - 脚本路径: `scripts/train/finetune_geotext.sh`
   - GPU 配置: 1, 2, 3, 4（4张3090，每张24GB）

---

## 🚀 开始训练

### 方法 1：直接运行脚本（推荐）

```bash
# 1. 激活环境
conda activate FGCLIP2

# 2. 进入目录
cd /media/data5/zhangquan/yyh/FG-CLIP

# 3. 启动训练
bash scripts/train/finetune_geotext.sh
```

### 方法 2：后台运行（推荐用于长时间训练）

```bash
conda activate FGCLIP2
cd /media/data5/zhangquan/yyh/FG-CLIP

# 后台运行并保存日志
nohup bash scripts/train/finetune_geotext.sh > finetune_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 查看进程
ps aux | grep train_fgclip2

# 实时查看日志
tail -f finetune_*.log
```

---

## ⚙️ 训练配置

### 硬件配置
- **GPU**: 1, 2, 3, 4（避开损坏的 GPU 0）
- **显存**: 4 × 24GB = 96GB 总显存
- **模型**: FG-CLIP2-Base (~217M 参数)

### 训练超参数
| 参数 | 值 | 说明 |
|------|-----|------|
| 批次大小 | 32 (每卡8) | 总批次=8×4=32 |
| 梯度累积 | 2 | 有效批次=32×2=64 |
| 学习率 | 1e-5 | 微调用较小学习率 |
| 训练轮数 | 5 | 可根据效果调整 |
| Warmup | 10% | 学习率预热 |
| 优化器 | AdamW | 权重衰减 |
| 调度器 | Cosine | 余弦退火 |
| 精度 | BF16 + TF32 | 混合精度训练 |

### 数据配置
- **训练样本**: 9,966 条
- **文本长度**: 64 tokens
- **图像大小**: 384×384
- **最大Patches**: 576
- **bbox损失**: 启用

---

## 📊 预期训练时间

根据配置估算：

- **每个epoch**: ~15-20 分钟（取决于GPU性能）
- **5 epochs**: ~1.5-2 小时
- **checkpoint保存**: 每500步 + 每个epoch结束

**显存使用预估**:
- 每张卡: ~18-22GB（开启梯度检查点）
- 如果OOM，可以减小 `per_device_train_batch_size`

---

## 📈 监控训练进度

### 查看日志

```bash
# 实时查看训练日志
tail -f finetune_*.log

# 搜索关键信息
grep "loss" finetune_*.log
grep "Saving" finetune_*.log
```

### 训练指标

关注以下指标：
- **loss**: 应该逐步下降
- **learning_rate**: 根据调度器变化
- **grad_norm**: 梯度范数（异常大说明可能不稳定）

### 输出目录结构

```
output/geotext_finetune_YYYYMMDD_HHMMSS/
├── checkpoint-500/          # 第500步的模型
├── checkpoint-1000/         # 第1000步的模型
├── checkpoint-1500/         # 第1500步的模型
├── trainer_state.json       # 训练状态
├── training_args.bin        # 训练参数
└── runs/                    # TensorBoard日志（如果启用）
```

---

## 🔧 常见问题

### 1. CUDA Out of Memory (OOM)

**解决方案**：
```bash
# 编辑训练脚本，减小批次大小
BATCH_SIZE=16              # 从32改为16
# 或增加梯度累积
GRADIENT_ACCUMULATION=4    # 从2改为4
```

### 2. NCCL错误

已在脚本中设置：
```bash
export NCCL_P2P_DISABLE=1
```

如果仍有问题：
```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
```

### 3. 训练速度慢

**优化建议**：
- 确保使用 `bf16=True` 和 `tf32=True`
- 增加 `dataloader_num_workers`（默认4）
- 检查GPU利用率: `nvidia-smi -l 1`

### 4. 训练中断恢复

```bash
# 找到最后的checkpoint
LAST_CKPT=$(ls -td output/geotext_finetune_*/checkpoint-* | head -1)

# 从checkpoint继续训练（修改训练脚本中的MODEL_PATH）
MODEL_PATH="${LAST_CKPT}"
```

---

## 📊 训练后评测

训练脚本会自动在最后一个checkpoint上运行评测。

**手动评测**：
```bash
# 评测特定checkpoint
python -m fgclip2.eval.geotext_retrieval \
    --model-path output/geotext_finetune_XXXXXX/checkpoint-XXXX \
    --test-file /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json \
    --image-root /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images \
    --max-length 64 \
    --walk-type short \
    --image-batch-size 8 \
    --text-batch-size 256 \
    --k-values 1 5 10
```

---

## 🎯 预期效果

基于零样本结果和微调数据：

| 指标 | 零样本 | 微调预期 | 原论文 |
|------|--------|----------|--------|
| **Text→Image R@10** | 33.90% | **45-50%** | 54.1% |
| **Image→Text R@10** | 63.19% | **70-75%** | 90.3% |

如果效果显著，可以考虑：
1. 增加训练轮数（10-20 epochs）
2. 尝试不同学习率
3. 添加 Spatial Loss（需要修改代码）

---

## 📝 下一步

训练完成后：

1. **查看结果**: 检查 `geotext_results.txt`
2. **对比分析**: 与零样本结果对比
3. **决策**:
   - 效果好 → 继续优化或完全重训练
   - 效果不理想 → 调整超参数或添加Spatial Loss

---

**准备好了吗？运行以下命令开始训练：**

```bash
conda activate FGCLIP2 && cd /media/data5/zhangquan/yyh/FG-CLIP && bash scripts/train/finetune_geotext.sh
```

🚀 **祝训练顺利！**




