# GeoText-1652 微调训练状态

## 🔧 问题修复历史

### 问题 1: 未识别的参数 `--max_anns`
**错误**: `ValueError: Some specified arguments are not used by the HfArgumentParser: ['--max_anns', '4']`

**原因**: 训练脚本使用了 FG-CLIP 训练代码中未定义的参数

**解决**: 从训练脚本中移除 `--max_anns` 参数

**状态**: ✅ 已修复

---

### 问题 2: base_model 参数缺失
**错误**: `OSError: We couldn't connect to 'https://huggingface.co' to load the files`

**原因**: 训练代码尝试从 `model_args.base_model` (值为 None) 加载 tokenizer，导致访问 "None" 作为 HuggingFace 模型名

**解决**: 在训练脚本中添加 `--base_model ${MODEL_PATH}` 参数

**状态**: ✅ 已修复

---

## 📝 当前配置

### 模型和数据
- **模型路径**: `/media/data5/zhangquan/yyh/data/fg-clip2-base`
- **训练数据**: `/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format.json`
- **训练样本数**: 9,966 条

### 硬件配置
- **GPU**: 1, 2, 3, 4 (4x NVIDIA 3090 24GB)
- **批次大小**: 32 (每卡 8)
- **梯度累积**: 2步
- **有效批次**: 64

### 训练参数
- **学习率**: 1e-5
- **训练轮数**: 5 epochs
- **优化器**: AdamW
- **调度器**: Cosine
- **混合精度**: BF16 + TF32

---

## 🚀 重新启动训练

参数已修复，可以重新启动训练：

```bash
# 方法1：直接运行
conda activate FGCLIP2
cd /media/data5/zhangquan/yyh/FG-CLIP
bash scripts/train/finetune_geotext.sh
```

```bash
# 方法2：后台运行（推荐）
cd /media/data5/zhangquan/yyh/FG-CLIP
nohup bash scripts/train/finetune_geotext.sh > finetune_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 查看日志
tail -f finetune_*.log
```

---

## 📊 预期训练时间

- **每个 epoch**: ~15-20 分钟
- **5 epochs**: ~1.5-2 小时
- **checkpoint 保存**: 每 500 步

---

## 🔍 监控命令

```bash
# 查看GPU使用
watch -n 1 nvidia-smi

# 查看训练进程
ps aux | grep train_fgclip2

# 实时查看日志
tail -f finetune_*.log

# 搜索损失值
grep "loss" finetune_*.log | tail -20
```

---

**最后更新**: 2025-10-23 01:20
**状态**: ✅ 准备就绪，可以开始训练




