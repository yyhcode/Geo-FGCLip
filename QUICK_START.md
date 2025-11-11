# GeoText-1652 评测快速开始指南

## 📋 前置条件

1. **环境激活**
   ```bash
   conda activate FGCLIP2
   ```

2. **检查路径**
   - 模型: `/media/data5/zhangquan/yyh/data/fg-clip2-base`
   - 测试数据: `/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json`
   - 图像根目录: `/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images`

## 🚀 运行评测

### 方法1：使用脚本（推荐）

```bash
# 激活环境
conda activate FGCLIP2

# 运行评测（使用 GPU 1,2）
cd /media/data5/zhangquan/yyh/FG-CLIP
bash scripts/eval/eval_geotext_quick.sh
```

### 方法2：直接运行 Python

```bash
conda activate FGCLIP2
cd /media/data5/zhangquan/yyh/FG-CLIP

# 指定 GPU
export CUDA_VISIBLE_DEVICES=1,2

python -m fgclip2.eval.geotext_retrieval \
    --model-path /media/data5/zhangquan/yyh/data/fg-clip2-base \
    --test-file /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json \
    --image-root /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images \
    --max-length 64 \
    --walk-type short \
    --image-batch-size 8 \
    --text-batch-size 256 \
    --k-values 1 5 10 \
    --device cuda
```

## ⚙️ GPU 配置说明

### 当前配置
- **使用 GPU**: 1, 2
- **原因**: GPU 0 已损坏

### 修改 GPU 设置

编辑 `scripts/eval/eval_geotext_quick.sh` 文件：

```bash
# 使用单个 GPU（如只用 GPU 1）
export CUDA_VISIBLE_DEVICES=1

# 使用 GPU 1 和 2（当前配置）
export CUDA_VISIBLE_DEVICES=1,2

# 使用 GPU 1,2,3,4
export CUDA_VISIBLE_DEVICES=1,2,3,4
```

或在命令行临时设置：
```bash
CUDA_VISIBLE_DEVICES=1,2 bash scripts/eval/eval_geotext_quick.sh
```

## 📊 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max-length` | 64 | 文本最大长度（短文本用64，长文本用196）|
| `--walk-type` | short | FG-CLIP编码模式（short/long/box）|
| `--image-batch-size` | 8 | 图像批次大小（根据显存调整）|
| `--text-batch-size` | 256 | 文本批次大小 |
| `--k-values` | 1 5 10 | 计算 Recall@K 的 K 值 |

### 显存优化建议

如果显存不足，可以调整：

**24GB 显存（3090）：**
- `--image-batch-size 4-8`（推荐 6）
- `--text-batch-size 256`

**16GB 显存：**
- `--image-batch-size 2-4`
- `--text-batch-size 128`

## 📈 预期输出

评测完成后会显示：

```
==================================================
SUMMARY
==================================================

Image-to-Text Retrieval:
  Recall@1: XX.XX%
  Recall@5: XX.XX%
  Recall@10: XX.XX%
  Mean: XX.XX%

Text-to-Image Retrieval:
  Recall@1: XX.XX%
  Recall@5: XX.XX%
  Recall@10: XX.XX%
  Mean: XX.XX%

Overall Mean: XX.XX%
==================================================
```

结果会保存在：`/media/data5/zhangquan/yyh/data/fg-clip2-base/geotext_results.txt`

## 🔍 测试数据集加载

在运行完整评测前，可以先测试数据集加载：

```bash
conda activate FGCLIP2
cd /media/data5/zhangquan/yyh/FG-CLIP

python scripts/eval/test_geotext_dataset.py
```

## ❗ 常见问题

### 1. 找不到模块错误
```bash
# 确保安装了所有依赖
pip install einops timm pillow tqdm
```

### 2. CUDA 内存不足
- 减小 `--image-batch-size`
- 尝试使用单个 GPU

### 3. 数据路径错误
检查：
```bash
ls /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json
ls /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images/
```

## 📞 下一步

评测完成后，根据结果可以：

1. **效果好** → 准备微调以进一步提升
2. **效果不理想** → 分析原因，调整参数
3. **对比原论文** → 分析差异，制定优化方案



