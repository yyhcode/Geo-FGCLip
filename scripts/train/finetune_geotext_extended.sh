#!/bin/bash

# ==============================================================================
# GeoText-1652 扩展微调脚本 - 使用 FG-CLIP2-Base
# ==============================================================================
# 硬件: 4x NVIDIA 3090 (24GB each) - GPU 1,2,3,4
# 任务: 在 GeoText-1652 数据集上微调 FG-CLIP 模型 (扩展训练)
# ==============================================================================

# ---------- GPU 设置 ----------
export CUDA_VISIBLE_DEVICES=1,2,3,4
export NCCL_P2P_DISABLE=1  # 如果遇到NCCL问题可启用

# ---------- 路径配置 ----------
MODEL_PATH="/media/data5/zhangquan/yyh/data/fg-clip2-base"
TRAIN_DATA="/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format.json"
IMAGE_ROOT="/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images"
OUTPUT_DIR="/media/data5/zhangquan/yyh/FG-CLIP/output/geotext_finetune_extended_$(date +%Y%m%d_%H%M%S)"

# ---------- 训练参数 (优化后) ----------
NUM_GPUS=4
BATCH_SIZE=32              # 总批次大小 (每张卡 32/4=8)
GRADIENT_ACCUMULATION=2    # 梯度累积步数
LEARNING_RATE=2e-5         # 提高学习率 (从1e-5增加到2e-5)
NUM_EPOCHS=15              # 增加训练轮数 (从5增加到12)
WARMUP_RATIO=0.15          # 增加预热比例 (从0.1增加到0.15)
MAX_SEQ_LENGTH=196         # 文本最大长度
SAVE_STEPS=200             # 更频繁保存 (从500减少到200)
LOGGING_STEPS=25           # 更频繁记录 (从50减少到25)
EVAL_STEPS=200             # 每200步评估一次

# ---------- 数据参数 ----------
MAX_NUM_PATCHES=576        # 图像最大patch数
BOX_IMAGE_SIZE=384         # 图像大小

# ---------- 创建输出目录 ----------
mkdir -p ${OUTPUT_DIR}

echo "=============================================="
echo "GeoText-1652 扩展微调训练"
echo "=============================================="
echo "模型: ${MODEL_PATH}"
echo "训练数据: ${TRAIN_DATA}"
echo "输出目录: ${OUTPUT_DIR}"
echo "GPU设备: ${CUDA_VISIBLE_DEVICES}"
echo "总批次大小: ${BATCH_SIZE}"
echo "梯度累积: ${GRADIENT_ACCUMULATION}"
echo "有效批次: $((BATCH_SIZE * GRADIENT_ACCUMULATION))"
echo "学习率: ${LEARNING_RATE}"
echo "训练轮数: ${NUM_EPOCHS}"
echo "预热比例: ${WARMUP_RATIO}"
echo "评估步数: ${EVAL_STEPS}"
echo "=============================================="

# ---------- 运行训练 ----------
cd /media/data5/zhangquan/yyh/FG-CLIP

# 使用 torchrun 进行分布式训练
torchrun --nproc_per_node=${NUM_GPUS} \
    --master_port=29500 \
    fgclip2/train/train_fgclip2.py \
    --model_name_or_path ${MODEL_PATH} \
    --base_model ${MODEL_PATH} \
    --loss_type reduce \
    --data_path ${TRAIN_DATA} \
    --image_folder ${IMAGE_ROOT} \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size $((BATCH_SIZE / NUM_GPUS)) \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION} \
    --learning_rate ${LEARNING_RATE} \
    --warmup_ratio ${WARMUP_RATIO} \
    --lr_scheduler_type "cosine" \
    --logging_steps ${LOGGING_STEPS} \
    --save_strategy "steps" \
    --save_steps ${SAVE_STEPS} \
    --save_total_limit 5 \
    --eval_steps ${EVAL_STEPS} \
    --evaluation_strategy "steps" \
    --bf16 True \
    --tf32 True \
    --dataloader_num_workers 4 \
    --max_seq_length ${MAX_SEQ_LENGTH} \
    --max_num_patches ${MAX_NUM_PATCHES} \
    --box_image_size ${BOX_IMAGE_SIZE} \
    --add_box_loss True \
    --naflex_train True \
    --report_to "none" \
    --gradient_checkpointing True \
    --ddp_find_unused_parameters True \
    --load_best_model_at_end True \
    --metric_for_best_model "eval_loss" \
    --greater_is_better False

echo ""
echo "=============================================="
echo "训练完成！"
echo "模型保存在: ${OUTPUT_DIR}"
echo "=============================================="

# ---------- 训练完成后自动评测 ----------
echo ""
echo "开始评测微调后的模型..."
echo "=============================================="

# 找到最后保存的checkpoint
LAST_CHECKPOINT=$(ls -td ${OUTPUT_DIR}/checkpoint-* | head -1)

if [ -d "${LAST_CHECKPOINT}" ]; then
    echo "评测 checkpoint: ${LAST_CHECKPOINT}"
    
    # 复制模型文件到checkpoint目录
    cp -r ${MODEL_PATH}/* ${LAST_CHECKPOINT}/
    
    # 运行评测
    CUDA_VISIBLE_DEVICES=1,2 python -m fgclip2.eval.geotext_retrieval \
        --model-path ${LAST_CHECKPOINT} \
        --test-file /media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json \
        --image-root ${IMAGE_ROOT} \
        --max-length 64 \
        --walk-type short \
        --image-batch-size 8 \
        --text-batch-size 256 \
        --k-values 1 5 10 \
        --device cuda
    
    echo ""
    echo "评测完成！结果保存在: ${LAST_CHECKPOINT}/geotext_results.txt"
else
    echo "未找到checkpoint，跳过评测"
fi

echo ""
echo "=============================================="
echo "全部完成！"
echo "=============================================="
