#!/bin/bash

# ==============================================================================
# GeoText-1652 Evaluation Script for FG-CLIP
# ==============================================================================
# This script evaluates FG-CLIP models on the GeoText-1652 benchmark
#
# Hardware: 4x NVIDIA 3090 (24GB each)
# Task: Drone-view image-text retrieval with spatial relations
# ==============================================================================

# ---------- Configuration ----------

# GPU Settings - Use GPU 1,2,3,4 (avoiding GPU 0)
export CUDA_VISIBLE_DEVICES=1,2,3,4

# Model Settings
MODEL_NAME="fg-clip2-base-finetuned-15epoch"
MODEL_PATH="/media/data5/zhangquan/yyh/FG-CLIP/output/geotext_finetune_20251023_214056/checkpoint-780"

# Data Settings
TEST_FILE="/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json"
IMAGE_ROOT="/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images"

# Processing Settings
MAX_LENGTH=64          # Text max length (64 for short captions, 196 for long captions)
WALK_TYPE="short"      # FG-CLIP walk type: 'short' for standard, 'long' for detailed
IMAGE_BATCH_SIZE=8     # Images per batch (adjust based on GPU memory)
TEXT_BATCH_SIZE=256    # Texts per batch

# Evaluation Settings
K_VALUES="1 5 10"      # Recall@K values to compute

# ---------- Run Evaluation ----------

echo "=============================================="
echo "GeoText-1652 Evaluation with FG-CLIP"
echo "=============================================="
echo "Model: ${MODEL_PATH}"
echo "Test File: ${TEST_FILE}"
echo "Image Root: ${IMAGE_ROOT}"
echo "GPU Devices: ${CUDA_VISIBLE_DEVICES}"
echo "=============================================="
echo ""

# Check if paths exist
if [ ! -f "${TEST_FILE}" ]; then
    echo "ERROR: Test file not found: ${TEST_FILE}"
    exit 1
fi

if [ ! -d "${IMAGE_ROOT}" ]; then
    echo "ERROR: Image root directory not found: ${IMAGE_ROOT}"
    exit 1
fi

# Run evaluation
python -m fgclip2.eval.geotext_retrieval \
    --model-path ${MODEL_PATH} \
    --test-file ${TEST_FILE} \
    --image-root ${IMAGE_ROOT} \
    --max-length ${MAX_LENGTH} \
    --walk-type ${WALK_TYPE} \
    --image-batch-size ${IMAGE_BATCH_SIZE} \
    --text-batch-size ${TEXT_BATCH_SIZE} \
    --k-values ${K_VALUES} \
    --device cuda

echo ""
echo "=============================================="
echo "Evaluation completed!"
echo "=============================================="

# ---------- Additional Evaluation Options ----------

# Uncomment below to evaluate with long captions
# echo ""
# echo "Running evaluation with LONG captions..."
# python -m fgclip2.eval.geotext_retrieval \
#     --model-path ${MODEL_PATH} \
#     --test-file ${TEST_FILE} \
#     --image-root ${IMAGE_ROOT} \
#     --max-length 196 \
#     --walk-type long \
#     --image-batch-size ${IMAGE_BATCH_SIZE} \
#     --text-batch-size ${TEXT_BATCH_SIZE} \
#     --k-values ${K_VALUES} \
#     --device cuda

# Uncomment below to evaluate on full test set (if available)
# echo ""
# echo "Running evaluation on FULL test set..."
# python -m fgclip2.eval.geotext_retrieval \
#     --model-path ${MODEL_PATH} \
#     --test-file "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_951_version.json" \
#     --image-root ${IMAGE_ROOT} \
#     --max-length ${MAX_LENGTH} \
#     --walk-type ${WALK_TYPE} \
#     --image-batch-size 4 \
#     --text-batch-size 256 \
#     --k-values ${K_VALUES} \
#     --device cuda

