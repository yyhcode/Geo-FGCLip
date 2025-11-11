#!/bin/bash

# 一键启动 GeoText-1652 微调训练

echo "======================================================"
echo "  GeoText-1652 微调 - 一键启动"
echo "======================================================"
echo ""
echo "配置信息:"
echo "  - GPU: 1, 2, 3, 4"
echo "  - 批次大小: 32 (每卡 8)"
echo "  - 学习率: 1e-5"
echo "  - 训练轮数: 5"
echo "  - 训练数据: 9,966 条"
echo ""
echo "预计训练时间: 1.5-2 小时"
echo "======================================================"
echo ""

read -p "确认开始训练？(y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "开始训练..."
    conda activate FGCLIP2
    cd /media/data5/zhangquan/yyh/FG-CLIP
    bash scripts/train/finetune_geotext.sh
else
    echo "取消训练"
fi




