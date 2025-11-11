#!/usr/bin/env python3
"""
统计 flag_short_neg = 1 的个数

使用方法：
    python count_flag_short_neg.py

直接修改下面的变量即可使用。
"""

import json
from tqdm import tqdm

# ==================== 配置变量 ====================
# 输入文件路径
INPUT_FILE = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format_enriched_color.json"
# ================================================


def count_flag_short_neg(input_file: str):
    """
    统计 flag_short_neg = 1 的个数
    
    Args:
        input_file: 输入JSON文件路径
    """
    print(f"\n{'='*60}")
    print(f"统计文件: {input_file}")
    print(f"{'='*60}\n")
    
    # 加载JSON文件
    print("正在加载JSON文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"已加载 {len(data)} 条数据\n")
    
    # 统计信息
    total_items = len(data)
    total_bboxes = 0
    flag_short_neg_count = 0
    flag_short_neg_zero_count = 0
    
    # 处理每条数据
    print("正在统计...")
    for item in tqdm(data, desc="Processing"):
        if "bbox_info" not in item:
            continue
        
        for bbox_info in item["bbox_info"]:
            total_bboxes += 1
            
            flag_short_neg = bbox_info.get("flag_short_neg", 0)
            if flag_short_neg == 1:
                flag_short_neg_count += 1
            elif flag_short_neg == 0:
                flag_short_neg_zero_count += 1
    
    # 打印统计信息
    print("\n" + "="*60)
    print("统计结果:")
    print(f"  总条目数: {total_items}")
    print(f"  总bbox数: {total_bboxes}")
    print(f"  flag_short_neg = 1 的数量: {flag_short_neg_count}")
    print(f"  flag_short_neg = 0 的数量: {flag_short_neg_zero_count}")
    if total_bboxes > 0:
        percentage = (flag_short_neg_count / total_bboxes) * 100
        print(f"  flag_short_neg = 1 的占比: {percentage:.2f}%")
    print("="*60 + "\n")


if __name__ == "__main__":
    count_flag_short_neg(INPUT_FILE)













