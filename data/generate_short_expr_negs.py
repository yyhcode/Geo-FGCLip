#!/usr/bin/env python3
"""
生成 short_expr_negs 字段：检测颜色并替换生成负例。

使用方法：
    python generate_short_expr_negs.py

直接修改下面的变量即可使用。
"""

import json
import re
import random
from tqdm import tqdm
from typing import List, Tuple, Optional, Dict

# ==================== 配置变量 ====================
# 输入文件路径
INPUT_FILE = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format_enriched.json"

# 输出文件路径
OUTPUT_FILE = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format_enriched_color.json"

# 随机种子（固定以保证可复现）
RANDOM_SEED = 2025

# 生成负例数量
NUM_NEGATIVES = 5

# 颜色词表（常用英文颜色词，按长度从长到短排序以便优先匹配复合颜色）
COLOR_WORDS = [
    # 复合颜色（修饰词 + 基本色）
    "deep blue", "light green", "dark red", "bright yellow", "dark blue", "light blue",
    "dark green", "light yellow", "bright red", "dark brown", "light brown", "dark gray",
    "light gray", "dark grey", "light grey", "grass green", "sky blue", "navy blue",
    "forest green", "royal blue", "baby blue", "lime green", "olive green", "emerald green",
    "crimson red", "scarlet red", "cherry red", "burgundy red", "pale yellow", "golden yellow",
    "canary yellow", "lemon yellow", "burnt orange", "dark orange", "bright orange",
    "pale pink", "hot pink", "rose pink", "coral pink", "dusty pink", "lavender purple",
    "deep purple", "bright purple", "pale purple", "slate gray", "charcoal gray",
    "silver gray", "pearl white", "ivory white", "cream white", "off white",
    "jet black", "pitch black", "coal black", "midnight blue", "ocean blue",
    "turquoise blue", "teal blue", "emerald blue", "sage green", "mint green",
    "khaki green", "army green", "camo green", "neon green", "electric blue",
    "steel blue", "powder blue", "cornflower blue", "indigo blue",
    # 基本颜色
    "black", "white", "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "brown", "gray", "grey", "silver", "gold", "navy", "turquoise", "cyan", "magenta",
    "beige", "maroon", "olive", "teal", "lavender", "tan", "copper", "bronze", "amber",
    "coral", "salmon", "peach", "ivory", "cream", "champagne", "plum", "violet",
    "indigo", "azure", "aqua", "lime", "khaki", "rust", "burgundy", "crimson",
    "scarlet", "vermilion", "cobalt", "sapphire", "emerald", "jade", "mint",
    "forest", "olive", "sage", "chartreuse", "amber", "ochre", "sienna", "sepia",
    "taupe", "mauve", "fuchsia", "rose", "coral", "peach", "apricot", "terracotta"
]

# 将颜色词转为小写用于匹配（保留原始大小写用于替换）
COLOR_WORDS_LOWER = [color.lower() for color in COLOR_WORDS]
# ================================================


def find_first_color(text: str) -> Optional[Tuple[str, int, int]]:
    """
    在文本中找到第一个颜色词及其位置。
    
    Args:
        text: 输入文本
        
    Returns:
        (原始颜色词, 起始位置, 结束位置) 或 None
        例如: ("red", 10, 13) 或 ("deep blue", 20, 29)
    """
    text_lower = text.lower()
    
    # 按长度从长到短匹配，优先匹配复合颜色
    best_match = None
    best_start = len(text_lower)
    
    for i, color_lower in enumerate(COLOR_WORDS_LOWER):
        color_original = COLOR_WORDS[i]
        
        # 查找颜色词在文本中的位置（单词边界匹配，大小写不敏感）
        pattern = r'\b' + re.escape(color_lower) + r'\b'
        match = re.search(pattern, text_lower)
        if match:
            start, end = match.span()
            # 选择最靠前的匹配
            if start < best_start:
                best_start = start
                # 在原始文本中查找对应的实际位置（考虑大小写）
                # 由于我们已经用小写匹配，位置应该是对应的，但为了准确，我们再确认一次
                actual_text = text[start:end]  # 获取原始文本中对应位置的字符
                best_match = (color_original, start, end)
    
    return best_match


def replace_color_in_text(text: str, start_pos: int, end_pos: int, new_color: str) -> str:
    """
    在文本中指定位置替换颜色词。
    
    Args:
        text: 原始文本
        start_pos: 颜色词的起始位置（在原始文本中）
        end_pos: 颜色词的结束位置（在原始文本中）
        new_color: 新颜色词
        
    Returns:
        替换后的文本
    """
    # 获取原始颜色词以保持大小写风格
    original_color = text[start_pos:end_pos]
    
    # 确定新颜色的大小写
    if original_color.isupper():
        new_color_formatted = new_color.upper()
    elif original_color[0].isupper():
        new_color_formatted = new_color.capitalize()
    else:
        new_color_formatted = new_color.lower()
    
    # 替换
    result = text[:start_pos] + new_color_formatted + text[end_pos:]
    return result


def generate_negatives(short_expr: str, original_color_lower: str, color_start: int, color_end: int) -> Dict[str, str]:
    """
    生成负例列表。
    
    Args:
        short_expr: 原始短表达式
        original_color_lower: 检测到的原始颜色（小写）
        color_start: 颜色词在文本中的起始位置
        color_end: 颜色词在文本中的结束位置
        
    Returns:
        dict: {"0": "...", "1": "...", ...} 格式
    """
    # 获取所有可用颜色（排除原始颜色及其变体）
    available_colors = []
    for color in COLOR_WORDS:
        color_lower = color.lower()
        # 排除原始颜色本身，以及包含原始颜色的复合颜色（如原始是"blue"时排除"deep blue"）
        if color_lower != original_color_lower and original_color_lower not in color_lower:
            available_colors.append(color)
    
    # 如果可用颜色不足，使用基本颜色补充
    if len(available_colors) < NUM_NEGATIVES:
        basic_colors = ["black", "white", "red", "blue", "green", "yellow", "orange", "purple", 
                       "pink", "brown", "gray", "grey", "silver", "gold", "navy", "turquoise"]
        for bc in basic_colors:
            if bc not in available_colors and bc != original_color_lower:
                available_colors.append(bc)
    
    # 采样颜色（不重复）
    if len(available_colors) < NUM_NEGATIVES:
        # 如果还不够，允许重复采样
        sampled_colors = list(available_colors) * ((NUM_NEGATIVES // len(available_colors)) + 1)
        sampled_colors = sampled_colors[:NUM_NEGATIVES]
    else:
        sampled_colors = random.sample(available_colors, NUM_NEGATIVES)
    
    # 生成负例
    negatives = {}
    for i, new_color in enumerate(sampled_colors):
        neg_text = replace_color_in_text(short_expr, color_start, color_end, new_color)
        negatives[str(i)] = neg_text
    
    return negatives


def process_dataset(input_file: str, output_file: str):
    """
    处理整个数据集。
    
    Args:
        input_file: 输入JSON文件路径
        output_file: 输出JSON文件路径
    """
    print(f"\n{'='*60}")
    print(f"配置信息:")
    print(f"  输入文件: {input_file}")
    print(f"  输出文件: {output_file}")
    print(f"  随机种子: {RANDOM_SEED}")
    print(f"  负例数量: {NUM_NEGATIVES}")
    print(f"{'='*60}\n")
    
    # 设置随机种子
    random.seed(RANDOM_SEED)
    
    # 加载JSON文件
    print("正在加载JSON文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"已加载 {len(data)} 条数据")
    
    # 统计信息
    stats = {
        "total_items": len(data),
        "total_bboxes": 0,
        "bboxes_with_color": 0,
        "bboxes_without_color": 0,
        "generated_negs": 0
    }
    
    # 处理每条数据
    print("\n正在处理数据...")
    for item in tqdm(data, desc="Processing"):
        if "bbox_info" not in item:
            continue
        
        for bbox_info in item["bbox_info"]:
            stats["total_bboxes"] += 1
            
            short_expr = bbox_info.get("short_expr", "")
            if not short_expr:
                stats["bboxes_without_color"] += 1
                continue
            
            # 检测颜色
            color_result = find_first_color(short_expr)
            
            if color_result:
                # 找到颜色，生成负例
                original_color_phrase, color_start, color_end = color_result
                original_color_lower = original_color_phrase.lower()
                negatives = generate_negatives(short_expr, original_color_lower, color_start, color_end)
                
                # 更新字段
                bbox_info["short_expr_negs"] = negatives
                bbox_info["flag_short_neg"] = 1
                
                stats["bboxes_with_color"] += 1
                stats["generated_negs"] += 1
            else:
                # 没有颜色，保持原样（short_expr_negs 保持 {}，flag_short_neg 保持 0）
                stats["bboxes_without_color"] += 1
    
    # 保存结果
    print("\n正在保存结果...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    # 打印统计信息
    print("\n" + "="*60)
    print("处理完成！")
    print(f"  总条目数: {stats['total_items']}")
    print(f"  总bbox数: {stats['total_bboxes']}")
    print(f"  包含颜色的bbox: {stats['bboxes_with_color']}")
    print(f"  不包含颜色的bbox: {stats['bboxes_without_color']}")
    print(f"  已生成负例: {stats['generated_negs']}")
    print(f"  输出文件: {output_file}")
    print("="*60)
    
    # 打印示例
    print("\n示例结果:")
    example_count = 0
    for item in data:
        if "bbox_info" not in item:
            continue
        for bbox_info in item["bbox_info"]:
            if bbox_info.get("flag_short_neg") == 1 and bbox_info.get("short_expr_negs"):
                print(f"\n原始: {bbox_info.get('short_expr')}")
                print(f"负例: {json.dumps(bbox_info.get('short_expr_negs'), indent=2, ensure_ascii=False)}")
                example_count += 1
                if example_count >= 3:
                    break
        if example_count >= 3:
            break


if __name__ == "__main__":
    process_dataset(INPUT_FILE, OUTPUT_FILE)

