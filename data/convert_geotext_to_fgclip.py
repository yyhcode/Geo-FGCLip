#!/usr/bin/env python3
"""
Convert GeoText-1652 dataset format to FG-CLIP training format.

GeoText format:
{
  "image_id": "0839/image-43.jpeg",
  "image": "train/0839/image-43.jpeg",
  "caption": "全局描述...",
  "sentences": ["区域描述1", "区域描述2", ...],
  "bboxes": [[cx, cy, w, h], [...], ...]
}

FG-CLIP format:
{
  "f_path": "train/0839/image-43.jpeg",
  "caption": "全局描述",
  "short_caption": "",  # Reserved field, empty for now
  "bbox_info": [
    {
      "bbox": [x1, y1, x2, y2],
      "short_expr": "区域描述",
      "long_expr": "区域描述",
      "flag_short_neg": 0,  # Reserved: 0 for no hard negatives
      "short_expr_negs": {}  # Reserved: empty dict for hard negative samples
    }
  ]
}
"""

import json
import os
import argparse
from tqdm import tqdm


def convert_bbox_format(bbox, image_width=512, image_height=512):
    """
    Convert GeoText bbox [cx, cy, w, h] (normalized) to FG-CLIP [x1, y1, x2, y2] (normalized).
    
    Args:
        bbox: [cx, cy, w, h] where all values are in [0, 1]
        image_width: image width (for reference, not used in conversion)
        image_height: image height (for reference, not used in conversion)
    
    Returns:
        [x1, y1, x2, y2] where all values are in [0, 1]
    """
    cx, cy, w, h = bbox[:4]
    
    # Convert center-width-height to corners
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    
    # Clip to [0, 1]
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    
    return [x1, y1, x2, y2]


def convert_geotext_to_fgclip(geotext_data, image_root="train", include_global=True):
    """
    Convert a single GeoText entry to FG-CLIP format.
    
    Args:
        geotext_data: Single entry from GeoText JSON
        image_root: Root directory prefix to keep (e.g., "train/")
        include_global: Whether to include global caption
    
    Returns:
        FG-CLIP format dict
    """
    # Extract image path (keep the full path with train/ prefix)
    image_path = geotext_data["image"]
    # Don't remove the prefix, we need it for the actual file location
    
    # Get global caption
    caption = geotext_data.get("caption", "")
    if isinstance(caption, list):
        caption = caption[0] if caption else ""
    
    # Short caption: reserved field, leave empty for now
    short_caption = ""
    
    # Process bounding boxes and sentences
    bbox_info = []
    sentences = geotext_data.get("sentences", [])
    bboxes = geotext_data.get("bboxes", [])
    
    # Match sentences with bboxes
    for i, (sentence, bbox) in enumerate(zip(sentences, bboxes)):
        # Skip null or invalid bboxes
        if bbox is None:
            continue
        
        # Skip invalid bboxes (check if it's a valid list with at least 4 elements)
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        
        # Skip if width or height is invalid
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        
        # Convert bbox format from [cx, cy, w, h] to [x1, y1, x2, y2]
        bbox_converted = convert_bbox_format(bbox)
        
        # Create bbox_info entry with reserved fields for FGCLIP
        bbox_entry = {
            "bbox": bbox_converted,
            "short_expr": sentence.strip() if sentence else "",
            "long_expr": sentence.strip() if sentence else "",  # For GeoText, short and long are the same
            # Reserved fields for FGCLIP hard negative training
            "flag_short_neg": 0,  # 0 = no hard negatives, 1 = has hard negatives
            "short_expr_negs": {}  # Reserved: empty dict for now, will contain negative samples later
        }
        bbox_info.append(bbox_entry)
    
    # Create FG-CLIP format entry
    fgclip_entry = {
        "f_path": image_path,
        "caption": caption,
        "short_caption": short_caption,  # Reserved field, empty for now
        "bbox_info": bbox_info
    }
    
    return fgclip_entry


def convert_dataset(input_file, output_file, image_root="train"):
    """
    Convert entire GeoText dataset to FG-CLIP format.
    
    Args:
        input_file: Path to GeoText JSON file
        output_file: Path to output FG-CLIP JSON file
        image_root: Root directory prefix
    """
    print(f"Loading GeoText data from: {input_file}")
    with open(input_file, 'r') as f:
        geotext_data = json.load(f)
    
    print(f"Total entries: {len(geotext_data)}")
    
    fgclip_data = []
    skipped = 0
    
    print("Converting dataset...")
    for entry in tqdm(geotext_data):
        try:
            fgclip_entry = convert_geotext_to_fgclip(entry, image_root=image_root)
            
            # Only keep entries with at least one valid bbox
            if fgclip_entry["bbox_info"]:
                fgclip_data.append(fgclip_entry)
            else:
                skipped += 1
        except Exception as e:
            print(f"Error converting entry: {e}")
            skipped += 1
    
    print(f"\nConversion complete!")
    print(f"  Total entries: {len(geotext_data)}")
    print(f"  Converted: {len(fgclip_data)}")
    print(f"  Skipped: {skipped}")
    
    # Save converted data
    print(f"\nSaving to: {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(fgclip_data, f, indent=2, ensure_ascii=False)
    
    print("Done!")
    
    # Print sample
    if fgclip_data:
        print("\nSample converted entry:")
        print(json.dumps(fgclip_data[0], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description='Convert GeoText-1652 to FG-CLIP format')
    
    parser.add_argument('--input', type=str, required=True,
                        help='Input GeoText JSON file')
    parser.add_argument('--output', type=str, required=True,
                        help='Output FG-CLIP JSON file')
    parser.add_argument('--image-root', type=str, default='train',
                        help='Image root directory prefix to remove')
    
    args = parser.parse_args()
    
    convert_dataset(args.input, args.output, args.image_root)


if __name__ == "__main__":
    main()

