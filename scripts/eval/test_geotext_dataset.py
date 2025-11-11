#!/usr/bin/env python3
"""
Quick test script to verify GeoText dataset loading.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, '/media/data5/zhangquan/yyh/FG-CLIP')

from fgclip2.eval.geotext_dataset import GeoTextEvalDataset

def test_dataset():
    """Test basic dataset loading and structure."""
    print("="*60)
    print("Testing GeoText Dataset Loading")
    print("="*60)
    
    test_file = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json"
    image_root = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images"
    
    # Check if files exist
    if not os.path.exists(test_file):
        print(f"ERROR: Test file not found: {test_file}")
        return False
    
    if not os.path.exists(image_root):
        print(f"ERROR: Image root not found: {image_root}")
        return False
    
    print(f"\nTest file: {test_file}")
    print(f"Image root: {image_root}")
    
    # Load dataset
    print("\nLoading dataset...")
    try:
        dataset = GeoTextEvalDataset(test_file, image_root)
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Print statistics
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)
    print(f"Total images: {len(dataset.image)}")
    print(f"Total texts: {len(dataset.text)}")
    print(f"Unique buildings: {len(set(dataset.img2building.values()))}")
    
    # Check first few mappings
    print("\n" + "="*60)
    print("Sample Mappings")
    print("="*60)
    print(f"\nImage 0:")
    print(f"  Path: {dataset.image[0]}")
    print(f"  Building ID: {dataset.img2building[0]}")
    print(f"  Associated texts: {dataset.img2txt[0]}")
    
    if len(dataset.img2txt[0]) > 0:
        first_text_id = dataset.img2txt[0][0]
        print(f"\nText {first_text_id}:")
        print(f"  Content: {dataset.text[first_text_id][:100]}...")
        print(f"  Associated image: {dataset.txt2img[first_text_id]}")
    
    # Try loading first image
    print("\n" + "="*60)
    print("Testing Image Loading")
    print("="*60)
    try:
        image, idx = dataset[0]
        print(f"Successfully loaded image 0:")
        print(f"  Size: {image.size}")
        print(f"  Mode: {image.mode}")
        print(f"  Index: {idx}")
    except Exception as e:
        print(f"ERROR loading image: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test a few more images
    print("\nTesting first 5 images...")
    for i in range(min(5, len(dataset))):
        try:
            image, idx = dataset[i]
            print(f"  Image {i}: ✓ (size={image.size})")
        except Exception as e:
            print(f"  Image {i}: ✗ ({e})")
    
    print("\n" + "="*60)
    print("Dataset Loading Test: PASSED ✓")
    print("="*60)
    return True


if __name__ == "__main__":
    success = test_dataset()
    sys.exit(0 if success else 1)



