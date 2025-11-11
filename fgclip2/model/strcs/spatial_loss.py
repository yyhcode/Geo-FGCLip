"""
Spatial Loss Module for FG-CLIP
Adapted from GeoText-1652 project
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools
from torchvision.ops import roi_align


class Mapper(nn.Module):
    """
    Map ROI features to fixed dimension.
    Adapted for 768-dim features (FG-CLIP).
    """
    def __init__(self, input_dim=768, output_dim=768):
        super(Mapper, self).__init__()
        torch.manual_seed(42)
        self.fc = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, num_patches, feature_dim)
        Returns:
            Tensor of shape (batch_size, output_dim)
        """
        x = self.fc(x)
        return x.mean(dim=1)


def roi_pooling_with_xyxy_coordinates(feature_map, rois, output_size=(12, 12)):
    """
    Extract ROI features using roi_align with (x1, y1, x2, y2) format.
    
    Args:
        feature_map: Tensor of shape [1, channels, height, width]
        rois: Tensor of shape [num_rois, 4]. Each row is (x1, y1, x2, y2) in normalized coordinates [0, 1].
        output_size: Tuple of 2 ints (height, width) for the output size.
    
    Returns:
        Tensor of shape [num_rois, channels, output_size[0], output_size[1]]
    """
    # Convert normalized coordinates to pixel coordinates
    h, w = feature_map.shape[2], feature_map.shape[3]
    
    # Scale to feature map coordinates
    roi_start_w = rois[:, 0] * w
    roi_start_h = rois[:, 1] * h
    roi_end_w = rois[:, 2] * w
    roi_end_h = rois[:, 3] * h
    
    # Prepare rois in the format [batch_index, x_min, y_min, x_max, y_max]
    # Since we're processing single image, batch_index is always 0
    rois_pixel_coordinates = torch.stack([
        torch.zeros(rois.shape[0], device=rois.device, dtype=rois.dtype),  # batch_index = 0
        roi_start_w,
        roi_start_h,
        roi_end_w,
        roi_end_h
    ], dim=1)
    
    # Extract the coordinate part (without batch_index) for roi_align
    rois_for_align = rois_pixel_coordinates[:, 1:]
    
    # Using roi_align
    output_align = roi_align(
        feature_map,
        [rois_for_align],
        output_size=output_size,
        spatial_scale=1.0,
        sampling_ratio=-1,
        aligned=True
    )
    
    return output_align


def compute_rela(bbox1, bbox2):
    """
    Compute spatial relationship between two bounding boxes.
    
    Args:
        bbox1: Tensor of shape (4,) containing (x1, y1, x2, y2) in normalized coordinates
        bbox2: Tensor of shape (4,) containing (x1, y1, x2, y2) in normalized coordinates
    
    Returns:
        Tensor of shape (2,) containing [horizontal_relation, vertical_relation]
        - horizontal_relation: 0=left, 1=center, 2=right
        - vertical_relation: 0=upper, 1=middle, 2=lower
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate center points and sizes
    cx1 = (x1_1 + x2_1) / 2
    cy1 = (y1_1 + y2_1) / 2
    w1 = x2_1 - x1_1
    h1 = y2_1 - y1_1
    
    cx2 = (x1_2 + x2_2) / 2
    cy2 = (y1_2 + y2_2) / 2
    
    # Calculate relative position
    len_x = cx1 - cx2
    len_y = cy1 - cy2
    
    # Horizontal relationship
    if abs(len_x) < 0.5 * w1:
        horizontal = 1  # 'Center'
    elif len_x > 0:
        horizontal = 0  # 'Left' (bbox1 is to the left of bbox2)
    else:
        horizontal = 2  # 'Right' (bbox1 is to the right of bbox2)
    
    # Vertical relationship
    if abs(len_y) < 0.5 * h1:
        vertical = 1  # 'Middle'
    elif len_y > 0:
        vertical = 0  # 'Upper' (bbox1 is above bbox2)
    else:
        vertical = 2  # 'Lower' (bbox1 is below bbox2)
    
    # Return tensor on the same device as input
    return torch.tensor([horizontal, vertical], dtype=torch.long, device=bbox1.device)


class BBoxCollector:
    """
    Collect bounding boxes for spatial relation computation.
    Groups boxes by batch index to ensure spatial relations are computed
    only within the same image.
    """
    def __init__(self, parent_model):
        self.parent = parent_model
        # Store boxes per batch index: {batch_idx: [bbox_info1, bbox_info2, ...]}
        self.collect_bbox = {}
    
    def update_bbox(self, batch_idx, bbox_info):
        """
        Add a bounding box to the collector.
        
        Args:
            batch_idx: Index of the image in the batch
            bbox_info: Dict containing:
                - 'bbox': Tensor of shape (4,) with (x1, y1, x2, y2)
                - 'feature_map': Tensor of shape (1, C, H, W)
        
        Returns:
            spatial_loss if at least 2 boxes are collected for this image, None otherwise
        """
        if batch_idx not in self.collect_bbox:
            self.collect_bbox[batch_idx] = []
        
        self.collect_bbox[batch_idx].append(bbox_info)
        
        # When we have at least 2 boxes for an image, compute spatial loss
        if len(self.collect_bbox[batch_idx]) >= 2:
            loss = self.calculate_loss(batch_idx)
            # Keep the boxes for potential future pairs
            # We'll clear them after processing in the forward method
            return loss
        
        return None
    
    def calculate_loss(self, batch_idx):
        """
        Calculate spatial relation loss for all box pairs in an image.
        
        Args:
            batch_idx: Index of the image in the batch
        
        Returns:
            Average spatial loss over all box pairs
        """
        bboxes = self.collect_bbox[batch_idx]
        
        if len(bboxes) < 2:
            return None
        
        # Generate all pairs of boxes
        permutations = list(itertools.permutations(bboxes, 2))
        total_loss = 0.0
        
        for pair in permutations:
            bbox_A = pair[0]['bbox']
            bbox_B = pair[1]['bbox']
            feature_map = pair[0]['feature_map']  # Use first box's feature map
            
            # Compute ground truth spatial relationship
            target_ids = compute_rela(bbox_A, bbox_B)
            
            # Compute spatial relation loss
            spatial_loss = self.parent._get_spatial_relation_loss(
                bbox_A, bbox_B, feature_map, target_ids
            )
            
            total_loss += spatial_loss
        
        # Return average loss over all pairs
        return total_loss / len(permutations) if len(permutations) > 0 else None
    
    def clear_batch(self, batch_idx):
        """Clear collected boxes for a specific batch index."""
        if batch_idx in self.collect_bbox:
            del self.collect_bbox[batch_idx]
    
    def clear_all(self):
        """Clear all collected boxes."""
        self.collect_bbox = {}

