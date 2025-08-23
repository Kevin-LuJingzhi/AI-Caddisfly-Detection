#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Adaptive ROI Extraction with 10-15% Margin Strategy

ROI extraction module for two-stage detection system
Based on adaptive margin expansion strategy mentioned in the paper

Author: Lu Jingzhi
Date: 2024
Colab Path: /content/drive/MyDrive/d2_project716/
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
import torch
from detectron2.structures import Boxes, Instances


def calculate_adaptive_margin(bbox_width: float, 
                             bbox_height: float,
                             min_margin: float = 0.10,
                             max_margin: float = 0.15,
                             image_shape: Tuple[int, int] = None) -> Tuple[float, float]:
    """
    Calculate adaptive margin expansion ratio
    Dynamically adjust margin ratio based on bounding box size
    
    Args:
        bbox_width: Bounding box width
        bbox_height: Bounding box height
        min_margin: Minimum margin ratio (default 10%)
        max_margin: Maximum margin ratio (default 15%)
        image_shape: Image dimensions (height, width)
    
    Returns:
        (margin_x, margin_y): Margin ratios in x and y directions
    """
    
    # Calculate bounding box area
    bbox_area = bbox_width * bbox_height
    
    # If image dimensions are provided, calculate relative area
    if image_shape:
        img_area = image_shape[0] * image_shape[1]
        relative_area = bbox_area / img_area
        
        # Use larger margin for smaller targets, smaller margin for larger targets
        if relative_area < 0.01:  # Very small targets
            margin = max_margin
        elif relative_area > 0.1:  # Larger targets
            margin = min_margin
        else:
            # Linear interpolation
            margin = max_margin - (relative_area - 0.01) / 0.09 * (max_margin - min_margin)
    else:
        # Use middle value by default
        margin = (min_margin + max_margin) / 2
    
    # Can use different margin ratios for width and height
    aspect_ratio = bbox_width / bbox_height if bbox_height > 0 else 1
    
    if aspect_ratio > 2:  # Wide flat shape
        margin_x = margin * 1.2  # Slightly larger in horizontal direction
        margin_y = margin * 0.8  # Slightly smaller in vertical direction
    elif aspect_ratio < 0.5:  # Elongated shape
        margin_x = margin * 0.8
        margin_y = margin * 1.2
    else:  # Nearly square
        margin_x = margin
        margin_y = margin
    
    # Ensure margins are within reasonable range
    margin_x = np.clip(margin_x, min_margin, max_margin)
    margin_y = np.clip(margin_y, min_margin, max_margin)
    
    return margin_x, margin_y


def extract_roi_with_margin(image: np.ndarray,
                           bbox: List[float],
                           margin_ratio: float = 0.15,
                           adaptive: bool = True) -> Tuple[np.ndarray, Dict]:
    """
    Extract ROI region with margins
    
    Args:
        image: Input image
        bbox: Bounding box [x1, y1, x2, y2]
        margin_ratio: Margin ratio
        adaptive: Whether to use adaptive margins
    
    Returns:
        roi: ROI image
        info: ROI information dictionary
    """
    
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    
    # Calculate bounding box dimensions
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    
    # Calculate adaptive margins
    if adaptive:
        margin_x, margin_y = calculate_adaptive_margin(
            bbox_width, bbox_height, 
            min_margin=0.10, max_margin=0.15,
            image_shape=(h, w)
        )
    else:
        margin_x = margin_y = margin_ratio
    
    # Calculate expansion pixels
    expand_x = int(bbox_width * margin_x)
    expand_y = int(bbox_height * margin_y)
    
    # Expand bounding box
    roi_x1 = max(0, int(x1 - expand_x))
    roi_y1 = max(0, int(y1 - expand_y))
    roi_x2 = min(w, int(x2 + expand_x))
    roi_y2 = min(h, int(y2 + expand_y))
    
    # Extract ROI
    roi = image[roi_y1:roi_y2, roi_x1:roi_x2]
    
    # Record ROI information
    info = {
        'original_bbox': [x1, y1, x2, y2],
        'roi_bbox': [roi_x1, roi_y1, roi_x2, roi_y2],
        'margin_x': margin_x,
        'margin_y': margin_y,
        'expand_pixels': [expand_x, expand_y],
        'roi_shape': roi.shape,
        'scale_factor': 720 / max(roi.shape[:2])  # For subsequent scaling to 720px
    }
    
    return roi, info


def extract_top_region_roi(image: np.ndarray,
                          bbox: List[float],
                          top_focus: bool = True,
                          top_weight: float = 1.5) -> Tuple[np.ndarray, Dict]:
    """
    Extract ROI specifically for top region (antennas are usually at the top)
    
    Args:
        image: Input image
        bbox: Bounding box
        top_focus: Whether to focus on top region
        top_weight: Top region weight
    
    Returns:
        roi: ROI image
        info: ROI information
    """
    
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    
    # Base margins
    base_margin_x = 0.12
    base_margin_y = 0.12
    
    if top_focus:
        # Use larger margin for top region
        top_margin = base_margin_y * top_weight  # Top 15-18%
        bottom_margin = base_margin_y * 0.8  # Bottom 8-10%
        
        expand_x = int(bbox_width * base_margin_x)
        expand_top = int(bbox_height * top_margin)
        expand_bottom = int(bbox_height * bottom_margin)
        
        # Expand bounding box (more expansion at top)
        roi_x1 = max(0, int(x1 - expand_x))
        roi_y1 = max(0, int(y1 - expand_top))
        roi_x2 = min(w, int(x2 + expand_x))
        roi_y2 = min(h, int(y2 + expand_bottom))
    else:
        # Uniform expansion
        expand_x = int(bbox_width * base_margin_x)
        expand_y = int(bbox_height * base_margin_y)
        
        roi_x1 = max(0, int(x1 - expand_x))
        roi_y1 = max(0, int(y1 - expand_y))
        roi_x2 = min(w, int(x2 + expand_x))
        roi_y2 = min(h, int(y2 + expand_y))
    
    # Extract ROI
    roi = image[roi_y1:roi_y2, roi_x1:roi_x2]
    
    # Record information
    info = {
        'original_bbox': [x1, y1, x2, y2],
        'roi_bbox': [roi_x1, roi_y1, roi_x2, roi_y2],
        'top_focused': top_focus,
        'roi_shape': roi.shape
    }
    
    return roi, info


def batch_extract_rois(image: np.ndarray,
                      predictions: Instances,
                      max_size: int = 720,
                      adaptive: bool = True) -> List[Dict]:
    """
    Batch extract ROIs from multiple detection results
    
    Args:
        image: Input image
        predictions: Detectron2 prediction results
        max_size: Maximum ROI size
        adaptive: Use adaptive margins
    
    Returns:
        rois: List of ROIs
    """
    
    rois = []
    boxes = predictions.pred_boxes.tensor.cpu().numpy()
    scores = predictions.scores.cpu().numpy()
    
    for idx, (box, score) in enumerate(zip(boxes, scores)):
        # Extract ROI
        roi, info = extract_roi_with_margin(
            image, box, 
            adaptive=adaptive
        )
        
        # Scale to target size
        if max(roi.shape[:2]) > max_size:
            scale = max_size / max(roi.shape[:2])
            new_width = int(roi.shape[1] * scale)
            new_height = int(roi.shape[0] * scale)
            roi_resized = cv2.resize(roi, (new_width, new_height))
        else:
            roi_resized = roi
            scale = 1.0
        
        # Save ROI information
        roi_data = {
            'roi': roi_resized,
            'original_roi': roi,
            'bbox': box.tolist(),
            'score': float(score),
            'scale': scale,
            'info': info,
            'index': idx
        }
        
        rois.append(roi_data)
    
    return rois


def restore_roi_predictions(roi_predictions: Instances,
                           roi_info: Dict,
                           original_shape: Tuple[int, int]) -> Instances:
    """
    Map ROI prediction results back to original image coordinates
    
    Args:
        roi_predictions: Prediction results in ROI
        roi_info: ROI information
        original_shape: Original image dimensions
    
    Returns:
        mapped_predictions: Mapped prediction results
    """
    
    # Get ROI bounding box
    roi_x1, roi_y1, roi_x2, roi_y2 = roi_info['roi_bbox']
    
    # Get scaling factor
    scale = roi_info.get('scale_factor', 1.0)
    
    # Copy prediction results
    mapped = roi_predictions.to('cpu')
    
    # Map bounding boxes
    if hasattr(mapped, 'pred_boxes'):
        boxes = mapped.pred_boxes.tensor
        # First restore scaling
        boxes = boxes / scale
        # Then add ROI offset
        boxes[:, [0, 2]] += roi_x1
        boxes[:, [1, 3]] += roi_y1
        
        # Ensure within image bounds
        boxes[:, [0, 2]] = torch.clamp(boxes[:, [0, 2]], 0, original_shape[1])
        boxes[:, [1, 3]] = torch.clamp(boxes[:, [1, 3]], 0, original_shape[0])
    
    # Map masks
    if hasattr(mapped, 'pred_masks'):
        masks = mapped.pred_masks
        # Need more complex processing to map masks from ROI coordinate system back to original image
        # This requires more sophisticated handling
        pass
    
    return mapped


# Usage example in Colab environment
if __name__ == "__main__":
    from detectron2.config import get_cfg
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    
    # Configure paths
    image_path = "/content/drive/MyDrive/d2_project716/dataset/image/sample.jpg"
    model_path = "/content/drive/MyDrive/d2_project716/output/model_final.pth"
    
    # Load model configuration
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS = model_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    
    # Create predictor
    predictor = DefaultPredictor(cfg)
    
    # Read image
    image = cv2.imread(image_path)
    
    # Stage 1: Initial detection
    outputs = predictor(image)
    
    # Extract ROI
    rois = batch_extract_rois(
        image, 
        outputs["instances"],
        max_size=720,
        adaptive=True
    )
    
    print(f"Extracted {len(rois)} ROI regions")
    
    # Process each ROI for Stage 2
    for roi_data in rois:
        roi = roi_data['roi']
        info = roi_data['info']
        
        print(f"\nROI {roi_data['index']}:")
        print(f"  Original bbox: {roi_data['bbox']}")
        print(f"  ROI size: {roi.shape}")
        print(f"  Margin expansion: x={info['margin_x']:.1%}, y={info['margin_y']:.1%}")
        print(f"  Confidence: {roi_data['score']:.3f}")
        
        # Stage 2: Fine detection on ROI
        roi_outputs = predictor(roi)
        
        # Map results back to original image
        if len(roi_outputs["instances"]) > 0:
            mapped = restore_roi_predictions(
                roi_outputs["instances"],
                info,
                image.shape[:2]
            )
            print(f"  Detected {len(mapped)} fine structures")