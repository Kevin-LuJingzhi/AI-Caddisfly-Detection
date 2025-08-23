#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Half Mask Visualization Strategy for Caddisfly Detection
Half-mask visualization strategy for caddisfly larvae detection result display

Based on visualization code from untitled8.py and untitled11.py
Used to display detection results with semi-transparent mask overlay effects

Author: Lu Jingzhi  
Date: 2024
Colab Path: /content/drive/MyDrive/d2_project716/
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Dict
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog
import os


def create_half_mask_overlay(image: np.ndarray,
                             mask: np.ndarray,
                             alpha: float = 0.5,
                             color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Create semi-transparent mask overlay effect
    
    Args:
        image: Original image
        mask: Binary mask (0 or 255)
        alpha: Transparency (0.5 means semi-transparent)
        color: Mask color (B, G, R)
    
    Returns:
        overlay: Overlayed image
    """
    
    # Ensure mask is binary
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    
    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 127] = color
    
    # Semi-transparent overlay
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    
    # Add contour lines at mask edges
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 2)
    
    return overlay


def create_split_visualization(image: np.ndarray,
                              mask: np.ndarray,
                              split_position: float = 0.5,
                              direction: str = 'vertical') -> np.ndarray:
    """
    Create split visualization (half showing original image, half showing mask)
    
    Args:
        image: Original image
        mask: Binary mask
        split_position: Split position (0-1)
        direction: Split direction ('vertical' or 'horizontal')
    
    Returns:
        split_view: Split view
    """
    
    h, w = image.shape[:2]
    result = image.copy()
    
    # Create mask overlay
    overlay = create_half_mask_overlay(image, mask)
    
    if direction == 'vertical':
        split_x = int(w * split_position)
        result[:, split_x:] = overlay[:, split_x:]
        # Add split line
        cv2.line(result, (split_x, 0), (split_x, h), (255, 255, 255), 2)
    else:  # horizontal
        split_y = int(h * split_position)
        result[split_y:, :] = overlay[split_y:, :]
        # Add split line
        cv2.line(result, (0, split_y), (w, split_y), (255, 255, 255), 2)
    
    return result


def create_comparison_grid(image: np.ndarray,
                          masks: Dict[str, np.ndarray],
                          save_dirs: Dict[str, str],
                          img_name: str) -> None:
    """
    Create multi-visualization comparison grid
    Based on saving strategy from untitled8.py
    
    Args:
        image: Original image
        masks: Dictionary of different types of masks
        save_dirs: Dictionary of save directories
        img_name: Image name
    """
    
    # 1. Save binary mask (0 and 255)
    if 'best_mask' in masks:
        binary_mask = (masks['best_mask'] * 255).astype(np.uint8)
        mask_filename = img_name.rsplit('.', 1)[0] + "_mask.png"
        mask_path = os.path.join(save_dirs['binary_mask'], mask_filename)
        cv2.imwrite(mask_path, binary_mask)
    
    # 2. Save colored mask (for visualization)
    colored_mask = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
    if 'best_mask' in masks:
        colored_mask[masks['best_mask'] > 0] = [0, 255, 0]  # Green mask
        colored_mask_path = os.path.join(save_dirs['mask'], mask_filename)
        cv2.imwrite(colored_mask_path, colored_mask)
    
    # 3. Save annotated original image (overlay)
    overlay = create_half_mask_overlay(image, masks.get('best_mask', masks.get('refined_mask')))
    overlay_filename = img_name.rsplit('.', 1)[0] + "_overlay.jpg"
    overlay_path = os.path.join(save_dirs['overlay'], overlay_filename)
    cv2.imwrite(overlay_path, overlay)
    
    # 4. Save split view
    if 'refined_mask' in masks:
        split_view = create_split_visualization(image, masks['refined_mask'])
        split_filename = img_name.rsplit('.', 1)[0] + "_split.jpg"
        split_path = os.path.join(save_dirs.get('split', save_dirs['overlay']), split_filename)
        cv2.imwrite(split_path, split_view)
    
    print(f"✓ Saved all visualization results for {img_name}")


def visualize_antenna_emphasis(image: np.ndarray,
                              main_mask: np.ndarray,
                              antenna_mask: Optional[np.ndarray] = None,
                              top_ratio: float = 0.3) -> np.ndarray:
    """
    Visualization emphasizing antenna regions
    
    Args:
        image: Original image
        main_mask: Main body mask
        antenna_mask: Antenna mask (if available)
        top_ratio: Top region ratio
    
    Returns:
        emphasized: Emphasized image
    """
    
    h, w = image.shape[:2]
    result = image.copy()
    
    # Main body uses semi-transparent green
    main_overlay = create_half_mask_overlay(image, main_mask, alpha=0.3, color=(0, 255, 0))
    
    # If antenna mask is available, use brighter color
    if antenna_mask is not None:
        antenna_overlay = create_half_mask_overlay(main_overlay, antenna_mask, alpha=0.7, color=(0, 255, 255))
        result = antenna_overlay
    else:
        # Emphasize top region
        top_height = int(h * top_ratio)
        top_mask = main_mask.copy()
        top_mask[top_height:, :] = 0
        
        # Top region uses yellow highlight
        top_overlay = create_half_mask_overlay(main_overlay, top_mask, alpha=0.5, color=(0, 255, 255))
        result = top_overlay
    
    return result


def create_multi_instance_visualization(image: np.ndarray,
                                       instances,
                                       save_path: str,
                                       show_scores: bool = True) -> np.ndarray:
    """
    Create visualization for multi-instance detection
    Based on visualization strategy from untitled11.py
    
    Args:
        image: Original image
        instances: Detectron2 detection instances
        save_path: Save path
        show_scores: Whether to show scores
    
    Returns:
        vis_image: Visualization image
    """
    
    # Register temporary dataset for visualization
    MetadataCatalog.get("temp_viz").set(thing_classes=["specimen"])
    
    # Create visualizer
    v = Visualizer(image[:, :, ::-1], 
                  MetadataCatalog.get("temp_viz"), 
                  scale=1.0,
                  instance_mode=ColorMode.IMAGE_BW)
    
    # Draw instance predictions
    out = v.draw_instance_predictions(instances)
    vis_image = out.get_image()[:, :, ::-1]
    
    # If scores need to be displayed, add text
    if show_scores and hasattr(instances, 'scores'):
        scores = instances.scores.cpu().numpy()
        boxes = instances.pred_boxes.tensor.cpu().numpy()
        
        for box, score in zip(boxes, scores):
            x1, y1 = int(box[0]), int(box[1])
            cv2.putText(vis_image, f'{score:.2f}', 
                       (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 0), 2)
    
    # Save results
    cv2.imwrite(save_path, vis_image)
    
    return vis_image


def create_performance_comparison(original_image: np.ndarray,
                                 stage1_mask: np.ndarray,
                                 stage2_mask: np.ndarray,
                                 save_path: Optional[str] = None) -> None:
    """
    Create two-stage performance comparison visualization
    
    Args:
        original_image: Original image
        stage1_mask: Stage 1 mask
        stage2_mask: Stage 2 mask
        save_path: Save path
    """
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # First row: original image and masks from both stages
    axes[0, 0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(stage1_mask, cmap='gray')
    axes[0, 1].set_title('Stage 1: YOLO Detection')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(stage2_mask, cmap='gray')
    axes[0, 2].set_title('Stage 2: Mask R-CNN Refinement')
    axes[0, 2].axis('off')
    
    # Second row: overlay effects
    overlay1 = create_half_mask_overlay(original_image, stage1_mask, alpha=0.5, color=(255, 0, 0))
    axes[1, 0].imshow(cv2.cvtColor(overlay1, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title('Stage 1 Overlay')
    axes[1, 0].axis('off')
    
    overlay2 = create_half_mask_overlay(original_image, stage2_mask, alpha=0.5, color=(0, 255, 0))
    axes[1, 1].imshow(cv2.cvtColor(overlay2, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title('Stage 2 Overlay')
    axes[1, 1].axis('off')
    
    # Difference map
    diff = cv2.absdiff(stage2_mask, stage1_mask)
    axes[1, 2].imshow(diff, cmap='hot')
    axes[1, 2].set_title('Improvement (Stage2 - Stage1)')
    axes[1, 2].axis('off')
    
    plt.suptitle('Two-Stage Detection Performance Comparison', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Performance comparison chart saved to: {save_path}")
    
    plt.show()


# Main function example
if __name__ == "__main__":
    # Colab environment paths
    base_path = "/content/drive/MyDrive/d2_project716/"
    image_path = base_path + "dataset/image/sample.jpg"
    mask_path = base_path + "dataset/mask_training_unified/sample_mask.png"
    
    # Create save directories
    save_dirs = {
        'binary_mask': base_path + "output/binary_masks/",
        'mask': base_path + "output/colored_masks/",
        'overlay': base_path + "output/overlays/",
        'split': base_path + "output/split_views/"
    }
    
    for dir_path in save_dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    # Read image and mask
    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is not None and mask is not None:
        # Create various visualizations
        print("Generating visualization results...")
        
        # 1. Semi-transparent overlay
        overlay = create_half_mask_overlay(image, mask)
        cv2.imwrite(save_dirs['overlay'] + "half_mask_overlay.jpg", overlay)
        
        # 2. Split views
        split_v = create_split_visualization(image, mask, direction='vertical')
        cv2.imwrite(save_dirs['split'] + "split_vertical.jpg", split_v)
        
        split_h = create_split_visualization(image, mask, direction='horizontal')
        cv2.imwrite(save_dirs['split'] + "split_horizontal.jpg", split_h)
        
        # 3. Antenna emphasis
        antenna_vis = visualize_antenna_emphasis(image, mask)
        cv2.imwrite(save_dirs['overlay'] + "antenna_emphasis.jpg", antenna_vis)
        
        # 4. Batch save
        masks_dict = {
            'best_mask': mask,
            'refined_mask': mask  # Using same mask for example
        }
        
        create_comparison_grid(image, masks_dict, save_dirs, "sample.jpg")
        
        print("✓ All visualization results generated successfully!")