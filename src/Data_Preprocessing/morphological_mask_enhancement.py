#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Morphological Mask Enhancement for Caddisfly Larvae Detection

Morphological enhancement strategy based on 3×1 and 1×3 structural elements
mentioned in the paper. Extracted and organized from untitled11.py and untitled13.py

Author: Lu Jingzhi
Date: 2024
Colab Path: /content/drive/MyDrive/d2_project716/
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt


def enhance_antenna_mask(mask: np.ndarray, 
                         dilate_size: int = 3,
                         smooth_size: int = 5) -> np.ndarray:
    """
    Enhance antenna (AM) region masks
    Use directional structural elements to enhance elongated antenna structures
    
    Args:
        mask: Input binary mask (0-255)
        dilate_size: Dilation kernel size
        smooth_size: Smoothing kernel size
    
    Returns:
        Enhanced mask
    """
    
    # Ensure input is binary image
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    
    # 1. Use elliptical kernel for initial morphological closing to fill small gaps
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    enhanced_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    
    # 2. Define directional structural elements (3×1 and 1×3)
    directional_kernels = [
        # Horizontal direction (1×3)
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
        # Vertical direction (3×1)  
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)),
        # Small elliptical kernel for connection
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ]
    
    # 3. Perform dilation operation for each direction
    for kernel in directional_kernels:
        temp = cv2.dilate(enhanced_mask, kernel, iterations=1)
        enhanced_mask = cv2.bitwise_or(enhanced_mask, temp)
    
    # 4. Gaussian blur to smooth boundaries
    smoothed = cv2.GaussianBlur(enhanced_mask, (smooth_size, smooth_size), 0)
    
    # 5. Re-binarize
    _, refined = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    
    return refined


def enhance_top_structure_mask(mask: np.ndarray,
                               top_ratio: float = 0.3) -> np.ndarray:
    """
    Specifically enhance top structures (antennas are usually at the top of the head)
    Based on top enhancement strategy from untitled11.py
    
    Args:
        mask: Input mask
        top_ratio: Top region ratio
    
    Returns:
        Enhanced mask
    """
    
    h, w = mask.shape[:2]
    enhanced_top = mask.copy()
    
    # Get top region
    top_height = int(h * top_ratio)
    top_region = enhanced_top[:top_height, :]
    
    # Define multi-directional structural elements
    kernels = [
        # Vertical direction (for connecting vertical breaks)
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)),
        # Left diagonal direction
        np.array([[0, 0, 0, 0, 1],
                  [0, 0, 0, 1, 0],
                  [0, 0, 1, 0, 0],
                  [0, 1, 0, 0, 0],
                  [1, 0, 0, 0, 0]], dtype=np.uint8),
        # Right diagonal direction
        np.array([[1, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0, 0, 1]], dtype=np.uint8)
    ]
    
    # Closing operation to fill breaks first
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    top_region = cv2.morphologyEx(top_region, cv2.MORPH_CLOSE, close_kernel)
    
    # Perform slight dilation for each direction
    for kernel in kernels:
        temp = cv2.dilate(top_region, kernel, iterations=1)
        top_region = cv2.bitwise_or(top_region, temp)
    
    # Update top region
    enhanced_top[:top_height, :] = top_region
    
    return enhanced_top


def refine_mask_boundaries(mask: np.ndarray,
                          dilate_size: int = 3,
                          smooth_size: int = 5) -> np.ndarray:
    """
    Refine mask boundaries
    Based on boundary optimization strategy from untitled13.py
    
    Args:
        mask: Input mask
        dilate_size: Dilation size
        smooth_size: Smoothing kernel size
    
    Returns:
        Optimized mask
    """
    
    # Ensure it's a binary image
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    # Slight dilation to expand boundaries
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dilated = cv2.dilate(mask, kernel, iterations=1)
    
    # Gaussian blur to smooth boundaries
    smoothed = cv2.GaussianBlur(dilated, (smooth_size, smooth_size), 0)
    
    # Re-binarize
    _, refined = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    
    # Remove small noise regions
    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:  # Filter regions smaller than 100 pixels
            cv2.drawContours(refined, [contour], -1, 0, -1)
    
    return refined


def apply_full_enhancement_pipeline(mask: np.ndarray,
                                   enhance_top: bool = True,
                                   enhance_antenna: bool = True,
                                   refine_boundary: bool = True) -> np.ndarray:
    """
    Apply complete mask enhancement pipeline
    
    Args:
        mask: Input mask
        enhance_top: Whether to enhance top region
        enhance_antenna: Whether to enhance antenna structures
        refine_boundary: Whether to refine boundaries
    
    Returns:
        Fully enhanced mask
    """
    
    enhanced = mask.copy()
    
    # Step 1: Enhance top structures
    if enhance_top:
        enhanced = enhance_top_structure_mask(enhanced)
        print("✓ Top structure enhancement completed")
    
    # Step 2: Enhance antenna regions
    if enhance_antenna:
        enhanced = enhance_antenna_mask(enhanced)
        print("✓ Antenna region enhancement completed")
    
    # Step 3: Refine boundaries
    if refine_boundary:
        enhanced = refine_mask_boundaries(enhanced)
        print("✓ Boundary refinement completed")
    
    return enhanced


def visualize_enhancement(original_mask: np.ndarray,
                         enhanced_mask: np.ndarray,
                         save_path: Optional[str] = None):
    """
    Visualize enhancement effect comparison
    
    Args:
        original_mask: Original mask
        enhanced_mask: Enhanced mask
        save_path: Save path
    """
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original mask
    axes[0].imshow(original_mask, cmap='gray')
    axes[0].set_title('Original Mask')
    axes[0].axis('off')
    
    # Enhanced mask
    axes[1].imshow(enhanced_mask, cmap='gray')
    axes[1].set_title('Enhanced Mask')
    axes[1].axis('off')
    
    # Difference map
    diff = cv2.absdiff(enhanced_mask, original_mask)
    axes[2].imshow(diff, cmap='hot')
    axes[2].set_title('Enhancement Difference')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization results saved to: {save_path}")
    
    plt.show()


# Main function example
if __name__ == "__main__":
    # Example paths in Colab environment
    mask_path = "/content/drive/MyDrive/d2_project716/dataset/mask_training_unified/sample_mask.png"
    output_dir = "/content/drive/MyDrive/d2_project716/enhanced_masks/"
    
    # Read mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if mask is not None:
        # Apply complete enhancement pipeline
        enhanced = apply_full_enhancement_pipeline(
            mask,
            enhance_top=True,
            enhance_antenna=True,
            refine_boundary=True
        )
        
        # Save results
        output_path = output_dir + "enhanced_mask.png"
        cv2.imwrite(output_path, enhanced)
        
        # Visualization comparison
        visualize_enhancement(
            mask, 
            enhanced,
            save_path=output_dir + "comparison.png"
        )
        
        # Calculate enhancement statistics
        original_pixels = np.sum(mask > 127)
        enhanced_pixels = np.sum(enhanced > 127)
        increase_ratio = (enhanced_pixels - original_pixels) / original_pixels * 100
        
        print(f"\n📊 Enhancement Statistics:")
        print(f"Original mask pixels: {original_pixels}")
        print(f"Enhanced pixels: {enhanced_pixels}")
        print(f"Increase ratio: {increase_ratio:.1f}%")