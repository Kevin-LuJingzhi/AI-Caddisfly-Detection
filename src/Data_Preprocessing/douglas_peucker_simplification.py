#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Douglas-Peucker Polygon Simplification for Caddisfly Contours

Used to simplify detected caddisfly larvae contours, reducing point count while preserving shape features

Author: Lu Jingzhi
Date: 2024
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


def douglas_peucker_simplification(contour: np.ndarray, 
                                  epsilon: float = 0.01,
                                  preserve_ratio: bool = True) -> np.ndarray:
    """
    Simplify contour using Douglas-Peucker algorithm
    
    Args:
        contour: Input contour point set
        epsilon: Simplification parameter (higher value = more simplification)
        preserve_ratio: Whether to adaptively adjust epsilon based on perimeter
    
    Returns:
        simplified_contour: Simplified contour
    """
    
    # Calculate contour perimeter
    perimeter = cv2.arcLength(contour, True)
    
    # Adaptive epsilon (percentage of perimeter)
    if preserve_ratio:
        epsilon_adaptive = epsilon * perimeter
    else:
        epsilon_adaptive = epsilon
    
    # Apply Douglas-Peucker algorithm
    simplified = cv2.approxPolyDP(contour, epsilon_adaptive, True)
    
    return simplified


def calculate_simplification_metrics(original: np.ndarray, 
                                    simplified: np.ndarray) -> dict:
    """
    Calculate metrics before and after simplification
    
    Args:
        original: Original contour
        simplified: Simplified contour
    
    Returns:
        metrics: Dictionary containing various metrics
    """
    
    # Point reduction rate
    original_points = len(original)
    simplified_points = len(simplified)
    reduction_rate = (original_points - simplified_points) / original_points * 100
    
    # Perimeter change
    original_perimeter = cv2.arcLength(original, True)
    simplified_perimeter = cv2.arcLength(simplified, True)
    perimeter_change = abs(original_perimeter - simplified_perimeter) / original_perimeter * 100
    
    # Area change
    original_area = cv2.contourArea(original)
    simplified_area = cv2.contourArea(simplified)
    area_change = abs(original_area - simplified_area) / original_area * 100 if original_area > 0 else 0
    
    # Hausdorff distance (shape similarity)
    hausdorff_dist = cv2.matchShapes(original, simplified, cv2.CONTOURS_MATCH_I2, 0)
    
    metrics = {
        'original_points': original_points,
        'simplified_points': simplified_points,
        'reduction_rate': reduction_rate,
        'original_perimeter': original_perimeter,
        'simplified_perimeter': simplified_perimeter,
        'perimeter_change': perimeter_change,
        'original_area': original_area,
        'simplified_area': simplified_area,
        'area_change': area_change,
        'hausdorff_distance': hausdorff_dist
    }
    
    return metrics


def adaptive_simplification(contour: np.ndarray,
                           target_points: int = 50,
                           max_iterations: int = 20) -> Tuple[np.ndarray, float]:
    """
    Adaptive simplification to target point count
    
    Args:
        contour: Input contour
        target_points: Target number of points
        max_iterations: Maximum number of iterations
    
    Returns:
        simplified: Simplified contour
        final_epsilon: Final epsilon value used
    """
    
    perimeter = cv2.arcLength(contour, True)
    
    # Binary search for appropriate epsilon
    epsilon_min = 0.0001
    epsilon_max = 0.1
    
    for _ in range(max_iterations):
        epsilon = (epsilon_min + epsilon_max) / 2
        epsilon_adaptive = epsilon * perimeter
        
        simplified = cv2.approxPolyDP(contour, epsilon_adaptive, True)
        current_points = len(simplified)
        
        if current_points == target_points:
            break
        elif current_points > target_points:
            epsilon_min = epsilon
        else:
            epsilon_max = epsilon
        
        # Close enough to target
        if abs(current_points - target_points) <= 2:
            break
    
    return simplified, epsilon


def multi_level_simplification(contour: np.ndarray,
                              levels: List[float] = [0.001, 0.005, 0.01, 0.02, 0.05]) -> List[np.ndarray]:
    """
    Multi-level simplification, generating contours of different precision
    
    Args:
        contour: Input contour
        levels: List of epsilon levels
    
    Returns:
        simplified_contours: List of simplified contours at different levels
    """
    
    simplified_contours = []
    
    for epsilon in levels:
        simplified = douglas_peucker_simplification(contour, epsilon, True)
        simplified_contours.append(simplified)
    
    return simplified_contours


def visualize_simplification(original: np.ndarray,
                            simplified_list: List[np.ndarray],
                            epsilon_values: List[float],
                            save_path: Optional[str] = None):
    """
    Visualize different levels of simplification effects
    
    Args:
        original: Original contour
        simplified_list: List of simplified contours
        epsilon_values: Corresponding epsilon values
        save_path: Save path
    """
    
    n_plots = len(simplified_list) + 1
    cols = 3
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes
    
    # Create blank image for drawing
    h, w = 500, 500
    
    # Original contour
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Normalize contour to image size
    normalized = normalize_contour(original, (w, h))
    cv2.drawContours(img, [normalized], -1, (0, 255, 0), 2)
    cv2.drawContours(img, [normalized], -1, (255, 0, 0), 1)
    
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f'Original\n{len(original)} points', fontweight='bold')
    axes[0].axis('off')
    
    # Simplified contours
    for i, (simplified, epsilon) in enumerate(zip(simplified_list, epsilon_values)):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        normalized_simplified = normalize_contour(simplified, (w, h))
        
        # Draw original contour (gray)
        normalized_orig = normalize_contour(original, (w, h))
        cv2.drawContours(img, [normalized_orig], -1, (128, 128, 128), 1)
        
        # Draw simplified contour (green)
        cv2.drawContours(img, [normalized_simplified], -1, (0, 255, 0), 2)
        
        # Draw vertices (red)
        for point in normalized_simplified:
            cv2.circle(img, tuple(point[0]), 3, (0, 0, 255), -1)
        
        metrics = calculate_simplification_metrics(original, simplified)
        
        axes[i+1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i+1].set_title(f'ε = {epsilon:.3f}\n{len(simplified)} points '
                           f'(-{metrics["reduction_rate"]:.1f}%)', 
                           fontweight='bold')
        axes[i+1].axis('off')
    
    # Hide extra subplots
    for j in range(len(simplified_list)+1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Douglas-Peucker Contour Simplification', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Simplification visualization saved to: {save_path}")
    
    plt.show()


def normalize_contour(contour: np.ndarray, 
                     target_size: Tuple[int, int]) -> np.ndarray:
    """
    Normalize contour to target size
    
    Args:
        contour: Input contour
        target_size: Target size (width, height)
    
    Returns:
        normalized: Normalized contour
    """
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Calculate scaling ratio
    scale = min(target_size[0] * 0.8 / w, target_size[1] * 0.8 / h)
    
    # Translate and scale
    normalized = contour.copy()
    normalized = normalized - [x, y]
    normalized = (normalized * scale).astype(np.int32)
    
    # Center
    offset_x = (target_size[0] - normalized[:, :, 0].max()) // 2
    offset_y = (target_size[1] - normalized[:, :, 1].max()) // 2
    normalized = normalized + [offset_x, offset_y]
    
    return normalized


def process_specimen_contour(mask: np.ndarray,
                            simplification_levels: List[float] = [0.001, 0.01, 0.02],
                            output_dir: str = None) -> dict:
    """
    Process specimen mask, extract and simplify contours
    
    Args:
        mask: Binary mask
        simplification_levels: Simplification levels
        output_dir: Output directory
    
    Returns:
        results: Processing results dictionary
    """
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if len(contours) == 0:
        print("No contours found!")
        return None
    
    # Select largest contour
    contour = max(contours, key=cv2.contourArea)
    
    print(f"Original contour: {len(contour)} points")
    
    # Multi-level simplification
    simplified_contours = []
    metrics_list = []
    
    for epsilon in simplification_levels:
        simplified = douglas_peucker_simplification(contour, epsilon, True)
        metrics = calculate_simplification_metrics(contour, simplified)
        
        simplified_contours.append(simplified)
        metrics_list.append(metrics)
        
        print(f"  ε={epsilon:.3f}: {len(simplified)} points "
              f"(-{metrics['reduction_rate']:.1f}%), "
              f"area change: {metrics['area_change']:.2f}%")
    
    # Adaptive simplification to target point count
    target_simplified, adaptive_epsilon = adaptive_simplification(contour, target_points=50)
    print(f"Adaptive simplification (target=50): {len(target_simplified)} points, ε={adaptive_epsilon:.4f}")
    
    # Visualization
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        visualize_simplification(
            contour, 
            simplified_contours,
            simplification_levels,
            save_path=f"{output_dir}/simplification_comparison.png"
        )
    
    results = {
        'original_contour': contour,
        'simplified_contours': simplified_contours,
        'metrics': metrics_list,
        'adaptive_simplified': target_simplified,
        'adaptive_epsilon': adaptive_epsilon
    }
    
    return results


def main():
    """
    Main function - demonstrate Douglas-Peucker simplification
    """
    
    # Example: process from mask file
    mask_path = "/content/drive/MyDrive/d2_project716/dataset/masks/sample_mask.png"
    output_dir = "/content/drive/MyDrive/d2_project716/douglas_peucker_results/"
    
    # Read mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if mask is not None:
        # Process contour
        results = process_specimen_contour(
            mask,
            simplification_levels=[0.001, 0.005, 0.01, 0.02, 0.05],
            output_dir=output_dir
        )
        
        if results:
            # Save simplified contour data
            import pickle
            with open(f"{output_dir}/simplified_contours.pkl", 'wb') as f:
                pickle.dump(results, f)
            
            print("\n✅ Douglas-Peucker simplification complete!")
            print(f"Results saved to: {output_dir}")
    else:
        print("Failed to load mask image!")


if __name__ == "__main__":
    main()