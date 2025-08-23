#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Six-Dimensional Performance Radar Charts for Caddisfly Detection
Six-dimensional performance radar charts - visualization for caddisfly detection system performance

Based on radar chart implementation from Untitled2.ipynb
Used to display multi-dimensional performance metrics of detection system

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D
import pandas as pd


class RadarAxes(PolarAxes):
    """Custom radar chart coordinate axes"""
    name = 'radar'
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_theta_zero_location('N')
        self.set_theta_direction(-1)
    
    def fill(self, *args, closed=True, **kwargs):
        return super().fill(closed=closed, *args, **kwargs)
    
    def plot(self, *args, **kwargs):
        lines = super().plot(*args, **kwargs)
        for line in lines:
            self._close_line(line)
        return lines
    
    def _close_line(self, line):
        x, y = line.get_data()
        if x[0] != x[-1]:
            x = np.append(x, x[0])
            y = np.append(y, y[0])
            line.set_data(x, y)
    
    def set_varlabels(self, labels):
        self.set_thetagrids(np.degrees(self.theta), labels)
    
    def _gen_axes_patch(self):
        return Circle((0.5, 0.5), 0.5)
    
    def _gen_axes_spines(self):
        spine = Spine(axes=self,
                     spine_type='circle',
                     path=Path.unit_circle())
        spine.set_transform(Affine2D().scale(.5).translate(.5, .5)
                          + self.transAxes)
        return {'polar': spine}


def create_performance_radar(metrics_dict, title="Model Performance Radar Chart", 
                            output_path=None):
    """
    Create six-dimensional performance radar chart
    
    Args:
        metrics_dict: Dictionary containing six performance metrics
        title: Chart title
        output_path: Save path
    """
    
    # Register custom projection
    register_projection(RadarAxes)
    
    # Six performance dimensions
    dimensions = ['mAP', 'mAR', 'F1-Score', 'IoU', 'Precision', 'Recall']
    
    # Ensure six dimensions of data
    values = []
    for dim in dimensions:
        if dim in metrics_dict:
            values.append(metrics_dict[dim])
        else:
            # Use default value if missing dimension
            values.append(0.0)
    
    # Create radar chart
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='radar')
    
    # Set angles
    theta = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False)
    ax.theta = theta
    
    # Draw radar chart
    values_closed = values + [values[0]]  # Close polygon
    theta_closed = np.append(theta, theta[0])
    
    # Fill area
    ax.fill(theta_closed, values_closed, color='#1E88E5', alpha=0.25)
    ax.plot(theta_closed, values_closed, color='#1E88E5', linewidth=2, 
           marker='o', markersize=8)
    
    # Set labels
    ax.set_varlabels(dimensions)
    
    # Set scale
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add value annotations
    for angle, value, dim in zip(theta, values, dimensions):
        x = angle
        y = value + 0.05  # Slight offset to avoid overlap
        ax.text(x, y, f'{value:.3f}', 
               horizontalalignment='center',
               verticalalignment='center',
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', 
                        facecolor='white', alpha=0.7))
    
    # Set title
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Radar chart saved to: {output_path}")
    
    plt.show()
    
    return fig, ax


def create_multi_model_radar(models_metrics, output_path=None):
    """
    Create multi-model comparison radar chart
    
    Args:
        models_metrics: Dictionary with model names as keys and performance metrics as values
        output_path: Save path
    """
    
    register_projection(RadarAxes)
    
    dimensions = ['mAP', 'mAR', 'F1-Score', 'IoU', 'Precision', 'Recall']
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='radar')
    
    theta = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False)
    ax.theta = theta
    
    # Color mapping
    colors = ['#1E88E5', '#43A047', '#E53935', '#FB8C00', '#8E24AA']
    
    # Draw each model
    for idx, (model_name, metrics) in enumerate(models_metrics.items()):
        values = [metrics.get(dim, 0.0) for dim in dimensions]
        values_closed = values + [values[0]]
        theta_closed = np.append(theta, theta[0])
        
        color = colors[idx % len(colors)]
        
        ax.fill(theta_closed, values_closed, color=color, alpha=0.15)
        ax.plot(theta_closed, values_closed, color=color, linewidth=2,
               marker='o', markersize=6, label=model_name)
    
    ax.set_varlabels(dimensions)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
    
    ax.set_title('Multi-Model Performance Comparison', 
                fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Multi-model radar chart saved to: {output_path}")
    
    plt.show()
    
    return fig, ax


def create_morphometric_radar(specimen_metrics, specimen_id="", output_path=None):
    """
    Create morphometric radar chart
    Used to display six-dimensional morphological features of a single specimen
    
    Args:
        specimen_metrics: Dictionary containing morphometric indicators
        specimen_id: Specimen ID
        output_path: Save path
    """
    
    register_projection(RadarAxes)
    
    # Six morphological dimensions
    dimensions = ['Circularity', 'Eccentricity', 'Solidity', 
                 'Extent', 'Compactness', 'Elongation']
    
    # Get values (normalized to 0-1 range)
    values = []
    for dim in dimensions:
        dim_lower = dim.lower()
        if dim_lower in specimen_metrics:
            # Assume values are already normalized
            values.append(specimen_metrics[dim_lower])
        else:
            values.append(0.5)  # Default middle value
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='radar')
    
    theta = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False)
    ax.theta = theta
    
    values_closed = values + [values[0]]
    theta_closed = np.append(theta, theta[0])
    
    # Use green color scheme
    ax.fill(theta_closed, values_closed, color='#2E7D32', alpha=0.3)
    ax.plot(theta_closed, values_closed, color='#2E7D32', linewidth=2,
           marker='o', markersize=8)
    
    ax.set_varlabels(dimensions)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add value annotations
    for angle, value, dim in zip(theta, values, dimensions):
        ax.text(angle, value + 0.05, f'{value:.2f}',
               horizontalalignment='center',
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3',
                        facecolor='white', alpha=0.7))
    
    title = f'Morphometric Profile - {specimen_id}' if specimen_id else 'Morphometric Profile'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Morphometric radar chart saved to: {output_path}")
    
    plt.show()
    
    return fig, ax


def create_stage_comparison_radar(stage1_metrics, stage2_metrics, output_path=None):
    """
    Create two-stage detection system performance comparison radar chart
    
    Args:
        stage1_metrics: Stage 1 (YOLO) performance metrics
        stage2_metrics: Stage 2 (Mask R-CNN) performance metrics
        output_path: Save path
    """
    
    models_metrics = {
        'Stage 1: YOLOv8': stage1_metrics,
        'Stage 2: Mask R-CNN': stage2_metrics
    }
    
    register_projection(RadarAxes)
    
    dimensions = ['mAP', 'mAR', 'F1-Score', 'IoU', 'Precision', 'Recall']
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='radar')
    
    theta = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False)
    ax.theta = theta
    
    # Stage 1 - Blue
    values1 = [stage1_metrics.get(dim, 0.0) for dim in dimensions]
    values1_closed = values1 + [values1[0]]
    theta_closed = np.append(theta, theta[0])
    
    ax.fill(theta_closed, values1_closed, color='#1565C0', alpha=0.2)
    ax.plot(theta_closed, values1_closed, color='#1565C0', linewidth=2,
           marker='o', markersize=8, label='Stage 1: YOLOv8')
    
    # Stage 2 - Green
    values2 = [stage2_metrics.get(dim, 0.0) for dim in dimensions]
    values2_closed = values2 + [values2[0]]
    
    ax.fill(theta_closed, values2_closed, color='#2E7D32', alpha=0.2)
    ax.plot(theta_closed, values2_closed, color='#2E7D32', linewidth=2,
           marker='s', markersize=8, label='Stage 2: Mask R-CNN')
    
    ax.set_varlabels(dimensions)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add improvement annotations
    improvements = []
    for v1, v2, dim in zip(values1, values2, dimensions):
        improvement = ((v2 - v1) / v1 * 100) if v1 > 0 else 0
        improvements.append(f'{dim}: +{improvement:.1f}%' if improvement > 0 else f'{dim}: {improvement:.1f}%')
    
    # Show improvements in legend
    ax.legend(loc='upper left', bbox_to_anchor=(1.1, 1.0))
    
    # Add improvement text box
    improvement_text = '\n'.join(improvements)
    ax.text(1.3, 0.5, 'Improvements:\n' + improvement_text,
           transform=ax.transAxes,
           fontsize=10,
           verticalalignment='center',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_title('Two-Stage Detection Performance Comparison',
                fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Stage comparison radar chart saved to: {output_path}")
    
    plt.show()
    
    return fig, ax


def main():
    """
    Main function - generate various radar charts
    """
    
    # Example data
    # Single model performance
    model_metrics = {
        'mAP': 0.892,
        'mAR': 0.876,
        'F1-Score': 0.883,
        'IoU': 0.812,
        'Precision': 0.905,
        'Recall': 0.862
    }
    
    # Two-stage comparison
    stage1_metrics = {
        'mAP': 0.756,
        'mAR': 0.742,
        'F1-Score': 0.748,
        'IoU': 0.693,
        'Precision': 0.812,
        'Recall': 0.695
    }
    
    stage2_metrics = {
        'mAP': 0.892,
        'mAR': 0.876,
        'F1-Score': 0.883,
        'IoU': 0.812,
        'Precision': 0.905,
        'Recall': 0.862
    }
    
    # Morphometric data
    morphometric_data = {
        'circularity': 0.72,
        'eccentricity': 0.65,
        'solidity': 0.88,
        'extent': 0.76,
        'compactness': 0.81,
        'elongation': 0.43
    }
    
    # Create output directory
    output_dir = "/content/drive/MyDrive/d2_project716/radar_charts/"
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate various radar charts
    print("Generating radar charts...")
    
    # 1. Single model performance radar chart
    create_performance_radar(model_metrics, 
                           title="Final Model Performance (6 Dimensions)",
                           output_path=f"{output_dir}/model_performance_radar.png")
    
    # 2. Two-stage comparison radar chart
    create_stage_comparison_radar(stage1_metrics, stage2_metrics,
                                 output_path=f"{output_dir}/stage_comparison_radar.png")
    
    # 3. Morphometric radar chart
    create_morphometric_radar(morphometric_data,
                            specimen_id="Sample_001",
                            output_path=f"{output_dir}/morphometric_radar.png")
    
    # 4. Multi-model comparison (if multiple models exist)
    multi_models = {
        'YOLOv8': stage1_metrics,
        'Mask R-CNN': stage2_metrics,
        'Two-Stage': model_metrics
    }
    create_multi_model_radar(multi_models,
                           output_path=f"{output_dir}/multi_model_radar.png")
    
    print("\n✅ All radar charts generated successfully!")


if __name__ == "__main__":
    main()