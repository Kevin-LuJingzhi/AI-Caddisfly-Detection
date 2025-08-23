#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Detection Result Visualizer for Caddisfly Larvae Detection
Professional visualization of detection results with confidence scores

Implements comprehensive visualization features:
- Confidence score display and color coding
- Bounding box and mask overlay rendering
- Batch result visualization
- Statistical analysis plots
- Export capabilities for publications

Author: Lu Jingzhi
Date: 2024
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon
import seaborn as sns
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from detectron2.structures import BoxMode, Instances
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog
import torch
import os
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DetectionResultVisualizer:
    """
    Advanced visualization system for caddisfly larvae detection results
    Provides publication-quality visualizations with customizable styling
    """
    
    def __init__(self, class_names: List[str] = None, confidence_threshold: float = 0.5):
        """
        Initialize detection result visualizer
        
        Args:
            class_names: List of class names for detection
            confidence_threshold: Minimum confidence for visualization
        """
        # Default class names for caddisfly detection
        self.class_names = class_names or [
            'background', 'caddisfly_larvae', 'fca_region', 'anterior_margin'
        ]
        
        self.confidence_threshold = confidence_threshold
        
        # Professional color palette
        self.colors = {
            'high_confidence': '#2E7D32',    # Dark green (>0.8)
            'medium_confidence': '#F57C00',   # Orange (0.5-0.8)
            'low_confidence': '#E53E3E',     # Red (0.3-0.5)
            'background': '#424242',         # Gray
            'text': '#FFFFFF',               # White text
            'bbox': '#1565C0',               # Blue for bounding boxes
            'mask': '#4CAF50'                # Green for masks
        }
        
        # Visualization settings
        self.font_scale = 0.6
        self.line_thickness = 2
        self.alpha = 0.4  # Transparency for masks
        
        # Statistics tracking
        self.detection_stats = []
        self.visualization_history = []
        
        # Setup matplotlib style
        self._setup_plot_style()
    
    def _setup_plot_style(self):
        """Setup professional plotting style"""
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Configure matplotlib for publication quality
        plt.rcParams.update({
            'font.size': 12,
            'font.weight': 'bold',
            'axes.titleweight': 'bold',
            'axes.labelweight': 'bold',
            'figure.titleweight': 'bold',
            'legend.fontsize': 10,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10
        })
    
    def get_confidence_color(self, confidence: float) -> str:
        """
        Get color based on confidence score
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            Color hex code
        """
        if confidence >= 0.8:
            return self.colors['high_confidence']
        elif confidence >= 0.5:
            return self.colors['medium_confidence']
        else:
            return self.colors['low_confidence']
    
    def visualize_single_detection(self, image: np.ndarray, 
                                 predictions: Dict,
                                 show_confidence: bool = True,
                                 show_masks: bool = True,
                                 save_path: str = None) -> np.ndarray:
        """
        Visualize detection results on a single image
        
        Args:
            image: Input image (BGR format)
            predictions: Detection predictions from model
            show_confidence: Whether to display confidence scores
            show_masks: Whether to display segmentation masks
            save_path: Optional path to save visualization
            
        Returns:
            Visualized image with detections
        """
        # Convert BGR to RGB for visualization
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        vis_image = image_rgb.copy()
        
        # Extract predictions
        if 'instances' in predictions:
            instances = predictions['instances']
            
            if len(instances) > 0:
                boxes = instances.pred_boxes.tensor.cpu().numpy()
                scores = instances.scores.cpu().numpy()
                classes = instances.pred_classes.cpu().numpy()
                
                # Get masks if available
                masks = None
                if hasattr(instances, 'pred_masks') and show_masks:
                    masks = instances.pred_masks.cpu().numpy()
                
                # Draw each detection
                for i in range(len(boxes)):
                    if scores[i] >= self.confidence_threshold:
                        # Get detection info
                        box = boxes[i]
                        score = scores[i]
                        class_id = classes[i]
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}'
                        
                        # Get color based on confidence
                        color = self.get_confidence_color(score)
                        color_rgb = self._hex_to_rgb(color)
                        
                        # Draw bounding box
                        x1, y1, x2, y2 = box.astype(int)
                        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color_rgb, self.line_thickness)
                        
                        # Draw mask if available
                        if masks is not None and i < len(masks):
                            mask = masks[i]
                            colored_mask = np.zeros_like(vis_image)
                            colored_mask[mask] = color_rgb
                            vis_image = cv2.addWeighted(vis_image, 1 - self.alpha, colored_mask, self.alpha, 0)
                        
                        # Add label with confidence
                        if show_confidence:
                            label = f'{class_name}: {score:.2f}'
                        else:
                            label = class_name
                        
                        # Calculate label position
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 2)[0]
                        label_y = max(y1 - 10, label_size[1] + 10)
                        
                        # Draw label background
                        cv2.rectangle(vis_image, 
                                    (x1, label_y - label_size[1] - 10),
                                    (x1 + label_size[0] + 10, label_y + 5),
                                    color_rgb, -1)
                        
                        # Draw label text
                        cv2.putText(vis_image, label, (x1 + 5, label_y - 5),
                                  cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 
                                  self._hex_to_rgb(self.colors['text']), 2)
                
                # Update statistics
                self._update_detection_stats(instances)
        
        # Save visualization if path provided
        if save_path:
            vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, vis_image_bgr)
        
        return vis_image
    
    def visualize_batch_results(self, images: List[np.ndarray],
                              predictions_list: List[Dict],
                              titles: List[str] = None,
                              grid_size: Tuple[int, int] = None,
                              save_path: str = None) -> plt.Figure:
        """
        Visualize batch detection results in a grid layout
        
        Args:
            images: List of input images
            predictions_list: List of prediction dictionaries
            titles: Optional titles for each image
            grid_size: Grid layout (rows, cols)
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        n_images = len(images)
        
        # Determine grid size if not provided
        if grid_size is None:
            cols = min(4, n_images)
            rows = (n_images + cols - 1) // cols
        else:
            rows, cols = grid_size
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if n_images == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        
        # Process each image
        for i in range(n_images):
            row = i // cols
            col = i % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            
            # Visualize detection
            vis_image = self.visualize_single_detection(
                images[i], predictions_list[i], 
                show_confidence=True, show_masks=True
            )
            
            # Display image
            ax.imshow(vis_image)
            ax.axis('off')
            
            # Set title
            if titles and i < len(titles):
                title = titles[i]
            else:
                # Generate automatic title with detection count
                if 'instances' in predictions_list[i]:
                    n_detections = len(predictions_list[i]['instances'])
                    title = f'Image {i+1} ({n_detections} detections)'
                else:
                    title = f'Image {i+1}'
            
            ax.set_title(title, fontweight='bold')
        
        # Hide unused subplots
        for i in range(n_images, rows * cols):
            row = i // cols
            col = i % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.axis('off')
        
        plt.suptitle('Caddisfly Larvae Detection Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Batch visualization saved to: {save_path}")
        
        return fig
    
    def create_confidence_distribution_plot(self, predictions_list: List[Dict],
                                          save_path: str = None) -> plt.Figure:
        """
        Create confidence score distribution analysis
        
        Args:
            predictions_list: List of prediction dictionaries
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        # Collect all confidence scores
        all_scores = []
        class_scores = {name: [] for name in self.class_names}
        
        for predictions in predictions_list:
            if 'instances' in predictions and len(predictions['instances']) > 0:
                instances = predictions['instances']
                scores = instances.scores.cpu().numpy()
                classes = instances.pred_classes.cpu().numpy()
                
                all_scores.extend(scores)
                
                for score, class_id in zip(scores, classes):
                    if class_id < len(self.class_names):
                        class_scores[self.class_names[class_id]].append(score)
        
        if not all_scores:
            print("No detections found for confidence analysis")
            return None
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Overall confidence distribution
        ax1 = axes[0, 0]
        ax1.hist(all_scores, bins=20, alpha=0.7, color=self.colors['medium_confidence'],
                edgecolor='black', density=True)
        ax1.axvline(np.mean(all_scores), color=self.colors['high_confidence'], 
                   linestyle='--', linewidth=2, label=f'Mean: {np.mean(all_scores):.3f}')
        ax1.axvline(self.confidence_threshold, color=self.colors['low_confidence'],
                   linestyle='--', linewidth=2, label=f'Threshold: {self.confidence_threshold}')
        ax1.set_xlabel('Confidence Score', fontweight='bold')
        ax1.set_ylabel('Density', fontweight='bold')
        ax1.set_title('Overall Confidence Distribution', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Class-wise confidence comparison
        ax2 = axes[0, 1]
        class_means = []
        class_labels = []
        
        for class_name, scores in class_scores.items():
            if scores:  # Only include classes with detections
                class_means.append(np.mean(scores))
                class_labels.append(class_name)
        
        if class_means:
            bars = ax2.bar(class_labels, class_means, 
                          color=[self.colors['high_confidence'], self.colors['medium_confidence'], 
                                self.colors['bbox'], self.colors['mask']][:len(class_labels)])
            ax2.set_ylabel('Mean Confidence', fontweight='bold')
            ax2.set_title('Mean Confidence by Class', fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, mean_val in zip(bars, class_means):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
            
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 3. Confidence vs Detection count
        ax3 = axes[1, 0]
        
        # Bin confidence scores and count detections
        confidence_bins = np.linspace(0, 1, 11)
        bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
        bin_counts = np.histogram(all_scores, bins=confidence_bins)[0]
        
        ax3.bar(bin_centers, bin_counts, width=0.08, alpha=0.7,
               color=self.colors['medium_confidence'], edgecolor='black')
        ax3.set_xlabel('Confidence Score', fontweight='bold')
        ax3.set_ylabel('Detection Count', fontweight='bold')
        ax3.set_title('Detection Count vs Confidence', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Cumulative confidence distribution
        ax4 = axes[1, 1]
        
        sorted_scores = np.sort(all_scores)
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
        
        ax4.plot(sorted_scores, cumulative, color=self.colors['high_confidence'], linewidth=2)
        ax4.axvline(self.confidence_threshold, color=self.colors['low_confidence'],
                   linestyle='--', linewidth=2, label=f'Threshold: {self.confidence_threshold}')
        ax4.set_xlabel('Confidence Score', fontweight='bold')
        ax4.set_ylabel('Cumulative Probability', fontweight='bold')
        ax4.set_title('Cumulative Confidence Distribution', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle('Detection Confidence Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Confidence analysis saved to: {save_path}")
        
        return fig
    
    def create_detection_summary_report(self, images: List[np.ndarray],
                                      predictions_list: List[Dict],
                                      image_names: List[str] = None,
                                      save_path: str = None) -> pd.DataFrame:
        """
        Create comprehensive detection summary report
        
        Args:
            images: List of input images
            predictions_list: List of prediction dictionaries
            image_names: Optional image names
            save_path: Optional path to save report
            
        Returns:
            DataFrame with detection summary
        """
        report_data = []
        
        for i, (image, predictions) in enumerate(zip(images, predictions_list)):
            # Basic image info
            image_name = image_names[i] if image_names else f"image_{i+1:03d}"
            height, width = image.shape[:2]
            
            # Initialize detection counts
            total_detections = 0
            class_counts = {name: 0 for name in self.class_names}
            confidence_scores = []
            
            # Process predictions
            if 'instances' in predictions and len(predictions['instances']) > 0:
                instances = predictions['instances']
                scores = instances.scores.cpu().numpy()
                classes = instances.pred_classes.cpu().numpy()
                
                # Filter by confidence threshold
                valid_mask = scores >= self.confidence_threshold
                valid_scores = scores[valid_mask]
                valid_classes = classes[valid_mask]
                
                total_detections = len(valid_scores)
                confidence_scores = valid_scores.tolist()
                
                # Count by class
                for class_id in valid_classes:
                    if class_id < len(self.class_names):
                        class_counts[self.class_names[class_id]] += 1
            
            # Create report entry
            report_entry = {
                'Image': image_name,
                'Width': width,
                'Height': height,
                'Total_Detections': total_detections,
                'Mean_Confidence': np.mean(confidence_scores) if confidence_scores else 0,
                'Max_Confidence': np.max(confidence_scores) if confidence_scores else 0,
                'Min_Confidence': np.min(confidence_scores) if confidence_scores else 0,
                'Std_Confidence': np.std(confidence_scores) if confidence_scores else 0
            }
            
            # Add class-specific counts
            for class_name, count in class_counts.items():
                report_entry[f'{class_name}_count'] = count
            
            report_data.append(report_entry)
        
        # Create DataFrame
        report_df = pd.DataFrame(report_data)
        
        # Add summary statistics
        summary_row = {
            'Image': 'SUMMARY',
            'Width': report_df['Width'].mean(),
            'Height': report_df['Height'].mean(),
            'Total_Detections': report_df['Total_Detections'].sum(),
            'Mean_Confidence': report_df['Mean_Confidence'].mean(),
            'Max_Confidence': report_df['Max_Confidence'].max(),
            'Min_Confidence': report_df['Min_Confidence'].min(),
            'Std_Confidence': report_df['Std_Confidence'].mean()
        }
        
        # Add class summary
        for class_name in self.class_names:
            col_name = f'{class_name}_count'
            if col_name in report_df.columns:
                summary_row[col_name] = report_df[col_name].sum()
        
        report_df = pd.concat([report_df, pd.DataFrame([summary_row])], ignore_index=True)
        
        # Save report if path provided
        if save_path:
            report_df.to_csv(save_path, index=False)
            print(f"Detection summary saved to: {save_path}")
        
        return report_df
    
    def export_detection_results(self, images: List[np.ndarray],
                               predictions_list: List[Dict],
                               output_dir: str,
                               image_names: List[str] = None,
                               export_format: str = 'all') -> Dict[str, str]:
        """
        Export comprehensive detection results
        
        Args:
            images: List of input images
            predictions_list: List of prediction dictionaries
            output_dir: Output directory for exports
            image_names: Optional image names
            export_format: Export format ('visualizations', 'data', 'all')
            
        Returns:
            Dictionary with exported file paths
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        exported_files = {}
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if export_format in ['visualizations', 'all']:
            # Export individual visualizations
            vis_dir = os.path.join(output_dir, 'visualizations')
            os.makedirs(vis_dir, exist_ok=True)
            
            for i, (image, predictions) in enumerate(zip(images, predictions_list)):
                img_name = image_names[i] if image_names else f"image_{i+1:03d}"
                vis_path = os.path.join(vis_dir, f"{img_name}_detection.png")
                
                self.visualize_single_detection(image, predictions, save_path=vis_path)
                exported_files[f'visualization_{i+1}'] = vis_path
            
            # Export batch visualization
            batch_path = os.path.join(output_dir, f'batch_results_{timestamp}.png')
            self.visualize_batch_results(images, predictions_list, save_path=batch_path)
            exported_files['batch_visualization'] = batch_path
            
            # Export confidence analysis
            conf_path = os.path.join(output_dir, f'confidence_analysis_{timestamp}.png')
            self.create_confidence_distribution_plot(predictions_list, save_path=conf_path)
            exported_files['confidence_analysis'] = conf_path
        
        if export_format in ['data', 'all']:
            # Export detection summary
            summary_path = os.path.join(output_dir, f'detection_summary_{timestamp}.csv')
            self.create_detection_summary_report(images, predictions_list, 
                                                image_names, save_path=summary_path)
            exported_files['summary_report'] = summary_path
            
            # Export detailed results in JSON format
            json_path = os.path.join(output_dir, f'detection_results_{timestamp}.json')
            self._export_json_results(images, predictions_list, image_names, json_path)
            exported_files['json_results'] = json_path
        
        print(f"✅ Detection results exported to: {output_dir}")
        return exported_files
    
    def _export_json_results(self, images: List[np.ndarray],
                           predictions_list: List[Dict],
                           image_names: List[str],
                           save_path: str):
        """Export detailed results in JSON format"""
        results = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'total_images': len(images),
                'confidence_threshold': self.confidence_threshold,
                'class_names': self.class_names
            },
            'results': []
        }
        
        for i, (image, predictions) in enumerate(zip(images, predictions_list)):
            image_name = image_names[i] if image_names else f"image_{i+1:03d}"
            height, width = image.shape[:2]
            
            image_result = {
                'image_name': image_name,
                'image_size': {'width': width, 'height': height},
                'detections': []
            }
            
            if 'instances' in predictions and len(predictions['instances']) > 0:
                instances = predictions['instances']
                boxes = instances.pred_boxes.tensor.cpu().numpy()
                scores = instances.scores.cpu().numpy()
                classes = instances.pred_classes.cpu().numpy()
                
                for j, (box, score, class_id) in enumerate(zip(boxes, scores, classes)):
                    if score >= self.confidence_threshold:
                        detection = {
                            'detection_id': j,
                            'class_id': int(class_id),
                            'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}',
                            'confidence': float(score),
                            'bbox': {
                                'x1': float(box[0]), 'y1': float(box[1]),
                                'x2': float(box[2]), 'y2': float(box[3])
                            }
                        }
                        image_result['detections'].append(detection)
            
            results['results'].append(image_result)
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def _update_detection_stats(self, instances):
        """Update detection statistics"""
        if len(instances) > 0:
            scores = instances.scores.cpu().numpy()
            classes = instances.pred_classes.cpu().numpy()
            
            stats = {
                'timestamp': datetime.now(),
                'detection_count': len(instances),
                'mean_confidence': np.mean(scores),
                'max_confidence': np.max(scores),
                'min_confidence': np.min(scores),
                'class_distribution': {}
            }
            
            # Count by class
            for class_id in classes:
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}'
                stats['class_distribution'][class_name] = stats['class_distribution'].get(class_name, 0) + 1
            
            self.detection_stats.append(stats)


def main():
    """
    Demonstration of detection result visualization
    """
    print("="*60)
    print("Detection Result Visualizer")
    print("="*60)
    
    # Initialize visualizer
    class_names = ['background', 'caddisfly_larvae', 'fca_region', 'anterior_margin']
    visualizer = DetectionResultVisualizer(class_names, confidence_threshold=0.5)
    
    print("🎨 Visualization Features:")
    print("   ├── Confidence score color coding")
    print("   ├── Bounding box and mask overlay")
    print("   ├── Batch result visualization")
    print("   ├── Statistical analysis plots")
    print("   └── Export capabilities")
    
    print(f"\n📊 Confidence Color Coding:")
    print(f"   ├── High (≥0.8): Green")
    print(f"   ├── Medium (0.5-0.8): Orange") 
    print(f"   └── Low (<0.5): Red")
    
    print(f"\n💾 Export Formats:")
    print(f"   ├── Individual visualizations (PNG)")
    print(f"   ├── Batch visualization grids")
    print(f"   ├── Confidence distribution plots")
    print(f"   ├── Detection summary (CSV)")
    print(f"   └── Detailed results (JSON)")
    
    print("\n✅ Detection result visualizer demonstration complete!")


if __name__ == "__main__":
    main()