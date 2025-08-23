import os
import cv2
import json
import torch
import numpy as np
from google.colab import drive
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from pathlib import Path
import time
from datetime import datetime
import seaborn as sns
from collections import defaultdict

# Set style for beautiful plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Mount Google Drive
drive.mount('/content/drive')

class TwoStageQuantitativeEvaluator:
    """Two-stage detection model quantitative evaluator"""
    
    def __init__(self, base_path):
        self.base_path = base_path
        
        # Find model paths
        self._find_model_paths()
        
        # Ground truth masks path
        self.gt_masks_path = os.path.join(base_path, "Hand_labeled_masks/mask")
        
        print(f"✅ Initializing Quantitative Evaluator")
        print(f"📁 Main Model: {self.main_model_path}")
        print(f"📁 Antenna Model: {self.antenna_model_path}")
        print(f"📁 Ground Truth: {self.gt_masks_path}")
        
        # Initialize models
        self._setup_models()
        
        # Evaluation metrics storage
        self.metrics = {
            'pixel_level': {
                'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
                'precision': [], 'recall': [], 'f1': [], 'iou': []
            },
            'instance_level': {
                'detected': 0, 'missed': 0, 'false_positive': 0,
                'detection_rate': 0
            },
            'per_image_results': [],
            'confusion_matrix': None
        }
    
    def _find_model_paths(self):
        """Find model paths"""
        main_model_candidates = [
            os.path.join(self.base_path, "two_stage_optimized/optimized_model_v2/model_final.pth"),
            os.path.join(self.base_path, "two_stage_optimized/optimized_model/model_final.pth"),
            os.path.join(self.base_path, "two_stage_fixed/fixed_main_model_v2/model_final.pth"),
        ]
        
        self.main_model_path = None
        for path in main_model_candidates:
            if os.path.exists(path):
                self.main_model_path = path
                break
                
        self.antenna_model_path = os.path.join(self.base_path, "two_stage_antenna/antenna_model/model_final.pth")
    
    def _setup_models(self):
        """Setup models"""
        # Main body detector
        self.main_cfg = get_cfg()
        self.main_cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        self.main_cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        self.main_cfg.MODEL.WEIGHTS = self.main_model_path
        self.main_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        self.main_cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.main_cfg.INPUT.MIN_SIZE_TEST = 480
        self.main_cfg.INPUT.MAX_SIZE_TEST = 720
        self.main_cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
        
        self.main_predictor = DefaultPredictor(self.main_cfg)
        
        # Antenna detector
        self.antenna_cfg = get_cfg()
        self.antenna_cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        self.antenna_cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        self.antenna_cfg.MODEL.WEIGHTS = self.antenna_model_path
        self.antenna_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
        self.antenna_cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.antenna_cfg.INPUT.MIN_SIZE_TEST = 256
        self.antenna_cfg.INPUT.MAX_SIZE_TEST = 320
        self.antenna_cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
        
        self.antenna_predictor = DefaultPredictor(self.antenna_cfg)
    
    def load_ground_truth_mask(self, image_name):
        """Load ground truth mask"""
        base_name = os.path.splitext(image_name)[0]
        
        # Try different naming formats
        possible_names = [
            base_name + "_mask",
            base_name,
            image_name.replace('.jpg', '_mask').replace('.png', '_mask')
        ]
        
        for name in possible_names:
            for ext in ['.png', '.jpg', '.jpeg']:
                mask_path = os.path.join(self.gt_masks_path, name + ext)
                if os.path.exists(mask_path):
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        return mask
        return None
    
    def detect_two_stage(self, img, top_ratio=0.15, expand_ratio=0.1):
        """Two-stage detection"""
        # Stage 1: Main body detection
        main_outputs = self.main_predictor(img)
        main_instances = main_outputs["instances"].to("cpu")
        
        # Create combined mask
        combined_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        
        if len(main_instances) == 0:
            return combined_mask, 0
        
        # Add main body mask
        best_idx = main_instances.scores.argmax()
        main_mask = main_instances.pred_masks[best_idx].numpy()
        combined_mask[main_mask] = 1  # Main body marked as 1
        
        # Get main body bounding box
        bbox = main_instances.pred_boxes.tensor[best_idx].numpy()
        x1, y1, x2, y2 = bbox.astype(int)
        width = x2 - x1
        height = y2 - y1
        
        # Calculate top region
        top_height = int(height * top_ratio)
        expand_width = int(width * expand_ratio)
        
        crop_x1 = max(0, x1 - expand_width)
        crop_y1 = y1
        crop_x2 = min(img.shape[1], x2 + expand_width)
        crop_y2 = y1 + top_height
        
        # Crop top region
        top_region = img[crop_y1:crop_y2, crop_x1:crop_x2]
        
        # Stage 2: Antenna detection
        antenna_count = 0
        antenna_outputs = self.antenna_predictor(top_region)
        antenna_instances = antenna_outputs["instances"].to("cpu")
        
        if len(antenna_instances) > 0:
            antenna_count = len(antenna_instances)
            # Map antenna mask back to original image
            for mask in antenna_instances.pred_masks:
                full_mask = np.zeros((img.shape[0], img.shape[1]), dtype=bool)
                full_mask[crop_y1:crop_y2, crop_x1:crop_x2] = mask.numpy()
                combined_mask[full_mask] = 2  # Antenna marked as 2
        
        return combined_mask, antenna_count
    
    def calculate_pixel_metrics(self, pred_mask, gt_mask):
        """Calculate pixel-level evaluation metrics"""
        # Ensure same size
        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]), 
                                 interpolation=cv2.INTER_NEAREST)
        
        # Convert to binary masks
        pred_binary = pred_mask > 0
        gt_binary = gt_mask > 0
        
        # Calculate confusion matrix elements
        tp = np.sum((pred_binary == 1) & (gt_binary == 1))
        fp = np.sum((pred_binary == 1) & (gt_binary == 0))
        fn = np.sum((pred_binary == 0) & (gt_binary == 1))
        tn = np.sum((pred_binary == 0) & (gt_binary == 0))
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
        
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': precision, 'recall': recall, 
            'f1': f1, 'iou': iou
        }
    
    def evaluate_single_image(self, image_path):
        """Evaluate single image"""
        image_name = Path(image_path).name
        
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        
        # Load ground truth
        gt_mask = self.load_ground_truth_mask(image_name)
        if gt_mask is None:
            print(f"⚠️ Ground truth not found: {image_name}")
            return None
        
        # Execute detection
        pred_mask, antenna_count = self.detect_two_stage(img)
        
        # Calculate pixel-level metrics
        pixel_metrics = self.calculate_pixel_metrics(pred_mask, gt_mask)
        
        # Update overall statistics
        self.metrics['pixel_level']['tp'] += pixel_metrics['tp']
        self.metrics['pixel_level']['fp'] += pixel_metrics['fp']
        self.metrics['pixel_level']['fn'] += pixel_metrics['fn']
        self.metrics['pixel_level']['tn'] += pixel_metrics['tn']
        self.metrics['pixel_level']['precision'].append(pixel_metrics['precision'])
        self.metrics['pixel_level']['recall'].append(pixel_metrics['recall'])
        self.metrics['pixel_level']['f1'].append(pixel_metrics['f1'])
        self.metrics['pixel_level']['iou'].append(pixel_metrics['iou'])
        
        # Instance-level evaluation
        has_gt_object = np.any(gt_mask > 0)
        has_pred_object = np.any(pred_mask > 0)
        
        if has_gt_object and has_pred_object:
            self.metrics['instance_level']['detected'] += 1
        elif has_gt_object and not has_pred_object:
            self.metrics['instance_level']['missed'] += 1
        elif not has_gt_object and has_pred_object:
            self.metrics['instance_level']['false_positive'] += 1
        
        # Save single image result
        result = {
            'image_name': image_name,
            'pixel_precision': pixel_metrics['precision'],
            'pixel_recall': pixel_metrics['recall'],
            'pixel_f1': pixel_metrics['f1'],
            'pixel_iou': pixel_metrics['iou'],
            'antenna_count': antenna_count,
            'has_detection': has_pred_object
        }
        
        self.metrics['per_image_results'].append(result)
        
        return result
    
    def run_evaluation(self, image_dir, max_images=None):
        """Run complete evaluation"""
        print("\n🔍 Starting Quantitative Evaluation...")
        print("="*60)
        
        # Get image list
        image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
        if max_images:
            image_files = image_files[:max_images]
        
        print(f"Evaluating {len(image_files)} images")
        
        # Process each image
        successful_evaluations = 0
        for idx, img_path in enumerate(image_files):
            if idx % 10 == 0:
                print(f"Progress: {idx}/{len(image_files)} ({idx/len(image_files)*100:.1f}%)")
            
            result = self.evaluate_single_image(img_path)
            if result is not None:
                successful_evaluations += 1
                
                # Display first few results
                if successful_evaluations <= 5:
                    print(f"  {result['image_name']}: "
                          f"Precision={result['pixel_precision']:.3f}, "
                          f"Recall={result['pixel_recall']:.3f}, "
                          f"IoU={result['pixel_iou']:.3f}")
        
        print(f"\nSuccessfully evaluated: {successful_evaluations}/{len(image_files)} images")
        
        # Calculate final metrics
        self.calculate_final_metrics()
        
        # Generate visualization report
        self.generate_report()
    
    def calculate_final_metrics(self):
        """Calculate final evaluation metrics"""
        print("\n" + "="*60)
        print("📊 Quantitative Evaluation Results")
        print("="*60)
        
        # Pixel-level overall metrics
        pixel = self.metrics['pixel_level']
        total_tp = pixel['tp']
        total_fp = pixel['fp']
        total_fn = pixel['fn']
        total_tn = pixel['tn']
        
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
        overall_accuracy = (total_tp + total_tn) / (total_tp + total_fp + total_fn + total_tn) if (total_tp + total_fp + total_fn + total_tn) > 0 else 0
        
        print("\n📐 Pixel-level Metrics:")
        print(f"  - Overall Precision: {overall_precision:.3f} ({overall_precision*100:.1f}%)")
        print(f"  - Overall Recall: {overall_recall:.3f} ({overall_recall*100:.1f}%)")
        print(f"  - F1 Score: {overall_f1:.3f}")
        print(f"  - Accuracy: {overall_accuracy:.3f} ({overall_accuracy*100:.1f}%)")
        
        # Average metrics
        if pixel['precision']:
            print(f"\n📊 Average Metrics (per image):")
            print(f"  - Mean Precision: {np.mean(pixel['precision']):.3f} (±{np.std(pixel['precision']):.3f})")
            print(f"  - Mean Recall: {np.mean(pixel['recall']):.3f} (±{np.std(pixel['recall']):.3f})")
            print(f"  - Mean F1: {np.mean(pixel['f1']):.3f} (±{np.std(pixel['f1']):.3f})")
            print(f"  - Mean IoU: {np.mean(pixel['iou']):.3f} (±{np.std(pixel['iou']):.3f})")
        
        # Instance-level metrics
        instance = self.metrics['instance_level']
        total_instances = instance['detected'] + instance['missed']
        if total_instances > 0:
            detection_rate = instance['detected'] / total_instances * 100
            print(f"\n🎯 Instance-level Metrics:")
            print(f"  - Detected Instances: {instance['detected']}")
            print(f"  - Missed Instances: {instance['missed']}")
            print(f"  - False Positive Instances: {instance['false_positive']}")
            print(f"  - Detection Rate: {detection_rate:.1f}%")
        
        # Save results
        self.save_results()
    
    def generate_report(self):
        """Generate visualization report with beautiful styling"""
        print("\n📈 Generating Evaluation Report...")
        
        # Set up the figure with a modern style
        fig = plt.figure(figsize=(20, 14))
        fig.patch.set_facecolor('#f8f9fa')
        
        # Define color palette
        colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#2A9D8F',
            'warning': '#F77F00',
            'danger': '#D62828',
            'info': '#457B9D',
            'light': '#F1FAEE'
        }
        
        # 1. Precision-Recall Scatter Plot
        ax1 = plt.subplot(2, 3, 1)
        precision_values = self.metrics['pixel_level']['precision']
        recall_values = self.metrics['pixel_level']['recall']
        
        if precision_values and recall_values:
            scatter = ax1.scatter(recall_values, precision_values, 
                                 alpha=0.6, s=100, c=precision_values, 
                                 cmap='viridis', edgecolors='black', linewidth=0.5)
            ax1.set_xlabel('Recall', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Precision', fontsize=12, fontweight='bold')
            ax1.set_title('Precision-Recall Distribution', fontsize=14, fontweight='bold', pad=20)
            ax1.grid(True, alpha=0.3, linestyle='--')
            ax1.set_xlim(0, 1.05)
            ax1.set_ylim(0, 1.05)
            ax1.set_facecolor(colors['light'])
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax1)
            cbar.set_label('Precision Value', fontsize=10)
        
        # 2. IoU Distribution Histogram
        ax2 = plt.subplot(2, 3, 2)
        iou_values = self.metrics['pixel_level']['iou']
        
        if iou_values:
            n, bins, patches = ax2.hist(iou_values, bins=20, alpha=0.8, 
                                       color=colors['success'], edgecolor='black', linewidth=1.2)
            
            # Color gradient for bars
            cm = plt.cm.Greens
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            col = bin_centers - min(bin_centers)
            col /= max(col)
            for c, p in zip(col, patches):
                plt.setp(p, 'facecolor', cm(c))
            
            ax2.set_xlabel('IoU', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
            ax2.set_title('IoU Distribution', fontsize=14, fontweight='bold', pad=20)
            
            # Fix: Position mean text properly
            mean_iou = np.mean(iou_values)
            ax2.text(0.02, 0.98, f'Mean: {mean_iou:.3f}', 
                    transform=ax2.transAxes, ha='left', va='top', 
                    fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
            
            ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax2.set_facecolor(colors['light'])
            
            # Add mean line
            ax2.axvline(mean_iou, color=colors['danger'], 
                       linestyle='--', linewidth=2)
        
        # 3. F1 Score Distribution
        ax3 = plt.subplot(2, 3, 3)
        f1_values = self.metrics['pixel_level']['f1']
        
        if f1_values:
            # Box plot with violin plot overlay
            parts = ax3.violinplot([f1_values], positions=[1], showmeans=True, 
                                  showmedians=True, showextrema=True)
            
            for pc in parts['bodies']:
                pc.set_facecolor(colors['info'])
                pc.set_alpha(0.7)
            
            parts['cmeans'].set_color(colors['danger'])
            parts['cmedians'].set_color(colors['primary'])
            
            ax3.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
            ax3.set_title('F1 Score Distribution', fontsize=14, fontweight='bold', pad=20)
            ax3.set_xticks([1])
            ax3.set_xticklabels(['F1 Scores'])
            ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax3.set_facecolor(colors['light'])
            
            # Add statistics text
            ax3.text(1.3, np.mean(f1_values), f'μ={np.mean(f1_values):.3f}\nσ={np.std(f1_values):.3f}', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor='black'))
        
        # 4. Performance Overview
        ax4 = plt.subplot(2, 3, 4)
        metrics_names = ['Precision', 'Recall', 'F1', 'IoU']
        if precision_values:
            metrics_means = [
                np.mean(precision_values),
                np.mean(recall_values),
                np.mean(f1_values),
                np.mean(iou_values)
            ]
            metrics_stds = [
                np.std(precision_values),
                np.std(recall_values),
                np.std(f1_values),
                np.std(iou_values)
            ]
            
            x = np.arange(len(metrics_names))
            bars = ax4.bar(x, metrics_means, yerr=metrics_stds, capsize=8, 
                          alpha=0.8, edgecolor='black', linewidth=2,
                          color=[colors['primary'], colors['secondary'], 
                                colors['success'], colors['warning']])
            
            # Add value labels on bars
            for i, (bar, mean, std) in enumerate(zip(bars, metrics_means, metrics_stds)):
                ax4.text(bar.get_x() + bar.get_width()/2, mean + std + 0.02, 
                        f'{mean:.3f}', ha='center', fontweight='bold', fontsize=11)
            
            ax4.set_xticks(x)
            ax4.set_xticklabels(metrics_names, fontsize=12, fontweight='bold')
            ax4.set_ylabel('Score', fontsize=12, fontweight='bold')
            ax4.set_title('Average Performance Metrics', fontsize=14, fontweight='bold', pad=20)
            ax4.set_ylim(0, 1.15)
            ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax4.set_facecolor(colors['light'])
        
        # 5. Instance Detection Statistics
        ax5 = plt.subplot(2, 3, 5)
        instance = self.metrics['instance_level']
        categories = ['Detected', 'Missed', 'False\nPositive']
        values = [instance['detected'], instance['missed'], instance['false_positive']]
        
        # Only show non-zero values
        non_zero_categories = []
        non_zero_values = []
        for cat, val in zip(categories, values):
            if val > 0:
                non_zero_categories.append(cat)
                non_zero_values.append(val)
        
        if non_zero_values:
            # Create pie chart with custom colors
            wedges, texts, autotexts = ax5.pie(non_zero_values, 
                                               labels=non_zero_categories, 
                                               autopct=lambda pct: f'{int(pct/100*sum(non_zero_values))}',
                                               colors=[colors['success'], colors['warning'], colors['danger']][:len(non_zero_values)],
                                               explode=[0.05]*len(non_zero_values), 
                                               shadow=True,
                                               startangle=90,
                                               textprops={'fontsize': 10})
            
            # Enhance text positioning
            for text in texts:
                text.set_fontsize(11)
                text.set_fontweight('bold')
            
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(10)
        
        ax5.set_title('Instance Detection Statistics', fontsize=14, fontweight='bold', pad=20)
        
        # 6. Performance Summary
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        
        # Create summary text with metrics
        pixel = self.metrics['pixel_level']
        total_tp = pixel['tp']
        total_fp = pixel['fp']
        total_fn = pixel['fn']
        
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        
        # Calculate mean IoU safely
        mean_iou_value = np.mean(iou_values) if iou_values else 0
        
        # Calculate detection rate safely
        total_instances = instance['detected'] + instance['missed']
        detection_rate = instance['detected'] / total_instances * 100 if total_instances > 0 else 0
        
        summary_text = f"""Performance Summary

Overall Metrics:
- Precision: {overall_precision:.3f} ({overall_precision*100:.1f}%)
- Recall: {overall_recall:.3f} ({overall_recall*100:.1f}%)
- Mean IoU: {mean_iou_value:.3f}

Detection Statistics:
- Total Images: {len(self.metrics['per_image_results'])}
- Detection Rate: {detection_rate:.1f}%

Model Configuration:
- Main Model Threshold: 0.5
- Antenna Model Threshold: 0.3"""
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
                fontsize=16, verticalalignment='top', 
                bbox=dict(boxstyle="round,pad=1.0", facecolor='white', 
                         edgecolor=colors['primary'], linewidth=3))
        
        # Remove the overall title - commented out as requested
        # plt.suptitle('Two-Stage Detection Model Quantitative Evaluation Report', 
        #             fontsize=20, fontweight='bold', y=0.96)
        
        # Adjust layout
        plt.tight_layout(pad=3.0, h_pad=4.0, w_pad=3.0)
        
        # Save report
        report_path = os.path.join(self.base_path, 'quantitative_evaluation_report.png')
        plt.savefig(report_path, dpi=300, bbox_inches='tight', facecolor='#f8f9fa')
        plt.show()
        print(f"✅ Report saved to: {report_path}")
    
    def save_results(self):
        """Save detailed results - Fix JSON serialization issues"""
        # Prepare save data
        pixel = self.metrics['pixel_level']
        
        # Calculate overall metrics
        total_tp = pixel['tp']
        total_fp = pixel['fp']
        total_fn = pixel['fn']
        total_tn = pixel['tn']
        
        overall_precision = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0
        overall_recall = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0
        overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
        
        # Convert numpy types to Python native types
        def convert_to_native(obj):
            """Recursively convert numpy types to Python native types"""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            else:
                return obj
        
        save_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'evaluation_type': 'two_stage_quantitative',
            'summary': {
                'total_images': len(self.metrics['per_image_results']),
                'overall_precision': overall_precision,
                'overall_recall': overall_recall,
                'overall_f1': overall_f1,
                'overall_accuracy': float((pixel['tp'] + pixel['tn']) / (pixel['tp'] + pixel['fp'] + pixel['fn'] + pixel['tn'])) if (pixel['tp'] + pixel['fp'] + pixel['fn'] + pixel['tn']) > 0 else 0,
                'mean_precision': float(np.mean(pixel['precision'])) if pixel['precision'] else 0,
                'mean_recall': float(np.mean(pixel['recall'])) if pixel['recall'] else 0,
                'mean_f1': float(np.mean(pixel['f1'])) if pixel['f1'] else 0,
                'mean_iou': float(np.mean(pixel['iou'])) if pixel['iou'] else 0,
                'std_precision': float(np.std(pixel['precision'])) if pixel['precision'] else 0,
                'std_recall': float(np.std(pixel['recall'])) if pixel['recall'] else 0,
                'std_f1': float(np.std(pixel['f1'])) if pixel['f1'] else 0,
                'std_iou': float(np.std(pixel['iou'])) if pixel['iou'] else 0,
            },
            'pixel_metrics': {
                'tp': int(pixel['tp']),
                'fp': int(pixel['fp']),
                'fn': int(pixel['fn']),
                'tn': int(pixel['tn'])
            },
            'instance_metrics': convert_to_native(self.metrics['instance_level']),
            'per_image_results': convert_to_native(self.metrics['per_image_results'][:20])
        }
        
        # Save JSON
        output_path = os.path.join(self.base_path, 'quantitative_evaluation_results.json')
        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"\n💾 Detailed results saved to: {output_path}")
        
        # Also save a summary file
        summary_path = os.path.join(self.base_path, 'evaluation_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Two-Stage Detection Model Evaluation Summary\n")
            f.write("="*50 + "\n")
            f.write(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Number of Images Evaluated: {len(self.metrics['per_image_results'])}\n\n")
            
            f.write("Pixel-level Metrics:\n")
            f.write(f"  - Overall Precision: {overall_precision:.3f} ({overall_precision*100:.1f}%)\n")
            f.write(f"  - Overall Recall: {overall_recall:.3f} ({overall_recall*100:.1f}%)\n")
            f.write(f"  - F1 Score: {overall_f1:.3f}\n")
            
            # Fix: Calculate mean IoU
            mean_iou = np.mean(pixel['iou']) if pixel['iou'] else 0
            f.write(f"  - Mean IoU: {mean_iou:.3f}\n\n")
            
            f.write("Instance-level Metrics:\n")
            total_instances = self.metrics['instance_level']['detected'] + self.metrics['instance_level']['missed']
            if total_instances > 0:
                detection_rate = self.metrics['instance_level']['detected'] / total_instances * 100
                f.write(f"  - Detection Rate: {detection_rate:.1f}%\n")
            f.write(f"  - Detected Instances: {self.metrics['instance_level']['detected']}\n")
            f.write(f"  - Missed Instances: {self.metrics['instance_level']['missed']}\n")
            f.write(f"  - False Positive Instances: {self.metrics['instance_level']['false_positive']}\n")
        
        print(f"📄 Summary saved to: {summary_path}")

# Main function
def main():
    # Use Google Drive path for Colab
    base_path = "/content/drive/MyDrive/d2_project716/dataset"
    
    # Create evaluator
    evaluator = TwoStageQuantitativeEvaluator(base_path)
    
    # Image directory
    image_dir = os.path.join(base_path, "image")
    
    # Run evaluation
    print("\nSelect evaluation scale:")
    print("1. Quick evaluation (20 images)")
    print("2. Standard evaluation (50 images)")
    print("3. Complete evaluation (all images)")
    
    choice = input("Please select (1/2/3, default 2): ").strip() or "2"
    
    if choice == "1":
        evaluator.run_evaluation(image_dir, max_images=20)
    elif choice == "2":
        evaluator.run_evaluation(image_dir, max_images=50)
    else:
        evaluator.run_evaluation(image_dir)
    
    print("\n✅ Quantitative evaluation completed!")

if __name__ == "__main__":
    main()