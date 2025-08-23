# -*- coding: utf-8 -*-
"""
Dual Evaluation Metrics System
Pixel-level and Instance-level evaluation for Caddisfly larvae detection
mIoU, Precision, Recall calculation with cross-validation statistics

Author: Lu Jingzhi  
Date: 2024
"""

import numpy as np
import pandas as pd
import cv2
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

# Professional color palette matching project style
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C', 
    'tertiary': '#3498DB',
    'quaternary': '#27AE60',
    'highlight': '#F39C12',
    'neutral': '#95A5A6'
}

# Set plot style
plt.style.use('seaborn-v0_8-white')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12
})


class DualEvaluationMetrics:
    """
    Comprehensive dual-level evaluation system for caddisfly detection
    Combines pixel-level segmentation and instance-level detection metrics
    """
    
    def __init__(self, num_classes=4, class_names=None):
        """
        Initialize evaluation system
        
        Args:
            num_classes: Number of detection classes
            class_names: List of class names ['background', 'antenna', 'main_body', 'fca']
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f'class_{i}' for i in range(num_classes)]
        
        # Initialize confusion matrix for pixel-level evaluation
        self.pixel_cm = np.zeros((num_classes, num_classes))
        
        # Storage for instance-level metrics
        self.instance_results = {
            'tp': 0, 'fp': 0, 'fn': 0,
            'per_class_tp': [0] * num_classes,
            'per_class_fp': [0] * num_classes,
            'per_class_fn': [0] * num_classes
        }
        
    def evaluate_pixel_level(self, pred_mask, gt_mask):
        """
        Evaluate pixel-level segmentation metrics
        Calculate mIoU, pixel accuracy, dice coefficient
        
        Args:
            pred_mask: Predicted segmentation mask
            gt_mask: Ground truth segmentation mask
            
        Returns:
            Dict containing pixel-level metrics
        """
        # Ensure masks have same shape
        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]), 
                                 interpolation=cv2.INTER_NEAREST)
        
        # Calculate confusion matrix
        cm = confusion_matrix(gt_mask.flatten(), pred_mask.flatten(), 
                             labels=range(self.num_classes))
        self.pixel_cm += cm
        
        # Calculate IoU for each class
        iou_per_class = []
        for i in range(self.num_classes):
            intersection = cm[i, i]
            union = cm[i, :].sum() + cm[:, i].sum() - intersection
            iou = intersection / union if union > 0 else 0
            iou_per_class.append(iou)
        
        # Overall metrics
        pixel_accuracy = np.diag(cm).sum() / cm.sum()
        mean_iou = np.mean(iou_per_class)
        
        # Calculate dice coefficient
        dice_scores = []
        for i in range(self.num_classes):
            intersection = cm[i, i]
            dice = (2 * intersection) / (cm[i, :].sum() + cm[:, i].sum()) if (cm[i, :].sum() + cm[:, i].sum()) > 0 else 0
            dice_scores.append(dice)
        
        mean_dice = np.mean(dice_scores)
        
        return {
            'pixel_accuracy': pixel_accuracy,
            'mean_iou': mean_iou,
            'mean_dice': mean_dice,
            'iou_per_class': dict(zip(self.class_names, iou_per_class)),
            'dice_per_class': dict(zip(self.class_names, dice_scores))
        }
    
    def evaluate_instance_level(self, pred_boxes, pred_scores, pred_classes, 
                               gt_boxes, gt_classes, iou_threshold=0.5):
        """
        Evaluate instance-level detection metrics
        Calculate precision, recall, F1-score, AP
        
        Args:
            pred_boxes: Predicted bounding boxes
            pred_scores: Prediction confidence scores
            pred_classes: Predicted class labels
            gt_boxes: Ground truth bounding boxes
            gt_classes: Ground truth class labels
            iou_threshold: IoU threshold for positive detection
            
        Returns:
            Dict containing instance-level metrics
        """
        # Match predictions to ground truth
        tp, fp, fn = 0, 0, 0
        per_class_tp = [0] * self.num_classes
        per_class_fp = [0] * self.num_classes
        per_class_fn = [0] * self.num_classes
        
        matched_gt = set()
        
        # Process each prediction
        for pred_box, pred_score, pred_cls in zip(pred_boxes, pred_scores, pred_classes):
            best_iou = 0
            best_gt_idx = -1
            
            # Find best matching ground truth
            for gt_idx, (gt_box, gt_cls) in enumerate(zip(gt_boxes, gt_classes)):
                if gt_idx in matched_gt or pred_cls != gt_cls:
                    continue
                
                iou = self._calculate_bbox_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            # Check if detection is positive
            if best_iou >= iou_threshold:
                tp += 1
                per_class_tp[pred_cls] += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1
                per_class_fp[pred_cls] += 1
        
        # Count false negatives
        for gt_idx, gt_cls in enumerate(gt_classes):
            if gt_idx not in matched_gt:
                fn += 1
                per_class_fn[gt_cls] += 1
        
        # Update stored results
        self.instance_results['tp'] += tp
        self.instance_results['fp'] += fp
        self.instance_results['fn'] += fn
        
        for i in range(self.num_classes):
            self.instance_results['per_class_tp'][i] += per_class_tp[i]
            self.instance_results['per_class_fp'][i] += per_class_fp[i]
            self.instance_results['per_class_fn'][i] += per_class_fn[i]
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }
    
    def _calculate_bbox_iou(self, box1, box2):
        """
        Calculate IoU between two bounding boxes
        
        Args:
            box1, box2: Bounding boxes in format [x1, y1, x2, y2]
            
        Returns:
            IoU score
        """
        # Calculate intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1]) 
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def cross_validation_evaluation(self, dataset, model_fn, n_splits=5):
        """
        Perform cross-validation evaluation
        
        Args:
            dataset: Dataset for evaluation
            model_fn: Model training/evaluation function
            n_splits: Number of CV folds
            
        Returns:
            Cross-validation results
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_results = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
            print(f"Processing fold {fold + 1}/{n_splits}")
            
            # Split data
            train_data = [dataset[i] for i in train_idx]
            val_data = [dataset[i] for i in val_idx]
            
            # Train and evaluate model
            fold_metrics = model_fn(train_data, val_data)
            cv_results.append(fold_metrics)
        
        # Aggregate results
        aggregated = {}
        for key in cv_results[0].keys():
            values = [result[key] for result in cv_results]
            aggregated[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }
        
        return aggregated
    
    def generate_comprehensive_report(self, save_path=None):
        """
        Generate comprehensive evaluation report
        
        Args:
            save_path: Optional path to save report
            
        Returns:
            Dict containing all evaluation metrics
        """
        # Calculate final pixel-level metrics
        pixel_metrics = self._calculate_final_pixel_metrics()
        
        # Calculate final instance-level metrics
        instance_metrics = self._calculate_final_instance_metrics()
        
        # Generate report
        report = {
            'pixel_level_metrics': pixel_metrics,
            'instance_level_metrics': instance_metrics,
            'confusion_matrix': self.pixel_cm.tolist(),
            'per_class_analysis': self._calculate_per_class_metrics()
        }
        
        # Save report if path provided
        if save_path:
            import json
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report
    
    def _calculate_final_pixel_metrics(self):
        """Calculate final aggregated pixel-level metrics"""
        cm = self.pixel_cm
        
        # Overall accuracy
        pixel_accuracy = np.diag(cm).sum() / cm.sum() if cm.sum() > 0 else 0
        
        # Per-class IoU and Dice
        iou_scores = []
        dice_scores = []
        
        for i in range(self.num_classes):
            intersection = cm[i, i]
            union = cm[i, :].sum() + cm[:, i].sum() - intersection
            
            iou = intersection / union if union > 0 else 0
            dice = (2 * intersection) / (cm[i, :].sum() + cm[:, i].sum()) if (cm[i, :].sum() + cm[:, i].sum()) > 0 else 0
            
            iou_scores.append(iou)
            dice_scores.append(dice)
        
        return {
            'pixel_accuracy': pixel_accuracy,
            'mean_iou': np.mean(iou_scores),
            'mean_dice': np.mean(dice_scores),
            'iou_per_class': dict(zip(self.class_names, iou_scores)),
            'dice_per_class': dict(zip(self.class_names, dice_scores))
        }
    
    def _calculate_final_instance_metrics(self):
        """Calculate final aggregated instance-level metrics"""
        results = self.instance_results
        
        tp = results['tp']
        fp = results['fp']
        fn = results['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'total_detections': tp + fp,
            'total_ground_truths': tp + fn,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    def _calculate_per_class_metrics(self):
        """Calculate per-class precision, recall, F1"""
        per_class_metrics = {}
        
        for i, class_name in enumerate(self.class_names):
            tp = self.instance_results['per_class_tp'][i]
            fp = self.instance_results['per_class_fp'][i]
            fn = self.instance_results['per_class_fn'][i]
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            per_class_metrics[class_name] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': tp + fn
            }
        
        return per_class_metrics
    
    def visualize_metrics(self, save_path=None):
        """
        Generate visualization plots for evaluation metrics
        
        Args:
            save_path: Path to save visualization plots
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Confusion Matrix
        ax1 = axes[0, 0]
        sns.heatmap(self.pixel_cm, 
                   annot=True, 
                   fmt='d',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cmap='Blues',
                   ax=ax1)
        ax1.set_title('Pixel-level Confusion Matrix')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Ground Truth')
        
        # Plot 2: IoU Scores per Class
        ax2 = axes[0, 1]
        pixel_metrics = self._calculate_final_pixel_metrics()
        iou_values = list(pixel_metrics['iou_per_class'].values())
        ax2.bar(self.class_names, iou_values, color=COLORS['tertiary'])
        ax2.set_title('IoU Scores per Class')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('IoU Score')
        ax2.set_ylim([0, 1])
        
        # Plot 3: Instance Detection Metrics
        ax3 = axes[1, 0]
        instance_metrics = self._calculate_final_instance_metrics()
        metrics = ['Precision', 'Recall', 'F1-Score']
        values = [instance_metrics['precision'], 
                 instance_metrics['recall'],
                 instance_metrics['f1_score']]
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['quaternary']]
        ax3.bar(metrics, values, color=colors)
        ax3.set_title('Instance-level Detection Metrics')
        ax3.set_ylabel('Score')
        ax3.set_ylim([0, 1])
        
        # Plot 4: Per-class F1 Scores
        ax4 = axes[1, 1]
        per_class = self._calculate_per_class_metrics()
        classes = list(per_class.keys())
        f1_scores = [per_class[c]['f1_score'] for c in classes]
        ax4.bar(classes, f1_scores, color=COLORS['highlight'])
        ax4.set_title('Per-class F1 Scores')
        ax4.set_xlabel('Class')
        ax4.set_ylabel('F1 Score')
        ax4.set_ylim([0, 1])
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Example usage of dual evaluation metrics system"""
    print("Dual Evaluation Metrics for Caddisfly Detection")
    print("=" * 50)
    
    # Initialize evaluator
    class_names = ['background', 'antenna', 'main_body', 'fca']
    evaluator = DualEvaluationMetrics(num_classes=4, class_names=class_names)
    
    # Simulate evaluation data
    print("Running evaluation simulation...")
    
    # Simulate pixel-level evaluation
    dummy_pred = np.random.randint(0, 4, (512, 512))
    dummy_gt = np.random.randint(0, 4, (512, 512))
    
    pixel_results = evaluator.evaluate_pixel_level(dummy_pred, dummy_gt)
    print(f"\nPixel-level Results:")
    print(f"  Mean IoU: {pixel_results['mean_iou']:.4f}")
    print(f"  Pixel Accuracy: {pixel_results['pixel_accuracy']:.4f}")
    print(f"  Mean Dice: {pixel_results['mean_dice']:.4f}")
    
    # Simulate instance-level evaluation
    pred_boxes = [[10, 10, 50, 50], [100, 100, 150, 150]]
    pred_scores = [0.9, 0.8]
    pred_classes = [1, 2]
    gt_boxes = [[12, 12, 48, 48], [95, 95, 155, 155]]
    gt_classes = [1, 2]
    
    instance_results = evaluator.evaluate_instance_level(
        pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes
    )
    
    print(f"\nInstance-level Results:")
    print(f"  Precision: {instance_results['precision']:.4f}")
    print(f"  Recall: {instance_results['recall']:.4f}")
    print(f"  F1-Score: {instance_results['f1_score']:.4f}")
    
    # Generate comprehensive report
    report = evaluator.generate_comprehensive_report()
    print(f"\nComprehensive evaluation report generated!")
    
    # Visualize results
    evaluator.visualize_metrics()


if __name__ == "__main__":
    main()