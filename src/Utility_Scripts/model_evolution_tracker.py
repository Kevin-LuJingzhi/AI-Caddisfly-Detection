# -*- coding: utf-8 -*-
"""
Model Evolution Tracker
V1-V5 model version comparison with 6-dimensional performance visualization
Training dynamics recording for caddisfly detection system

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Professional color palette matching project style
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C', 
    'tertiary': '#3498DB',
    'quaternary': '#27AE60',
    'highlight': '#F39C12',
    'neutral': '#95A5A6',
    'light': '#ECF0F1',
    'dark': '#34495E'
}

# Set professional plot style
plt.style.use('seaborn-v0_8-white')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.linewidth': 1.5
})


class ModelVersion:
    """Container for model version information and performance metrics"""
    
    def __init__(self, version_name: str, architecture: str):
        self.version_name = version_name
        self.architecture = architecture
        self.timestamp = datetime.now().isoformat()
        
        # Performance metrics
        self.map_50 = 0.0
        self.map_75 = 0.0
        self.precision = 0.0
        self.recall = 0.0
        self.f1_score = 0.0
        self.mask_iou = 0.0
        
        # Training dynamics
        self.training_loss = []
        self.validation_loss = []
        self.learning_rates = []
        self.epoch_times = []
        
        # Model characteristics
        self.num_parameters = 0
        self.model_size_mb = 0.0
        self.inference_time_ms = 0.0
        self.training_epochs = 0
        self.best_epoch = 0
        
        # Improvements and limitations
        self.improvements = []
        self.limitations = []
    
    def update_metrics(self, metrics_dict: Dict):
        """Update performance metrics from dictionary"""
        for key, value in metrics_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def to_dict(self):
        """Convert to dictionary for serialization"""
        return {
            'version_name': self.version_name,
            'architecture': self.architecture,
            'timestamp': self.timestamp,
            'map_50': self.map_50,
            'map_75': self.map_75,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'mask_iou': self.mask_iou,
            'training_loss': self.training_loss,
            'validation_loss': self.validation_loss,
            'learning_rates': self.learning_rates,
            'num_parameters': self.num_parameters,
            'model_size_mb': self.model_size_mb,
            'inference_time_ms': self.inference_time_ms,
            'training_epochs': self.training_epochs,
            'best_epoch': self.best_epoch,
            'improvements': self.improvements,
            'limitations': self.limitations
        }


class ModelEvolutionTracker:
    """
    Track and visualize model evolution across V1-V5 versions
    6-dimensional performance analysis with training dynamics
    """
    
    def __init__(self, save_dir: str = "./evolution_tracking"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.versions = {}
        self.version_configs = self._initialize_version_configs()
        
    def _initialize_version_configs(self):
        """Initialize predefined version configurations"""
        configs = {
            'V1': {
                'architecture': 'Mask R-CNN ResNet50-FPN',
                'improvements': [
                    'Baseline implementation',
                    'Standard anchor configurations',
                    'Basic RPN training'
                ],
                'limitations': [
                    'Limited small object detection',
                    'High false positive rate',
                    'Standard training schedule'
                ]
            },
            'V2': {
                'architecture': 'Mask R-CNN ResNet101-FPN',
                'improvements': [
                    'Deeper backbone network',
                    'Enhanced feature extraction',
                    'Better medium-scale detection'
                ],
                'limitations': [
                    'Increased computational cost',
                    'Memory intensive training',
                    'Longer inference time'
                ]
            },
            'V3': {
                'architecture': 'Cascade Mask R-CNN',
                'improvements': [
                    'Multi-stage refinement',
                    'Progressive IoU thresholds',
                    'Enhanced localization accuracy'
                ],
                'limitations': [
                    'Complex training procedure',
                    'Sensitive to hyperparameters',
                    'Risk of overfitting'
                ]
            },
            'V4': {
                'architecture': 'Enhanced Mask R-CNN + FCA module',
                'improvements': [
                    'Specialized FCA detection head',
                    'Adaptive anchor ratios [0.5, 1, 2]', 
                    'Domain-specific optimization',
                    '320px resolution adaptation'
                ],
                'limitations': [
                    'Dataset-specific design',
                    'Requires careful tuning'
                ]
            },
            'V5': {
                'architecture': 'Hybrid Detectron2 + SAM',
                'improvements': [
                    'SAM integration for segmentation',
                    'Zero-shot capabilities',
                    'Superior mask quality',
                    'Robust to background variations'
                ],
                'limitations': [
                    'Two-stage inference pipeline',
                    'Requires SAM weights',
                    'Higher computational overhead'
                ]
            }
        }
        return configs
    
    def add_version(self, version_name: str, metrics: Dict, 
                   training_history: Optional[Dict] = None):
        """
        Add a new model version with performance metrics
        
        Args:
            version_name: Version identifier (V1, V2, etc.)
            metrics: Performance metrics dictionary
            training_history: Optional training dynamics data
        """
        if version_name not in self.version_configs:
            raise ValueError(f"Unknown version: {version_name}")
        
        config = self.version_configs[version_name]
        version = ModelVersion(version_name, config['architecture'])
        
        # Update metrics
        version.update_metrics(metrics)
        
        # Set improvements and limitations
        version.improvements = config['improvements']
        version.limitations = config['limitations']
        
        # Add training history if provided
        if training_history:
            version.training_loss = training_history.get('train_loss', [])
            version.validation_loss = training_history.get('val_loss', [])
            version.learning_rates = training_history.get('learning_rates', [])
            version.epoch_times = training_history.get('epoch_times', [])
        
        self.versions[version_name] = version
        print(f"Added model version: {version_name}")
    
    def compare_versions(self):
        """
        Compare all versions and return performance dataframe
        
        Returns:
            DataFrame with version comparison
        """
        if not self.versions:
            print("No versions to compare")
            return pd.DataFrame()
        
        data = []
        metrics = ['map_50', 'map_75', 'precision', 'recall', 'f1_score', 'mask_iou',
                  'inference_time_ms', 'model_size_mb', 'num_parameters']
        
        for version_name, version in self.versions.items():
            row = {'version': version_name}
            for metric in metrics:
                row[metric] = getattr(version, metric, 0)
            data.append(row)
        
        df = pd.DataFrame(data)
        df = df.set_index('version')
        return df
    
    def plot_evolution_timeline(self, save_path: Optional[str] = None):
        """
        Generate comprehensive evolution timeline visualization
        
        Args:
            save_path: Optional path to save plot
        """
        if len(self.versions) < 2:
            print("Need at least 2 versions for timeline plot")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        versions = sorted(self.versions.keys())
        
        # Plot 1: mAP Evolution
        ax1 = axes[0, 0]
        map_50_values = [self.versions[v].map_50 for v in versions]
        map_75_values = [self.versions[v].map_75 for v in versions]
        
        ax1.plot(versions, map_50_values, 'o-', linewidth=2, markersize=8, 
                color=COLORS['primary'], label='mAP@0.5')
        ax1.plot(versions, map_75_values, 's-', linewidth=2, markersize=8,
                color=COLORS['secondary'], label='mAP@0.75')
        ax1.set_title('mAP Evolution Across Versions', fontweight='bold')
        ax1.set_xlabel('Version')
        ax1.set_ylabel('mAP Score')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Plot 2: Detection Performance
        ax2 = axes[0, 1]
        precision_values = [self.versions[v].precision for v in versions]
        recall_values = [self.versions[v].recall for v in versions]
        f1_values = [self.versions[v].f1_score for v in versions]
        
        ax2.plot(versions, precision_values, 'o-', color=COLORS['tertiary'], label='Precision')
        ax2.plot(versions, recall_values, 's-', color=COLORS['quaternary'], label='Recall')
        ax2.plot(versions, f1_values, '^-', color=COLORS['highlight'], label='F1-Score')
        ax2.set_title('Detection Performance Evolution', fontweight='bold')
        ax2.set_xlabel('Version')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
        
        # Plot 3: Mask IoU
        ax3 = axes[0, 2]
        iou_values = [self.versions[v].mask_iou for v in versions]
        ax3.bar(versions, iou_values, color=COLORS['primary'], alpha=0.7, width=0.6)
        ax3.set_title('Mask IoU Performance', fontweight='bold')
        ax3.set_xlabel('Version')
        ax3.set_ylabel('IoU Score')
        ax3.set_ylim([0, 1])
        
        # Plot 4: Model Efficiency
        ax4 = axes[1, 0]
        inference_times = [self.versions[v].inference_time_ms for v in versions]
        model_sizes = [self.versions[v].model_size_mb for v in versions]
        
        ax4_twin = ax4.twinx()
        
        bars1 = ax4.bar([x - 0.2 for x in range(len(versions))], inference_times, 
                       width=0.4, color=COLORS['secondary'], alpha=0.7, label='Inference Time (ms)')
        bars2 = ax4_twin.bar([x + 0.2 for x in range(len(versions))], model_sizes, 
                            width=0.4, color=COLORS['tertiary'], alpha=0.7, label='Model Size (MB)')
        
        ax4.set_xlabel('Version')
        ax4.set_ylabel('Inference Time (ms)', color=COLORS['secondary'])
        ax4_twin.set_ylabel('Model Size (MB)', color=COLORS['tertiary'])
        ax4.set_title('Model Efficiency Metrics', fontweight='bold')
        ax4.set_xticks(range(len(versions)))
        ax4.set_xticklabels(versions)
        
        # Plot 5: Training Loss (if available)
        ax5 = axes[1, 1]
        for version_name in versions[:3]:  # Show first 3 versions to avoid clutter
            if version_name in self.versions and self.versions[version_name].training_loss:
                loss_history = self.versions[version_name].training_loss[:50]  # First 50 epochs
                ax5.plot(loss_history, label=f'{version_name}', linewidth=2)
        
        ax5.set_title('Training Loss Evolution', fontweight='bold')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Loss')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Overall Performance Score
        ax6 = axes[1, 2]
        overall_scores = []
        for v in versions:
            # Weighted composite score
            score = (self.versions[v].map_50 * 0.25 +
                    self.versions[v].f1_score * 0.25 +
                    self.versions[v].mask_iou * 0.25 +
                    (1.0 - min(self.versions[v].inference_time_ms / 200, 1.0)) * 0.25)
            overall_scores.append(score)
        
        bars = ax6.bar(versions, overall_scores, color=COLORS['quaternary'], alpha=0.8)
        ax6.set_title('Overall Performance Score', fontweight='bold')
        ax6.set_xlabel('Version')
        ax6.set_ylabel('Composite Score')
        ax6.set_ylim([0, 1])
        
        # Add value labels on bars
        for bar, score in zip(bars, overall_scores):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Timeline plot saved to: {save_path}")
        else:
            plt.savefig(self.save_dir / 'evolution_timeline.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_6d_performance_radar(self, save_path: Optional[str] = None):
        """
        Create 6-dimensional radar chart for model comparison
        
        Args:
            save_path: Optional path to save plot
        """
        if not self.versions:
            print("No versions to visualize")
            return
        
        # Define 6 dimensions
        dimensions = ['mAP@0.5', 'Precision', 'Recall', 'Mask IoU', 'Speed', 'Efficiency']
        
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Calculate angles for radar chart
        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary'], 
                 COLORS['quaternary'], COLORS['highlight']]
        
        for idx, (version_name, version) in enumerate(self.versions.items()):
            # Normalize all metrics to 0-1 scale
            values = [
                version.map_50,
                version.precision,
                version.recall,
                version.mask_iou,
                1.0 - min(version.inference_time_ms / 200, 1.0),  # Speed (inverse)
                1.0 - min(version.model_size_mb / 1000, 1.0)     # Efficiency (inverse)
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, markersize=8,
                   color=colors[idx % len(colors)], label=version_name)
            ax.fill(angles, values, alpha=0.1, color=colors[idx % len(colors)])
        
        # Customize radar chart
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dimensions, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.title('6-Dimensional Model Performance Comparison', 
                 fontsize=16, fontweight='bold', pad=30)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Radar chart saved to: {save_path}")
        else:
            plt.savefig(self.save_dir / '6d_radar_chart.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_evolution_report(self, save_path: Optional[str] = None):
        """
        Generate detailed evolution analysis report
        
        Args:
            save_path: Optional path to save report
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("CADDISFLY DETECTION MODEL EVOLUTION REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Version summaries
        for version_name in sorted(self.versions.keys()):
            version = self.versions[version_name]
            report_lines.append(f"\n{version_name}: {version.architecture}")
            report_lines.append("-" * 60)
            
            # Performance metrics
            report_lines.append("Performance Metrics:")
            report_lines.append(f"  mAP@0.5:      {version.map_50:.4f}")
            report_lines.append(f"  mAP@0.75:     {version.map_75:.4f}")
            report_lines.append(f"  Precision:    {version.precision:.4f}")
            report_lines.append(f"  Recall:       {version.recall:.4f}")
            report_lines.append(f"  F1-Score:     {version.f1_score:.4f}")
            report_lines.append(f"  Mask IoU:     {version.mask_iou:.4f}")
            
            # Model characteristics
            report_lines.append("Model Characteristics:")
            report_lines.append(f"  Parameters:   {version.num_parameters:,}")
            report_lines.append(f"  Model Size:   {version.model_size_mb:.1f} MB")
            report_lines.append(f"  Inference:    {version.inference_time_ms:.1f} ms")
            
            # Key improvements
            if version.improvements:
                report_lines.append("Key Improvements:")
                for improvement in version.improvements:
                    report_lines.append(f"  • {improvement}")
            
            # Limitations
            if version.limitations:
                report_lines.append("Limitations:")
                for limitation in version.limitations:
                    report_lines.append(f"  • {limitation}")
        
        # Overall progression analysis
        if len(self.versions) > 1:
            report_lines.append("\n" + "=" * 80)
            report_lines.append("PROGRESSION ANALYSIS")
            report_lines.append("=" * 80)
            
            versions = sorted(self.versions.keys())
            first_version = self.versions[versions[0]]
            last_version = self.versions[versions[-1]]
            
            # Calculate improvements
            metrics_comparison = [
                ('mAP@0.5', 'map_50'),
                ('Precision', 'precision'),
                ('Recall', 'recall'),
                ('F1-Score', 'f1_score'),
                ('Mask IoU', 'mask_iou')
            ]
            
            report_lines.append(f"\nPerformance Evolution ({versions[0]} → {versions[-1]}):")
            for metric_name, attr_name in metrics_comparison:
                initial = getattr(first_version, attr_name)
                final = getattr(last_version, attr_name)
                if initial > 0:
                    improvement = (final - initial) / initial * 100
                    report_lines.append(f"  {metric_name}: {improvement:+.1f}% "
                                      f"({initial:.3f} → {final:.3f})")
            
            # Best performing versions
            report_lines.append("\nBest Performing Versions:")
            performance_metrics = [
                ('mAP@0.5', 'map_50'),
                ('F1-Score', 'f1_score'),
                ('Mask IoU', 'mask_iou'),
                ('Inference Speed', 'inference_time_ms')
            ]
            
            for metric_name, attr_name in performance_metrics:
                if attr_name == 'inference_time_ms':
                    # Lower is better for inference time
                    best_version = min(self.versions.items(),
                                     key=lambda x: getattr(x[1], attr_name) or float('inf'))
                    report_lines.append(f"  {metric_name}: {best_version[0]} "
                                      f"({getattr(best_version[1], attr_name):.1f} ms)")
                else:
                    # Higher is better for other metrics
                    best_version = max(self.versions.items(),
                                     key=lambda x: getattr(x[1], attr_name))
                    report_lines.append(f"  {metric_name}: {best_version[0]} "
                                      f"({getattr(best_version[1], attr_name):.4f})")
        
        report_text = '\n'.join(report_lines)
        
        # Save report
        if save_path:
            report_file = Path(save_path)
        else:
            report_file = self.save_dir / 'evolution_report.txt'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"Evolution report saved to: {report_file}")
        return report_text
    
    def save_tracking_data(self, filename: Optional[str] = None):
        """Save tracking data to JSON file"""
        if filename is None:
            filename = f"model_evolution_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        save_path = self.save_dir / filename
        
        data = {
            'metadata': {
                'created': datetime.now().isoformat(),
                'num_versions': len(self.versions)
            },
            'versions': {name: version.to_dict() for name, version in self.versions.items()}
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Tracking data saved to: {save_path}")
    
    def load_tracking_data(self, filepath: str):
        """Load tracking data from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for version_name, version_data in data['versions'].items():
            version = ModelVersion(version_data['version_name'], version_data['architecture'])
            for key, value in version_data.items():
                if hasattr(version, key):
                    setattr(version, key, value)
            self.versions[version_name] = version
        
        print(f"Loaded {len(self.versions)} versions from: {filepath}")


def demo_model_evolution():
    """Demonstrate model evolution tracking with realistic data"""
    
    tracker = ModelEvolutionTracker()
    
    # V1: Baseline
    v1_metrics = {
        'map_50': 0.724, 'map_75': 0.598, 'precision': 0.742, 'recall': 0.698, 'f1_score': 0.719,
        'mask_iou': 0.685, 'inference_time_ms': 85.3, 'model_size_mb': 245.8, 'num_parameters': 44000000
    }
    v1_history = {'train_loss': np.exp(-np.linspace(0, 3, 50)) * 2 + 0.1}
    tracker.add_version('V1', v1_metrics, v1_history)
    
    # V2: Enhanced backbone
    v2_metrics = {
        'map_50': 0.768, 'map_75': 0.642, 'precision': 0.778, 'recall': 0.735, 'f1_score': 0.756,
        'mask_iou': 0.712, 'inference_time_ms': 98.7, 'model_size_mb': 315.2, 'num_parameters': 63000000
    }
    v2_history = {'train_loss': np.exp(-np.linspace(0, 3.5, 60)) * 1.8 + 0.08}
    tracker.add_version('V2', v2_metrics, v2_history)
    
    # V3: Cascade architecture
    v3_metrics = {
        'map_50': 0.812, 'map_75': 0.698, 'precision': 0.825, 'recall': 0.768, 'f1_score': 0.795,
        'mask_iou': 0.748, 'inference_time_ms': 125.4, 'model_size_mb': 412.6, 'num_parameters': 87000000
    }
    v3_history = {'train_loss': np.exp(-np.linspace(0, 4, 80)) * 1.5 + 0.06}
    tracker.add_version('V3', v3_metrics, v3_history)
    
    # V4: FCA-optimized
    v4_metrics = {
        'map_50': 0.845, 'map_75': 0.732, 'precision': 0.856, 'recall': 0.812, 'f1_score': 0.833,
        'mask_iou': 0.782, 'inference_time_ms': 76.2, 'model_size_mb': 298.4, 'num_parameters': 52000000
    }
    v4_history = {'train_loss': np.exp(-np.linspace(0, 4.2, 70)) * 1.3 + 0.05}
    tracker.add_version('V4', v4_metrics, v4_history)
    
    # V5: SAM integration
    v5_metrics = {
        'map_50': 0.892, 'map_75': 0.798, 'precision': 0.904, 'recall': 0.875, 'f1_score': 0.889,
        'mask_iou': 0.856, 'inference_time_ms': 142.8, 'model_size_mb': 623.5, 'num_parameters': 150000000
    }
    v5_history = {'train_loss': np.exp(-np.linspace(0, 5, 100)) * 1.0 + 0.03}
    tracker.add_version('V5', v5_metrics, v5_history)
    
    return tracker


def main():
    """Example usage of Model Evolution Tracker"""
    print("Model Evolution Tracker for Caddisfly Detection")
    print("=" * 60)
    
    # Create demo tracking data
    tracker = demo_model_evolution()
    
    # Generate comparison table
    print("\nModel Version Comparison:")
    comparison_df = tracker.compare_versions()
    print(comparison_df.round(4))
    
    # Generate visualizations
    print("\nGenerating evolution timeline...")
    tracker.plot_evolution_timeline()
    
    print("\nGenerating 6D radar chart...")
    tracker.create_6d_performance_radar()
    
    # Generate comprehensive report
    print("\nGenerating evolution report...")
    report = tracker.generate_evolution_report()
    
    # Save tracking data
    tracker.save_tracking_data()
    
    print("\nModel evolution tracking complete!")
    print(f"Results saved in: {tracker.save_dir}")


if __name__ == "__main__":
    main()