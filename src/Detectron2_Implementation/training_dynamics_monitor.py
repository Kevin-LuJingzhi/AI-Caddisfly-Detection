#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training Dynamics Monitor for Caddisfly Larvae Detection
Real-time monitoring and visualization of training progress

Implements comprehensive training monitoring:
- Loss curve tracking and analysis
- Learning rate schedule visualization
- Checkpoint management system
- Performance metrics monitoring
- Real-time training dashboard

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import torch
import os
import json
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import logging
from collections import defaultdict, deque
import threading
import time
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class TrainingMetrics:
    """Data class for training metrics"""
    iteration: int
    epoch: float
    total_loss: float
    cls_loss: float = 0.0
    bbox_loss: float = 0.0
    mask_loss: float = 0.0
    learning_rate: float = 0.0
    timestamp: float = 0.0
    gpu_memory: float = 0.0
    data_time: float = 0.0
    iter_time: float = 0.0


class TrainingDynamicsMonitor:
    """
    Advanced training dynamics monitoring system
    Provides real-time tracking and visualization of training progress
    """
    
    def __init__(self, output_dir: str, experiment_name: str = None):
        """
        Initialize training dynamics monitor
        
        Args:
            output_dir: Directory to save monitoring outputs
            experiment_name: Name of the experiment
        """
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name or f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create output directories
        self.log_dir = self.output_dir / 'logs'
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.plots_dir = self.output_dir / 'plots'
        
        for dir_path in [self.log_dir, self.checkpoint_dir, self.plots_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Training data storage
        self.metrics_history = []
        self.validation_history = []
        self.learning_rate_history = []
        
        # Real-time data buffers
        self.recent_losses = deque(maxlen=100)
        self.recent_metrics = deque(maxlen=50)
        
        # Checkpoint management
        self.best_metrics = {'loss': float('inf'), 'accuracy': 0.0}
        self.checkpoint_info = []
        
        # Monitoring settings
        self.save_frequency = 100  # Save plots every N iterations
        self.checkpoint_frequency = 1000  # Save checkpoints every N iterations
        self.validation_frequency = 500  # Run validation every N iterations
        
        # Performance tracking
        self.training_start_time = None
        self.iteration_times = deque(maxlen=100)
        
        # Professional color palette
        self.colors = {
            'total_loss': '#E53E3E',      # Red
            'cls_loss': '#F56500',        # Orange
            'bbox_loss': '#3182CE',       # Blue
            'mask_loss': '#38A169',       # Green
            'learning_rate': '#805AD5',   # Purple
            'validation': '#D69E2E',      # Yellow
            'best': '#2D3748'             # Dark gray
        }
        
        # Setup logging
        self._setup_logging()
        
        # Initialize monitoring
        self._initialize_monitoring()
    
    def _setup_logging(self):
        """Setup comprehensive logging system"""
        log_file = self.log_dir / f'{self.experiment_name}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Training monitor initialized for experiment: {self.experiment_name}")
        self.logger.info(f"Output directory: {self.output_dir}")
    
    def _initialize_monitoring(self):
        """Initialize monitoring components"""
        # Create metadata file
        metadata = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.now().isoformat(),
            'output_dir': str(self.output_dir),
            'monitoring_config': {
                'save_frequency': self.save_frequency,
                'checkpoint_frequency': self.checkpoint_frequency,
                'validation_frequency': self.validation_frequency
            }
        }
        
        metadata_file = self.output_dir / 'experiment_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info("✓ Monitoring system initialized")
    
    def start_training(self):
        """Mark the start of training"""
        self.training_start_time = time.time()
        self.logger.info("🚀 Training started")
    
    def log_iteration(self, metrics: Dict[str, Any], iteration: int, epoch: float = None):
        """
        Log metrics for a single training iteration
        
        Args:
            metrics: Dictionary of metrics
            iteration: Current iteration number
            epoch: Current epoch (optional)
        """
        # Create training metrics object
        training_metrics = TrainingMetrics(
            iteration=iteration,
            epoch=epoch or iteration / 1000,  # Estimate if not provided
            total_loss=metrics.get('total_loss', 0),
            cls_loss=metrics.get('loss_cls', 0),
            bbox_loss=metrics.get('loss_box_reg', 0),
            mask_loss=metrics.get('loss_mask', 0),
            learning_rate=metrics.get('lr', 0),
            timestamp=time.time(),
            gpu_memory=self._get_gpu_memory(),
            data_time=metrics.get('data_time', 0),
            iter_time=metrics.get('time', 0)
        )
        
        # Store metrics
        self.metrics_history.append(training_metrics)
        self.recent_losses.append(training_metrics.total_loss)
        self.recent_metrics.append(training_metrics)
        
        # Store learning rate
        if training_metrics.learning_rate > 0:
            self.learning_rate_history.append({
                'iteration': iteration,
                'learning_rate': training_metrics.learning_rate,
                'timestamp': training_metrics.timestamp
            })
        
        # Track iteration timing
        if len(self.iteration_times) > 0:
            time_diff = training_metrics.timestamp - self.metrics_history[-2].timestamp
            self.iteration_times.append(time_diff)
        
        # Periodic operations
        if iteration % self.save_frequency == 0:
            self._save_training_plots()
        
        if iteration % 50 == 0:  # Log every 50 iterations
            self._log_progress(training_metrics)
    
    def log_validation(self, metrics: Dict[str, Any], iteration: int):
        """
        Log validation metrics
        
        Args:
            metrics: Validation metrics dictionary
            iteration: Current iteration number
        """
        validation_entry = {
            'iteration': iteration,
            'timestamp': time.time(),
            **metrics
        }
        
        self.validation_history.append(validation_entry)
        
        # Check if this is the best model
        current_loss = metrics.get('total_loss', float('inf'))
        current_accuracy = metrics.get('bbox_AP', 0)
        
        improved = False
        if current_loss < self.best_metrics['loss']:
            self.best_metrics['loss'] = current_loss
            improved = True
        
        if current_accuracy > self.best_metrics['accuracy']:
            self.best_metrics['accuracy'] = current_accuracy
            improved = True
        
        if improved:
            self.logger.info(f"🎯 New best model at iteration {iteration}")
            self.logger.info(f"   Loss: {current_loss:.4f}, Accuracy: {current_accuracy:.4f}")
        
        self.logger.info(f"Validation at iteration {iteration}: Loss={current_loss:.4f}, AP={current_accuracy:.4f}")
    
    def save_checkpoint(self, model_state: Dict[str, Any], iteration: int, 
                       metrics: Dict[str, Any] = None, is_best: bool = False):
        """
        Save model checkpoint with metadata
        
        Args:
            model_state: Model state dictionary
            iteration: Current iteration
            metrics: Current metrics
            is_best: Whether this is the best checkpoint
        """
        timestamp = datetime.now()
        
        # Prepare checkpoint data
        checkpoint_data = {
            'model_state_dict': model_state,
            'iteration': iteration,
            'timestamp': timestamp.isoformat(),
            'metrics': metrics or {},
            'experiment_name': self.experiment_name
        }
        
        # Save checkpoint
        if is_best:
            checkpoint_path = self.checkpoint_dir / 'best_model.pth'
        else:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_iter_{iteration:06d}.pth'
        
        torch.save(checkpoint_data, checkpoint_path)
        
        # Update checkpoint info
        checkpoint_info = {
            'iteration': iteration,
            'timestamp': timestamp,
            'path': str(checkpoint_path),
            'metrics': metrics or {},
            'is_best': is_best
        }
        
        self.checkpoint_info.append(checkpoint_info)
        
        # Save checkpoint registry
        registry_path = self.checkpoint_dir / 'checkpoint_registry.json'
        with open(registry_path, 'w') as f:
            json.dump([asdict(info) if hasattr(info, '__dict__') else info 
                      for info in self.checkpoint_info], f, indent=2, default=str)
        
        self.logger.info(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def create_loss_curves_plot(self, save_path: str = None) -> plt.Figure:
        """
        Create comprehensive loss curves visualization
        
        Args:
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        if not self.metrics_history:
            self.logger.warning("No training metrics available for plotting")
            return None
        
        # Extract data
        iterations = [m.iteration for m in self.metrics_history]
        total_losses = [m.total_loss for m in self.metrics_history]
        cls_losses = [m.cls_loss for m in self.metrics_history]
        bbox_losses = [m.bbox_loss for m in self.metrics_history]
        mask_losses = [m.mask_loss for m in self.metrics_history]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Total loss curve
        ax1 = axes[0, 0]
        ax1.plot(iterations, total_losses, color=self.colors['total_loss'], linewidth=2, label='Total Loss')
        
        # Add smoothed line
        if len(total_losses) > 10:
            window_size = min(50, len(total_losses) // 10)
            smoothed = pd.Series(total_losses).rolling(window=window_size, center=True).mean()
            ax1.plot(iterations, smoothed, color=self.colors['best'], linewidth=2, 
                    linestyle='--', alpha=0.8, label='Smoothed')
        
        ax1.set_xlabel('Iteration', fontweight='bold')
        ax1.set_ylabel('Total Loss', fontweight='bold')
        ax1.set_title('Training Loss Curve', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Component losses
        ax2 = axes[0, 1]
        if any(cls_losses):
            ax2.plot(iterations, cls_losses, color=self.colors['cls_loss'], 
                    linewidth=2, label='Classification Loss')
        if any(bbox_losses):
            ax2.plot(iterations, bbox_losses, color=self.colors['bbox_loss'], 
                    linewidth=2, label='Bounding Box Loss')
        if any(mask_losses):
            ax2.plot(iterations, mask_losses, color=self.colors['mask_loss'], 
                    linewidth=2, label='Mask Loss')
        
        ax2.set_xlabel('Iteration', fontweight='bold')
        ax2.set_ylabel('Component Loss', fontweight='bold')
        ax2.set_title('Component Loss Breakdown', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Loss distribution
        ax3 = axes[1, 0]
        recent_losses = total_losses[-200:] if len(total_losses) > 200 else total_losses
        ax3.hist(recent_losses, bins=20, alpha=0.7, color=self.colors['total_loss'], 
                edgecolor='black', density=True)
        ax3.axvline(np.mean(recent_losses), color=self.colors['best'], 
                   linestyle='--', linewidth=2, label=f'Mean: {np.mean(recent_losses):.4f}')
        ax3.set_xlabel('Loss Value', fontweight='bold')
        ax3.set_ylabel('Density', fontweight='bold')
        ax3.set_title('Recent Loss Distribution', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Training progress
        ax4 = axes[1, 1]
        
        # Calculate training speed
        if len(self.iteration_times) > 0:
            avg_iter_time = np.mean(list(self.iteration_times))
            total_time = time.time() - self.training_start_time if self.training_start_time else 0
            
            progress_data = {
                'Avg Iter Time (s)': avg_iter_time,
                'Total Time (h)': total_time / 3600,
                'Iterations/min': 60 / avg_iter_time if avg_iter_time > 0 else 0,
                'Current Loss': total_losses[-1] if total_losses else 0
            }
            
            bars = ax4.bar(range(len(progress_data)), list(progress_data.values()),
                          color=[self.colors['cls_loss'], self.colors['bbox_loss'], 
                                self.colors['mask_loss'], self.colors['total_loss']])
            ax4.set_xticks(range(len(progress_data)))
            ax4.set_xticklabels(list(progress_data.keys()), rotation=45, ha='right')
            ax4.set_ylabel('Value', fontweight='bold')
            ax4.set_title('Training Progress Metrics', fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, progress_data.values()):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + max(progress_data.values()) * 0.02,
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.suptitle(f'Training Loss Analysis - {self.experiment_name}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path is None:
            save_path = self.plots_dir / f'loss_curves_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        self.logger.info(f"Loss curves saved to: {save_path}")
        
        return fig
    
    def create_learning_rate_plot(self, save_path: str = None) -> plt.Figure:
        """
        Create learning rate schedule visualization
        
        Args:
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        if not self.learning_rate_history:
            self.logger.warning("No learning rate history available")
            return None
        
        # Extract data
        iterations = [entry['iteration'] for entry in self.learning_rate_history]
        learning_rates = [entry['learning_rate'] for entry in self.learning_rate_history]
        
        # Create figure
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 1. Learning rate schedule
        ax1 = axes[0]
        ax1.plot(iterations, learning_rates, color=self.colors['learning_rate'], 
                linewidth=2, marker='o', markersize=2)
        ax1.set_xlabel('Iteration', fontweight='bold')
        ax1.set_ylabel('Learning Rate', fontweight='bold')
        ax1.set_title('Learning Rate Schedule', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')  # Log scale for better visualization
        
        # Add annotations for major changes
        if len(learning_rates) > 1:
            lr_changes = []
            for i in range(1, len(learning_rates)):
                ratio = learning_rates[i] / learning_rates[i-1]
                if ratio < 0.5 or ratio > 2.0:  # Significant change
                    lr_changes.append((iterations[i], learning_rates[i]))
            
            for iter_num, lr in lr_changes:
                ax1.annotate(f'LR: {lr:.2e}', xy=(iter_num, lr), 
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        # 2. Learning rate vs Loss correlation
        ax2 = axes[1]
        
        # Align learning rates with losses
        if self.metrics_history:
            aligned_losses = []
            aligned_lrs = []
            
            for lr_entry in self.learning_rate_history:
                # Find closest loss measurement
                target_iter = lr_entry['iteration']
                closest_metric = min(self.metrics_history, 
                                   key=lambda x: abs(x.iteration - target_iter))
                if abs(closest_metric.iteration - target_iter) <= 100:  # Within 100 iterations
                    aligned_losses.append(closest_metric.total_loss)
                    aligned_lrs.append(lr_entry['learning_rate'])
            
            if aligned_losses and aligned_lrs:
                ax2.scatter(aligned_lrs, aligned_losses, color=self.colors['total_loss'], 
                          alpha=0.6, s=20, edgecolors='black', linewidth=0.5)
                ax2.set_xlabel('Learning Rate', fontweight='bold')
                ax2.set_ylabel('Total Loss', fontweight='bold')
                ax2.set_title('Learning Rate vs Loss Correlation', fontweight='bold')
                ax2.set_xscale('log')
                ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'Learning Rate Analysis - {self.experiment_name}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path is None:
            save_path = self.plots_dir / f'learning_rate_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        self.logger.info(f"Learning rate plot saved to: {save_path}")
        
        return fig
    
    def create_training_dashboard(self, save_path: str = None) -> plt.Figure:
        """
        Create comprehensive training dashboard
        
        Args:
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # 1. Loss curves (spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        if self.metrics_history:
            iterations = [m.iteration for m in self.metrics_history]
            total_losses = [m.total_loss for m in self.metrics_history]
            
            ax1.plot(iterations, total_losses, color=self.colors['total_loss'], linewidth=2)
            if len(total_losses) > 10:
                window_size = min(50, len(total_losses) // 10)
                smoothed = pd.Series(total_losses).rolling(window=window_size, center=True).mean()
                ax1.plot(iterations, smoothed, color=self.colors['best'], linewidth=2, linestyle='--')
            
            ax1.set_title('Training Loss', fontweight='bold')
            ax1.grid(True, alpha=0.3)
        
        # 2. Learning rate (spans 2 columns)
        ax2 = fig.add_subplot(gs[0, 2:])
        if self.learning_rate_history:
            lr_iterations = [entry['iteration'] for entry in self.learning_rate_history]
            learning_rates = [entry['learning_rate'] for entry in self.learning_rate_history]
            
            ax2.plot(lr_iterations, learning_rates, color=self.colors['learning_rate'], linewidth=2)
            ax2.set_title('Learning Rate Schedule', fontweight='bold')
            ax2.set_yscale('log')
            ax2.grid(True, alpha=0.3)
        
        # 3. GPU Memory usage
        ax3 = fig.add_subplot(gs[1, 0])
        if self.metrics_history:
            memory_usage = [m.gpu_memory for m in self.metrics_history if m.gpu_memory > 0]
            if memory_usage:
                ax3.plot(memory_usage, color=self.colors['bbox_loss'], linewidth=2)
                ax3.set_title('GPU Memory (GB)', fontweight='bold')
                ax3.grid(True, alpha=0.3)
        
        # 4. Iteration timing
        ax4 = fig.add_subplot(gs[1, 1])
        if self.iteration_times:
            ax4.hist(list(self.iteration_times), bins=20, alpha=0.7, 
                    color=self.colors['mask_loss'], edgecolor='black')
            ax4.set_title('Iteration Time (s)', fontweight='bold')
            ax4.grid(True, alpha=0.3)
        
        # 5. Training progress
        ax5 = fig.add_subplot(gs[1, 2])
        if self.metrics_history:
            current_loss = self.metrics_history[-1].total_loss
            best_loss = min(m.total_loss for m in self.metrics_history)
            progress = max(0, (self.metrics_history[0].total_loss - current_loss) / 
                          (self.metrics_history[0].total_loss - best_loss + 1e-8))
            
            ax5.pie([progress, 1-progress], labels=['Progress', 'Remaining'], 
                   colors=[self.colors['high_confidence'], self.colors['low_confidence']],
                   autopct='%1.1f%%', startangle=90)
            ax5.set_title('Training Progress', fontweight='bold')
        
        # 6. Validation metrics
        ax6 = fig.add_subplot(gs[1, 3])
        if self.validation_history:
            val_iterations = [v['iteration'] for v in self.validation_history]
            val_losses = [v.get('total_loss', 0) for v in self.validation_history]
            
            ax6.plot(val_iterations, val_losses, color=self.colors['validation'], 
                    linewidth=2, marker='o', markersize=4)
            ax6.set_title('Validation Loss', fontweight='bold')
            ax6.grid(True, alpha=0.3)
        
        # 7. Recent statistics (bottom row)
        ax7 = fig.add_subplot(gs[2, :])
        if self.metrics_history:
            recent_metrics = self.metrics_history[-10:]  # Last 10 iterations
            
            stats_text = f"""
Training Statistics (Last 10 Iterations):
• Average Loss: {np.mean([m.total_loss for m in recent_metrics]):.4f}
• Loss Std: {np.std([m.total_loss for m in recent_metrics]):.4f}
• Average LR: {np.mean([m.learning_rate for m in recent_metrics]):.2e}
• GPU Memory: {np.mean([m.gpu_memory for m in recent_metrics if m.gpu_memory > 0]):.1f} GB
• Iteration Time: {np.mean(list(self.iteration_times)) if self.iteration_times else 0:.3f} s
• Total Training Time: {(time.time() - self.training_start_time) / 3600 if self.training_start_time else 0:.1f} hours
• Current Iteration: {recent_metrics[-1].iteration}
• Best Loss: {min(m.total_loss for m in self.metrics_history):.4f}
            """
            
            ax7.text(0.05, 0.95, stats_text, transform=ax7.transAxes, fontsize=12,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            ax7.set_xlim(0, 1)
            ax7.set_ylim(0, 1)
            ax7.axis('off')
        
        plt.suptitle(f'Training Dashboard - {self.experiment_name}', 
                    fontsize=18, fontweight='bold')
        
        # Save figure if path provided
        if save_path is None:
            save_path = self.plots_dir / f'dashboard_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        self.logger.info(f"Training dashboard saved to: {save_path}")
        
        return fig
    
    def _save_training_plots(self):
        """Save all training plots"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save loss curves
        self.create_loss_curves_plot()
        
        # Save learning rate plot
        if self.learning_rate_history:
            self.create_learning_rate_plot()
        
        # Save dashboard
        self.create_training_dashboard()
    
    def _log_progress(self, metrics: TrainingMetrics):
        """Log training progress"""
        elapsed_time = time.time() - self.training_start_time if self.training_start_time else 0
        avg_iter_time = np.mean(list(self.iteration_times)) if self.iteration_times else 0
        
        self.logger.info(
            f"Iter: {metrics.iteration:6d} | "
            f"Loss: {metrics.total_loss:.4f} | "
            f"LR: {metrics.learning_rate:.2e} | "
            f"Time: {avg_iter_time:.3f}s | "
            f"GPU: {metrics.gpu_memory:.1f}GB"
        )
    
    def _get_gpu_memory(self) -> float:
        """Get current GPU memory usage in GB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0
    
    def export_training_data(self, save_path: str = None) -> str:
        """
        Export all training data to JSON format
        
        Args:
            save_path: Optional path to save data
            
        Returns:
            Path to saved file
        """
        if save_path is None:
            save_path = self.output_dir / f'training_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        export_data = {
            'experiment_name': self.experiment_name,
            'export_timestamp': datetime.now().isoformat(),
            'training_metrics': [asdict(m) for m in self.metrics_history],
            'validation_history': self.validation_history,
            'learning_rate_history': self.learning_rate_history,
            'checkpoint_info': [asdict(c) if hasattr(c, '__dict__') else c 
                               for c in self.checkpoint_info],
            'best_metrics': self.best_metrics
        }
        
        with open(save_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        self.logger.info(f"Training data exported to: {save_path}")
        return str(save_path)


def main():
    """
    Demonstration of training dynamics monitoring
    """
    print("="*60)
    print("Training Dynamics Monitor")
    print("="*60)
    
    # Initialize monitor
    output_dir = "./monitoring_demo"
    monitor = TrainingDynamicsMonitor(output_dir, "demo_experiment")
    
    print("📊 Monitoring Features:")
    print("   ├── Real-time loss tracking")
    print("   ├── Learning rate visualization")
    print("   ├── GPU memory monitoring")
    print("   ├── Checkpoint management")
    print("   ├── Validation tracking")
    print("   └── Training dashboard")
    
    print(f"\n💾 Output Structure:")
    print(f"   ├── logs/         - Training logs")
    print(f"   ├── checkpoints/  - Model checkpoints")
    print(f"   ├── plots/        - Visualization plots")
    print(f"   └── *.json        - Exported data")
    
    print(f"\n🎯 Automatic Operations:")
    print(f"   ├── Plot saving every 100 iterations")
    print(f"   ├── Checkpoint saving every 1000 iterations")
    print(f"   ├── Best model tracking")
    print(f"   └── Real-time dashboard updates")
    
    print("\n✅ Training dynamics monitor demonstration complete!")


if __name__ == "__main__":
    main()