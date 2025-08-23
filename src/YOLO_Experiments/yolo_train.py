#!/usr/bin/env python3
"""
YOLOv8 Training Script for Caddisfly Larvae Detection
Author: [Your Name]
Date: 2024
Description: Main training script with optimized hyperparameters for detecting plate and antenna
"""

import os
import yaml
import torch
import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Default configuration based on best config B71
DEFAULT_CONFIG = {
    'model': 'yolov8s.pt',           # YOLOv8s model
    'data': './dataset.yaml',        # Dataset configuration
    'epochs': 150,                   # Training epochs
    'imgsz': 320,                    # Image size
    'batch': 8,                      # Batch size
    'lr0': 0.005,                    # Initial learning rate
    'momentum': 0.95,                # SGD momentum
    'optimizer': 'AdamW',            # Optimizer
    'weight_decay': 0.0005,          # Weight decay
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    
    # Data augmentation parameters (optimized for caddisfly)
    'mosaic': 0.5,                   # Mosaic augmentation probability (reduced from 1.0)
    'mixup': 0.0,                    # MixUp disabled for preserving fine details
    'degrees': 10.0,                 # Random rotation (±10°)
    'translate': 0.1,                # Translation augmentation
    'scale': 0.5,                    # Scale augmentation
    'flipud': 0.5,                   # Vertical flip
    'fliplr': 0.5,                   # Horizontal flip
    'hsv_h': 0.015,                  # HSV hue augmentation
    'hsv_s': 0.7,                    # HSV saturation
    'hsv_v': 0.4,                    # HSV value
    'perspective': 0.0,              # Perspective transformation disabled
    'crop_fraction': 1.0,            # No random cropping
}

def create_dataset_yaml(data_path, output_path='dataset.yaml'):
    """Create YOLO dataset configuration file"""
    dataset_config = {
        'path': str(data_path),
        'train': 'train/images',
        'val': 'val/images',
        'test': None,  # Optional test set
        'names': {
            0: 'caddisfly'  # Single class for both plate and antenna
        },
        'nc': 1  # Number of classes
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    return output_path

def train_yolo(config):
    """Main training function"""
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_name = f"yolo_train_{timestamp}"
    
    print(f"🚀 Starting YOLOv8 training")
    print(f"📁 Project: {project_name}")
    print(f"🔧 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    # Initialize model
    model = YOLO(config['model'])
    
    # Training arguments
    train_args = {
        'data': config['data'],
        'epochs': config['epochs'],
        'imgsz': config['imgsz'],
        'batch': config['batch'],
        'lr0': config['lr0'],
        'lrf': 0.01,                    # Final learning rate factor
        'momentum': config['momentum'],
        'weight_decay': config['weight_decay'],
        'optimizer': config['optimizer'],
        'patience': 50,                 # Early stopping patience
        'save': True,                   # Save checkpoints
        'save_period': -1,              # Save every epoch if -1
        'cache': True,                  # Cache images for faster training
        'device': config['device'],
        'workers': 8,                   # DataLoader workers
        'project': './runs',
        'name': project_name,
        'exist_ok': False,
        'pretrained': True,
        'verbose': True,
        'seed': 42,                     # Reproducibility
        
        # Augmentation parameters
        'mosaic': config['mosaic'],
        'mixup': config['mixup'],
        'degrees': config['degrees'],
        'translate': config['translate'],
        'scale': config['scale'],
        'flipud': config['flipud'],
        'fliplr': config['fliplr'],
        'hsv_h': config['hsv_h'],
        'hsv_s': config['hsv_s'],
        'hsv_v': config['hsv_v'],
        'perspective': config['perspective'],
        'crop_fraction': config['crop_fraction'],
        
        # Advanced options
        'close_mosaic': 10,             # Disable mosaic for last 10 epochs
        'amp': True,                    # Automatic mixed precision
        'fraction': 1.0,                # Dataset fraction to train on
        'profile': False,               # Profile ONNX and TensorRT speeds
        'freeze': None,                 # Freeze layers
        'multi_scale': False,           # Multi-scale training
        'overlap_mask': True,           # Overlap masks for segmentation
        'mask_ratio': 4,                # Mask downsample ratio
        'dropout': 0.0,                 # Dropout rate
        'val': True,                    # Validate during training
    }
    
    # Start training
    try:
        results = model.train(**train_args)
        print(f"✅ Training completed successfully!")
        print(f"📊 Best model saved at: runs/{project_name}/weights/best.pt")
        
        # Validate the best model
        print("\n🔍 Running validation on best model...")
        metrics = model.val()
        
        # Save training summary
        summary_path = f"runs/{project_name}/training_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Training Summary - {project_name}\n")
            f.write("="*50 + "\n")
            f.write(f"Model: {config['model']}\n")
            f.write(f"Dataset: {config['data']}\n")
            f.write(f"Epochs: {config['epochs']}\n")
            f.write(f"Image Size: {config['imgsz']}\n")
            f.write(f"Batch Size: {config['batch']}\n")
            f.write(f"Learning Rate: {config['lr0']}\n")
            f.write(f"Optimizer: {config['optimizer']}\n")
            f.write("\nFinal Metrics:\n")
            f.write(f"mAP50: {metrics.box.map50:.4f}\n")
            f.write(f"mAP50-95: {metrics.box.map:.4f}\n")
            f.write(f"Precision: {metrics.box.mp:.4f}\n")
            f.write(f"Recall: {metrics.box.mr:.4f}\n")
        
        return results
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 for Caddisfly Detection')
    parser.add_argument('--data', type=str, default='./dataset.yaml', help='Dataset YAML path')
    parser.add_argument('--model', type=str, default='yolov8s.pt', help='Model path or name')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs')
    parser.add_argument('--imgsz', type=int, default=320, help='Image size')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--lr0', type=float, default=0.005, help='Initial learning rate')
    parser.add_argument('--config', type=str, help='Path to custom config file')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load configuration
    config = DEFAULT_CONFIG.copy()
    
    # Override with command line arguments
    if args.data:
        config['data'] = args.data
    if args.model:
        config['model'] = args.model
    if args.epochs:
        config['epochs'] = args.epochs
    if args.imgsz:
        config['imgsz'] = args.imgsz
    if args.batch:
        config['batch'] = args.batch
    if args.lr0:
        config['lr0'] = args.lr0
    
    # Load custom config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            custom_config = yaml.safe_load(f)
            config.update(custom_config)
    
    # Resume training if specified
    if args.resume:
        config['model'] = args.resume
        config['resume'] = True
    
    # Train model
    train_yolo(config)

if __name__ == '__main__':
    main()