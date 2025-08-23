# -*- coding: utf-8 -*-
"""
Main Specimen Detection Model Training
Optimized for high-quality mask detection with improved boundary precision
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random
import torch
from datetime import datetime

from detectron2.data.datasets import register_coco_instances
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer
from detectron2.data import DatasetMapper, build_detection_train_loader
from detectron2.utils.logger import setup_logger
from detectron2.evaluation import COCOEvaluator
import detectron2.data.transforms as T
from detectron2.engine import hooks

setup_logger()

class OptimizedSpecimenTrainer(DefaultTrainer):
    """Optimized trainer for specimen detection with focus on mask quality"""
    
    def __init__(self, cfg):
        super().__init__(cfg)
        
    def build_hooks(self):
        """Build training hooks"""
        hooks = super().build_hooks()
        hooks.insert(-1, LossMonitorHook())
        return hooks
    
    @classmethod
    def build_train_loader(cls, cfg):
        # Simplified data augmentation - removed rotation, keeping basic augmentations
        augmentations = [
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            T.RandomFlip(prob=0.3, horizontal=False, vertical=True),
            T.RandomBrightness(intensity_min=0.95, intensity_max=1.05),
            T.RandomContrast(intensity_min=0.95, intensity_max=1.05),
            T.ResizeShortestEdge(
                short_edge_length=(460, 480, 500),
                max_size=720,
                sample_style="choice"
            ),
        ]
        mapper = DatasetMapper(cfg, is_train=True, augmentations=augmentations)
        return build_detection_train_loader(cfg, mapper=mapper)
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)

class LossMonitorHook(hooks.HookBase):
    """Improved loss monitoring hook"""
    def __init__(self):
        self.best_loss = float('inf')
        self.loss_history = []
        
    def after_step(self):
        # Get various losses
        storage = self.trainer.storage
        losses = {
            'total_loss': storage.latest().get('total_loss', 0),
            'loss_mask': storage.latest().get('loss_mask', 0),
            'loss_box_reg': storage.latest().get('loss_box_reg', 0),
            'loss_cls': storage.latest().get('loss_cls', 0),
        }
        
        total_loss = losses['total_loss']
        self.loss_history.append(total_loss)
        
        # Print detailed info every 20 iterations
        if self.trainer.iter % 20 == 0 and self.trainer.iter > 0:
            avg_loss = np.mean(self.loss_history[-20:])
            print(f"\n[Iteration {self.trainer.iter}]")
            print(f"  Average Loss: {avg_loss:.4f}")
            print(f"  Mask Loss: {losses['loss_mask']:.4f}")
            print(f"  Box Loss: {losses['loss_box_reg']:.4f}")
            print(f"  Classification Loss: {losses['loss_cls']:.4f}")
            
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                print(f"  ✓ New best loss!")
        
        # Check for NaN
        if not np.isfinite(total_loss):
            raise FloatingPointError("NaN loss detected!")

def train_main_specimen_model(train_json, val_json, image_dir, output_dir, 
                             resume_from=None, max_iter=3000):
    """
    Train the main specimen detection model
    
    Args:
        train_json: Path to training COCO annotations
        val_json: Path to validation COCO annotations
        image_dir: Directory containing images
        output_dir: Output directory for model
        resume_from: Optional checkpoint to resume from
        max_iter: Maximum training iterations
    """
    
    print("\n==== Main Specimen Detection Model Training ====")
    print("Key optimizations:")
    print("  - Mask resolution increased to 28")
    print("  - Simplified augmentation strategy")
    print("  - Focus on boundary quality")
    print("=" * 50)
    
    # Register datasets
    import time
    timestamp = str(int(time.time()))
    train_name = f"specimen_train_{timestamp}"
    val_name = f"specimen_val_{timestamp}"
    
    register_coco_instances(train_name, {}, train_json, image_dir)
    register_coco_instances(val_name, {}, val_json, image_dir)
    
    # Configuration
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    
    # Load pretrained weights
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    
    # Dataset configuration
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (val_name,)
    
    # Model configuration
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Optimized Mask head configuration
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28  # Increased for finer masks
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4  # Keep default to avoid overfitting
    
    # Training parameters
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.00015
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = (int(max_iter * 0.6), int(max_iter * 0.8))
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = 300
    cfg.SOLVER.WARMUP_FACTOR = 0.001
    
    # Gradient clipping
    cfg.SOLVER.CLIP_GRADIENTS.ENABLED = True
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = "norm"
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.0
    
    # Increase mask loss weight
    cfg.MODEL.ROI_MASK_HEAD.LOSS_WEIGHT = 1.5  # Default is 1.0
    
    # Input configuration
    cfg.INPUT.MIN_SIZE_TRAIN = (460, 480, 500)
    cfg.INPUT.MAX_SIZE_TRAIN = 720
    cfg.INPUT.MIN_SIZE_TEST = 480
    cfg.INPUT.MAX_SIZE_TEST = 720
    
    # Other settings
    cfg.TEST.EVAL_PERIOD = 300
    cfg.CHECKPOINT_PERIOD = 500
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.25
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5
    
    # Output directory
    cfg.OUTPUT_DIR = os.path.join(output_dir, "main_specimen_model")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), 'w') as f:
        f.write(cfg.dump())
    
    print("\nTraining Configuration:")
    print(f"  Device: {cfg.MODEL.DEVICE}")
    print(f"  Batch Size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"  Learning Rate: {cfg.SOLVER.BASE_LR}")
    print(f"  Max Iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"  Mask Resolution: {cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION}")
    print(f"  Mask Loss Weight: {cfg.MODEL.ROI_MASK_HEAD.LOSS_WEIGHT}")
    
    # Create trainer
    trainer = OptimizedSpecimenTrainer(cfg)
    
    # Resume from checkpoint if provided
    if resume_from:
        print(f"\nResuming from checkpoint: {resume_from}")
        cfg.MODEL.WEIGHTS = resume_from
        trainer.resume_or_load(resume=True)
    else:
        trainer.resume_or_load(resume=False)
    
    print("\nStarting training...")
    print("-" * 50)
    
    # Start training
    trainer.train()
    
    print(f"\nTraining completed!")
    print(f"Model saved at: {os.path.join(cfg.OUTPUT_DIR, 'model_final.pth')}")
    
    return os.path.join(cfg.OUTPUT_DIR, "model_final.pth"), cfg

if __name__ == "__main__":
    # Example usage
    train_json = "path/to/train_annotations.json"
    val_json = "path/to/val_annotations.json"
    image_dir = "path/to/images"
    output_dir = "path/to/output"
    
    model_path, config = train_main_specimen_model(
        train_json, 
        val_json, 
        image_dir, 
        output_dir,
        max_iter=3000
    )