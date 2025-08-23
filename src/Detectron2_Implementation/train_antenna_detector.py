# -*- coding: utf-8 -*-
"""
Antenna Detection Model Training
Specialized for detecting small antenna structures in specimen images
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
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

setup_logger()

class AntennaDetectionTrainer(DefaultTrainer):
    """Specialized trainer for antenna detection"""
    
    @classmethod
    def build_train_loader(cls, cfg):
        # Data augmentation optimized for small antenna structures
        augmentations = [
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            T.RandomBrightness(intensity_min=0.9, intensity_max=1.1),
            T.RandomContrast(intensity_min=0.9, intensity_max=1.1),
            # Keep fixed size to help model learn fine details
            T.ResizeShortestEdge(
                short_edge_length=(224, 256, 288),
                max_size=320,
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

def train_antenna_detection_model(train_json, val_json, image_dir, output_dir):
    """
    Train the antenna detection model
    
    Args:
        train_json: Path to training COCO annotations
        val_json: Path to validation COCO annotations
        image_dir: Directory containing cropped antenna region images
        output_dir: Output directory for model
    """
    
    print("\n==== Antenna Detection Model Training ====")
    print("Specialized for detecting small antenna structures")
    print("=" * 50)
    
    # Register datasets
    import time
    timestamp = str(int(time.time()))
    train_name = f"antenna_train_{timestamp}"
    val_name = f"antenna_val_{timestamp}"
    
    register_coco_instances(train_name, {}, train_json, image_dir)
    register_coco_instances(val_name, {}, val_json, image_dir)
    
    # Check dataset size
    with open(train_json, 'r') as f:
        train_data = json.load(f)
    print(f"Training set: {len(train_data['images'])} images, {len(train_data['annotations'])} annotations")
    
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
    
    # Model configuration - optimized for antenna detection
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Mask head configuration - high resolution to capture details
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4
    
    # Adjust anchor sizes - antennas are typically smaller
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16], [32], [64], [128], [256]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.25, 0.5, 1.0, 2.0, 4.0]]
    
    # Training parameters
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.0001
    cfg.SOLVER.MAX_ITER = 2000  # Antenna data might be limited
    cfg.SOLVER.STEPS = (1000, 1500)
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = 200
    
    # Input configuration - smaller sizes for antenna regions
    cfg.INPUT.MIN_SIZE_TRAIN = (224, 256, 288)
    cfg.INPUT.MAX_SIZE_TRAIN = 320
    cfg.INPUT.MIN_SIZE_TEST = 256
    cfg.INPUT.MAX_SIZE_TEST = 320
    
    # Other settings
    cfg.TEST.EVAL_PERIOD = 200
    cfg.CHECKPOINT_PERIOD = 500
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128  # Reduced for smaller images
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.35  # Increase positive sample ratio
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3  # Lower threshold to detect more antennas
    
    # Output directory
    cfg.OUTPUT_DIR = os.path.join(output_dir, "antenna_model")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), 'w') as f:
        f.write(cfg.dump())
    
    print("\nTraining Configuration:")
    print(f"  Device: {cfg.MODEL.DEVICE}")
    print(f"  Batch Size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"  Learning Rate: {cfg.SOLVER.BASE_LR}")
    print(f"  Max Iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"  Input Sizes: {cfg.INPUT.MIN_SIZE_TRAIN}")
    print(f"  Score Threshold: {cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST}")
    
    # Create trainer
    trainer = AntennaDetectionTrainer(cfg)
    trainer.resume_or_load(resume=False)
    
    print("\nStarting antenna detection training...")
    print("-" * 50)
    
    # Start training
    trainer.train()
    
    print(f"\nAntenna model training completed!")
    print(f"Model saved at: {os.path.join(cfg.OUTPUT_DIR, 'model_final.pth')}")
    
    return os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

def print_training_stats(cfg, train_json):
    """Print training statistics"""
    with open(train_json, 'r') as f:
        data = json.load(f)
    
    print("\nDataset Statistics:")
    print(f"  Total Images: {len(data['images'])}")
    print(f"  Total Annotations: {len(data['annotations'])}")
    print(f"  Average Annotations per Image: {len(data['annotations'])/len(data['images']):.2f}")
    
    # Calculate annotation size statistics
    areas = [ann['area'] for ann in data['annotations']]
    if areas:
        print(f"  Min Annotation Area: {min(areas):.0f}")
        print(f"  Max Annotation Area: {max(areas):.0f}")
        print(f"  Mean Annotation Area: {np.mean(areas):.0f}")

if __name__ == "__main__":
    # Example usage
    train_json = "path/to/antenna_train.json"
    val_json = "path/to/antenna_val.json"
    image_dir = "path/to/antenna_images"
    output_dir = "path/to/output"
    
    # Print dataset statistics
    print_training_stats(None, train_json)
    
    # Train model
    model_path = train_antenna_detection_model(
        train_json,
        val_json,
        image_dir,
        output_dir
    )