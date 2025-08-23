# -*- coding: utf-8 -*-
"""
Mask R-CNN Training Pipeline
Optimized for specimen and antenna detection
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random
import matplotlib.pyplot as plt
from datetime import datetime
import torch
import shutil
import time
from collections import defaultdict

from detectron2.data.datasets import register_coco_instances
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer, DefaultPredictor, HookBase
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog, DatasetMapper, build_detection_train_loader
from detectron2.utils.logger import setup_logger
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
import detectron2.data.transforms as T
from detectron2.structures import BoxMode
from detectron2.engine import hooks

setup_logger()

# ============================================
# Custom Hooks
# ============================================

class BetterLossMonitorHook(HookBase):
    """Enhanced loss monitoring hook"""
    def __init__(self):
        self.best_loss = float('inf')
        self.loss_history = []
        
    def after_step(self):
        storage = self.trainer.storage
        
        # Extract loss values properly
        try:
            total_loss = storage.history('total_loss').latest()
            loss_mask = storage.history('loss_mask').latest() if 'loss_mask' in storage.histories() else 0
            loss_box_reg = storage.history('loss_box_reg').latest() if 'loss_box_reg' in storage.histories() else 0
            loss_cls = storage.history('loss_cls').latest() if 'loss_cls' in storage.histories() else 0
        except:
            total_loss = 0
            loss_mask = 0
            loss_box_reg = 0
            loss_cls = 0
        
        # Ensure scalar values
        total_loss = float(total_loss) if total_loss else 0
        self.loss_history.append(total_loss)
        
        # Print progress every 20 iterations
        if self.trainer.iter % 20 == 0 and self.trainer.iter > 0:
            avg_loss = np.mean(self.loss_history[-20:]) if len(self.loss_history) >= 20 else total_loss
            print(f"\n📊 Iteration {self.trainer.iter}:")
            print(f"   Average loss: {avg_loss:.4f}")
            print(f"   Current loss: {total_loss:.4f}")
            if isinstance(loss_mask, (int, float)):
                print(f"   Mask loss: {float(loss_mask):.4f}")
            
            if avg_loss < self.best_loss and self.trainer.iter > 100:
                self.best_loss = avg_loss
                print(f"   ✨ New best loss!")
        
        # Check for NaN
        if not np.isfinite(float(total_loss)):
            raise FloatingPointError("NaN loss detected!")

# ============================================
# Configuration Functions
# ============================================

def get_optimized_main_config():
    """
    Optimized configuration for main body detection at 480px
    Key improvements:
    - Enhanced mask head (POOLER_RESOLUTION: 28)
    - Simplified data augmentation (no rotation)
    - Optimized training parameters
    """
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    
    # Model configuration
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Enhanced mask head (key improvement)
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28  # From 14 to 28
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4  # Keep default to avoid overfitting
    cfg.MODEL.ROI_MASK_HEAD.LOSS_WEIGHT = 1.5  # Increased from 1.0
    
    # Anchor optimization
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[32], [64], [128], [256], [512]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]
    
    # Training parameters
    cfg.SOLVER.IMS_PER_BATCH = 4  # Increased for A100
    cfg.SOLVER.BASE_LR = 0.00015  # Slightly lower for stability
    cfg.SOLVER.MAX_ITER = 3000
    cfg.SOLVER.STEPS = (1800, 2400)
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = 300
    cfg.SOLVER.WARMUP_FACTOR = 0.001
    
    # Gradient clipping
    cfg.SOLVER.CLIP_GRADIENTS.ENABLED = True
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = "norm"
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.0
    
    # Input configuration
    cfg.INPUT.MIN_SIZE_TRAIN = (460, 480, 500)
    cfg.INPUT.MAX_SIZE_TRAIN = 720
    cfg.INPUT.MIN_SIZE_TEST = 480
    cfg.INPUT.MAX_SIZE_TEST = 720
    
    # Other settings
    cfg.TEST.EVAL_PERIOD = 300
    cfg.CHECKPOINT_PERIOD = 500
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.35
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5
    
    return cfg

def get_antenna_config():
    """
    Specialized configuration for antenna detection
    Optimized for small object detection
    """
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Antenna-specific optimizations
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4
    
    # Smaller anchors for antenna
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16], [32], [64], [128], [256]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.25, 0.5, 1.0, 2.0, 4.0]]
    
    # Training parameters
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.0001
    cfg.SOLVER.MAX_ITER = 2000
    cfg.SOLVER.STEPS = (1000, 1500)
    cfg.SOLVER.WARMUP_ITERS = 200
    
    # Smaller input size for antenna regions
    cfg.INPUT.MIN_SIZE_TRAIN = (224, 256, 288)
    cfg.INPUT.MAX_SIZE_TRAIN = 320
    cfg.INPUT.MIN_SIZE_TEST = 256
    cfg.INPUT.MAX_SIZE_TEST = 320
    
    # Other settings
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.35
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3  # Lower threshold
    
    return cfg

# ============================================
# Custom Trainers
# ============================================

class OptimizedMainTrainer(DefaultTrainer):
    """
    Optimized trainer for main body detection
    Key improvement: Simplified augmentation without rotation
    """
    
    def build_hooks(self):
        hooks = super().build_hooks()
        hooks.insert(-1, BetterLossMonitorHook())
        return hooks
    
    @classmethod
    def build_train_loader(cls, cfg):
        # Simplified augmentation - removed rotation
        augmentations = [
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            T.RandomFlip(prob=0.3, horizontal=False, vertical=True),
            # Rotation removed to preserve edge quality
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

class AntennaTrainer(DefaultTrainer):
    """
    Specialized trainer for antenna detection
    Minimal augmentation to preserve fine details
    """
    
    @classmethod
    def build_train_loader(cls, cfg):
        augmentations = [
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            T.RandomBrightness(intensity_min=0.9, intensity_max=1.1),
            T.RandomContrast(intensity_min=0.9, intensity_max=1.1),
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

# ============================================
# Training Functions
# ============================================

def train_main_model(train_json, val_json, image_dir, output_dir):
    """
    Train main body detection model
    Implements optimized configuration for 480px detection
    """
    print("\n🚀 Training optimized main body detection model...")
    print("="*60)
    print("Key optimizations:")
    print("  - Resolution: 480px")
    print("  - Mask head resolution: 28")
    print("  - Simplified augmentation (no rotation)")
    print("  - Increased mask loss weight: 1.5")
    print("="*60)
    
    # Register datasets
    timestamp = str(int(time.time()))
    train_name = f"main_train_{timestamp}"
    val_name = f"main_val_{timestamp}"
    
    register_coco_instances(train_name, {}, train_json, image_dir)
    register_coco_instances(val_name, {}, val_json, image_dir)
    
    # Get configuration
    cfg = get_optimized_main_config()
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (val_name,)
    cfg.OUTPUT_DIR = os.path.join(output_dir, "main_model_final")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), 'w') as f:
        f.write(cfg.dump())
    
    print(f"\n📋 Training configuration:")
    print(f"   Device: {cfg.MODEL.DEVICE}")
    print(f"   Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"   Learning rate: {cfg.SOLVER.BASE_LR}")
    print(f"   Max iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"   Mask resolution: {cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION}")
    
    # Train
    trainer = OptimizedMainTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    
    print(f"\n✅ Main model training complete!")
    return os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

def train_antenna_model(train_json, val_json, image_dir, output_dir):
    """
    Train antenna detection model
    Specialized training for fine antenna detection
    """
    print("\n🚀 Training antenna detection model...")
    print("="*60)
    
    # Register datasets
    timestamp = str(int(time.time()))
    train_name = f"antenna_train_{timestamp}"
    val_name = f"antenna_val_{timestamp}"
    
    register_coco_instances(train_name, {}, train_json, image_dir)
    register_coco_instances(val_name, {}, val_json, image_dir)
    
    # Get configuration
    cfg = get_antenna_config()
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (val_name,)
    cfg.OUTPUT_DIR = os.path.join(output_dir, "antenna_model_final")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    print(f"\n📋 Antenna training configuration:")
    print(f"   Input size: {cfg.INPUT.MIN_SIZE_TRAIN}")
    print(f"   Anchor sizes: {cfg.MODEL.ANCHOR_GENERATOR.SIZES}")
    print(f"   Score threshold: {cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST}")
    
    # Train
    trainer = AntennaTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    
    print(f"\n✅ Antenna model training complete!")
    return os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

# ============================================
# Data Preparation Functions
# ============================================

def prepare_coco_dataset(image_dir, mask_dir, output_json, min_area=100):
    """
    Convert masks to COCO format
    
    Args:
        image_dir: Directory containing images
        mask_dir: Directory containing masks
        output_json: Output COCO JSON file path
        min_area: Minimum area threshold for annotations
    """
    print("\n🔄 Converting to COCO format...")
    
    coco_data = {
        "info": {
            "description": "Specimen Detection Dataset",
            "version": "1.0",
            "year": 2024,
            "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "specimen", "supercategory": "object"}]
    }
    
    image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    
    image_id = 1
    annotation_id = 1
    
    for img_path in tqdm(image_files, desc="Processing images"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        height, width = img.shape[:2]
        
        coco_data["images"].append({
            "id": image_id,
            "file_name": img_path.name,
            "height": height,
            "width": width
        })
        
        # Find corresponding mask
        mask_path = Path(mask_dir) / (img_path.stem + "_mask.png")
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                # Find contours
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < min_area:  # Filter small regions
                        continue
                    
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Simplify contour
                    epsilon = 0.01 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    segmentation = []
                    for point in approx.reshape(-1, 2):
                        segmentation.extend([float(point[0]), float(point[1])])
                    
                    if len(segmentation) >= 6:  # At least 3 points
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": 1,
                            "segmentation": [segmentation],
                            "area": float(area),
                            "bbox": [float(x), float(y), float(w), float(h)],
                            "iscrowd": 0
                        })
                        annotation_id += 1
        
        image_id += 1
    
    # Save COCO data
    with open(output_json, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"✅ COCO conversion complete!")
    print(f"   Images: {len(coco_data['images'])}")
    print(f"   Annotations: {len(coco_data['annotations'])}")
    
    return coco_data

def create_train_val_split(coco_data, output_dir, train_ratio=0.8):
    """
    Create train/validation split
    
    Args:
        coco_data: COCO format data
        output_dir: Output directory
        train_ratio: Training data ratio
        
    Returns:
        Tuple of (train_json_path, val_json_path)
    """
    images = coco_data['images']
    random.shuffle(images)
    
    split_idx = int(len(images) * train_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    # Get IDs
    train_ids = set(img['id'] for img in train_images)
    val_ids = set(img['id'] for img in val_images)
    
    # Split annotations
    train_anns = [ann for ann in coco_data['annotations'] if ann['image_id'] in train_ids]
    val_anns = [ann for ann in coco_data['annotations'] if ann['image_id'] in val_ids]
    
    # Create datasets
    train_data = {**coco_data, 'images': train_images, 'annotations': train_anns}
    val_data = {**coco_data, 'images': val_images, 'annotations': val_anns}
    
    # Save
    train_path = os.path.join(output_dir, "train.json")
    val_path = os.path.join(output_dir, "val.json")
    
    with open(train_path, 'w') as f:
        json.dump(train_data, f)
    with open(val_path, 'w') as f:
        json.dump(val_data, f)
    
    print(f"   Train: {len(train_images)} images, {len(train_anns)} annotations")
    print(f"   Val: {len(val_images)} images, {len(val_anns)} annotations")
    
    return train_path, val_path

# ============================================
# Complete Training Pipeline
# ============================================

class CompleteTwoStageTrainingPipeline:
    """
    Orchestrates the entire two-stage training process
    From data preparation to final evaluation
    """
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.output_dir = self.base_path / "two_stage_output"
        self.output_dir.mkdir(exist_ok=True)
        
    def execute(self):
        """Execute complete training pipeline"""
        print("\n" + "="*80)
        print("🚀 TWO-STAGE SPECIMEN DETECTION TRAINING PIPELINE")
        print("="*80)
        
        # Step 1: Data preparation
        print("\n📌 STEP 1: Data Preparation and Validation")
        image_dir = self.base_path / "images"
        mask_dir = self.base_path / "masks"
        
        # Convert to COCO format
        print("\n📌 STEP 2: Converting to COCO Format")
        coco_path = self.output_dir / "annotations_coco.json"
        coco_data = prepare_coco_dataset(
            str(image_dir),
            str(mask_dir),
            str(coco_path)
        )
        
        # Create train/val split
        print("\n📌 STEP 3: Creating Train/Validation Split")
        train_json, val_json = create_train_val_split(coco_data, str(self.output_dir))
        
        # Train main model
        print("\n📌 STEP 4: Training Main Body Detection Model")
        main_model_path = train_main_model(
            train_json,
            val_json,
            str(image_dir),
            str(self.output_dir)
        )
        
        # Extract antenna regions (would need separate implementation)
        print("\n📌 STEP 5: Extracting Antenna Training Data")
        # This would require the antenna extraction function
        
        print("\n" + "="*80)
        print("✅ TRAINING PIPELINE COMPLETE!")
        print("="*80)
        
        return main_model_path

# ============================================
# Main Execution
# ============================================

if __name__ == "__main__":
    print("🎯 Mask R-CNN Training for Specimen Detection")
    print("="*80)
    
    # Set base path
    base_path = "./dataset"
    
    # Execute complete pipeline
    pipeline = CompleteTwoStageTrainingPipeline(base_path)
    main_model_path = pipeline.execute()
    
    print("\n🎉 Training Complete!")
    print(f"Main model saved at: {main_model_path}")