# -*- coding: utf-8 -*-
"""
Unified Two-Stage Detection System
Combines main body detection and antenna detection into a single interface
"""

import os
import json
import cv2
import numpy as np
import torch
from pathlib import Path
import time
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum
import logging
from datetime import datetime

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.structures import Instances
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# Data Structure Definitions
# ============================================

class DetectionMode(Enum):
    """Detection mode enumeration"""
    FULL = "full"  # Complete two-stage detection
    FAST = "fast"  # Main body detection only
    ANTENNA_ONLY = "antenna_only"  # Antenna detection only (requires main body location)

@dataclass
class DetectionConfig:
    """Detection configuration"""
    # Main body detection config
    main_score_threshold: float = 0.5
    main_nms_threshold: float = 0.5
    
    # Antenna detection config
    antenna_score_threshold: float = 0.3
    antenna_nms_threshold: float = 0.5
    
    # Region extraction config
    top_ratio: float = 0.15  # Top region ratio
    expand_ratio: float = 0.1  # Horizontal expansion ratio
    
    # Performance config
    use_cache: bool = True
    batch_size: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Visualization config
    visualize: bool = False
    save_visualization: bool = False
    visualization_path: str = "./visualizations"

@dataclass
class DetectionResult:
    """Detection result"""
    # Main body detection results
    main_instances: Optional[Instances] = None
    main_bbox: Optional[np.ndarray] = None
    main_mask: Optional[np.ndarray] = None
    main_score: Optional[float] = None
    
    # Antenna detection results
    antenna_instances: Optional[Instances] = None
    antenna_count: int = 0
    antenna_bboxes: Optional[np.ndarray] = None
    antenna_masks: Optional[List[np.ndarray]] = None
    antenna_scores: Optional[np.ndarray] = None
    
    # Metadata
    mode: DetectionMode = DetectionMode.FULL
    processing_time: Dict[str, float] = None
    image_size: Tuple[int, int] = None
    top_region: Optional[Tuple[int, int, int, int]] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format"""
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy(item) for item in obj]
            return obj
        
        return {
            'main_detected': self.main_instances is not None and len(self.main_instances) > 0,
            'main_score': float(self.main_score) if self.main_score is not None else None,
            'antenna_detected': self.antenna_count > 0,
            'antenna_count': int(self.antenna_count),
            'antenna_scores': self.antenna_scores.tolist() if self.antenna_scores is not None else [],
            'mode': self.mode.value,
            'processing_time': self.processing_time,
            'image_size': convert_numpy(self.image_size) if self.image_size else None,
            'top_region': convert_numpy(self.top_region) if self.top_region else None
        }

# ============================================
# Unified Detector Implementation
# ============================================

class UnifiedDetector:
    """Unified two-stage detector"""
    
    def __init__(self,
                 main_model_path: str,
                 antenna_model_path: str,
                 config: Optional[DetectionConfig] = None):
        """
        Initialize unified detector
        
        Args:
            main_model_path: Path to main body detection model
            antenna_model_path: Path to antenna detection model
            config: Detection configuration
        """
        self.config = config or DetectionConfig()
        self._cache = {}
        
        logger.info("Initializing unified detector...")
        
        # Load main body detection model
        self._load_main_model(main_model_path)
        
        # Load antenna detection model
        self._load_antenna_model(antenna_model_path)
        
        # Set up metadata
        self._setup_metadata()
        
        logger.info("✅ Unified detector initialization complete")
    
    def _load_main_model(self, model_path: str):
        """Load main body detection model"""
        logger.info(f"Loading main body model: {model_path}")
        
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.config.main_score_threshold
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = self.config.main_nms_threshold
        cfg.MODEL.DEVICE = self.config.device
        cfg.INPUT.MIN_SIZE_TEST = 480
        cfg.INPUT.MAX_SIZE_TEST = 720
        cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
        
        self.main_predictor = DefaultPredictor(cfg)
        self.main_cfg = cfg
    
    def _load_antenna_model(self, model_path: str):
        """Load antenna detection model"""
        logger.info(f"Loading antenna model: {model_path}")
        
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.config.antenna_score_threshold
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = self.config.antenna_nms_threshold
        cfg.MODEL.DEVICE = self.config.device
        cfg.INPUT.MIN_SIZE_TEST = 256
        cfg.INPUT.MAX_SIZE_TEST = 320
        cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
        
        self.antenna_predictor = DefaultPredictor(cfg)
        self.antenna_cfg = cfg
    
    def _setup_metadata(self):
        """Set up visualization metadata"""
        # Main body metadata
        self.main_metadata = MetadataCatalog.get("unified_main")
        self.main_metadata.thing_classes = ["specimen"]
        self.main_metadata.thing_colors = [(0, 255, 0)]  # Green
        
        # Antenna metadata
        self.antenna_metadata = MetadataCatalog.get("unified_antenna")
        self.antenna_metadata.thing_classes = ["antenna"]
        self.antenna_metadata.thing_colors = [(255, 0, 0)]  # Red
    
    def detect(self,
               image: Union[str, np.ndarray],
               mode: Union[str, DetectionMode] = DetectionMode.FULL,
               custom_config: Optional[Dict] = None) -> DetectionResult:
        """
        Perform detection
        
        Args:
            image: Image path or numpy array
            mode: Detection mode
            custom_config: Custom configuration (temporarily override defaults)
            
        Returns:
            DetectionResult: Detection results
        """
        # Process input
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"Unable to read image: {image}")
            img_path = image
        else:
            img = image
            img_path = None
        
        # Process mode
        if isinstance(mode, str):
            mode = DetectionMode(mode)
        
        # Apply temporary config
        config = self.config
        if custom_config:
            import copy
            config = copy.deepcopy(self.config)
            for key, value in custom_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)
        
        # Check cache
        cache_key = None
        if config.use_cache and img_path:
            cache_key = f"{img_path}_{mode.value}"
            if cache_key in self._cache:
                logger.info(f"Using cached result: {cache_key}")
                return self._cache[cache_key]
        
        # Perform detection
        start_time = time.time()
        result = DetectionResult(
            mode=mode,
            image_size=(img.shape[1], img.shape[0]),
            processing_time={}
        )
        
        # Execute different detection flows based on mode
        if mode == DetectionMode.FAST:
            self._detect_main_only(img, result)
        elif mode == DetectionMode.FULL:
            self._detect_full(img, result, config)
        elif mode == DetectionMode.ANTENNA_ONLY:
            raise NotImplementedError("ANTENNA_ONLY mode requires main body location")
        
        result.processing_time['total'] = time.time() - start_time
        
        # Cache result
        if config.use_cache and cache_key:
            self._cache[cache_key] = result
        
        # Visualization
        if config.visualize:
            self.visualize(img, result, save=config.save_visualization)
        
        return result
    
    def _detect_main_only(self, img: np.ndarray, result: DetectionResult):
        """Perform main body detection only"""
        start_time = time.time()
        
        outputs = self.main_predictor(img)
        instances = outputs["instances"].to("cpu")
        
        result.main_instances = instances
        
        if len(instances) > 0:
            best_idx = instances.scores.argmax()
            result.main_bbox = instances.pred_boxes.tensor[best_idx].numpy()
            result.main_mask = instances.pred_masks[best_idx].numpy()
            result.main_score = instances.scores[best_idx].item()
        
        result.processing_time['main_detection'] = time.time() - start_time
    
    def _detect_full(self, img: np.ndarray, result: DetectionResult, config: DetectionConfig):
        """Complete two-stage detection"""
        # Stage 1: Main body detection
        self._detect_main_only(img, result)
        
        if result.main_bbox is None:
            return
        
        # Stage 2: Antenna detection
        start_time = time.time()
        
        # Extract top region
        top_region, crop_coords = self._extract_top_region(
            img, result.main_bbox, config.top_ratio, config.expand_ratio
        )
        result.top_region = crop_coords
        
        # Detect antennas
        antenna_outputs = self.antenna_predictor(top_region)
        antenna_instances = antenna_outputs["instances"].to("cpu")
        
        if len(antenna_instances) > 0:
            # Map coordinates back to original image
            self._map_antenna_to_original(antenna_instances, crop_coords, img.shape)
            
            result.antenna_instances = antenna_instances
            result.antenna_count = len(antenna_instances)
            result.antenna_bboxes = antenna_instances.pred_boxes.tensor.numpy()
            result.antenna_masks = [mask.numpy() for mask in antenna_instances.pred_masks]
            result.antenna_scores = antenna_instances.scores.numpy()
        
        result.processing_time['antenna_detection'] = time.time() - start_time
    
    def _extract_top_region(self, img: np.ndarray, bbox: np.ndarray,
                           top_ratio: float, expand_ratio: float) -> Tuple[np.ndarray, Tuple]:
        """Extract top region"""
        x1, y1, x2, y2 = bbox.astype(int)
        width = x2 - x1
        height = y2 - y1
        
        # Calculate top region
        top_height = int(height * top_ratio)
        expand_width = int(width * expand_ratio)
        
        # Crop coordinates
        crop_x1 = max(0, x1 - expand_width)
        crop_y1 = y1
        crop_x2 = min(img.shape[1], x2 + expand_width)
        crop_y2 = y1 + top_height
        
        # Crop image
        top_region = img[crop_y1:crop_y2, crop_x1:crop_x2]
        
        return top_region, (crop_x1, crop_y1, crop_x2, crop_y2)
    
    def _map_antenna_to_original(self, instances: Instances, crop_coords: Tuple,
                                 original_shape: Tuple):
        """Map antenna detection results back to original image coordinates"""
        crop_x1, crop_y1, crop_x2, crop_y2 = crop_coords
        
        # Adjust bounding boxes
        instances.pred_boxes.tensor[:, [0, 2]] += crop_x1
        instances.pred_boxes.tensor[:, [1, 3]] += crop_y1
        
        # Adjust masks
        h, w = original_shape[:2]
        full_masks = []
        
        for mask in instances.pred_masks:
            full_mask = torch.zeros((h, w), dtype=torch.bool)
            full_mask[crop_y1:crop_y2, crop_x1:crop_x2] = mask
            full_masks.append(full_mask)
        
        instances.pred_masks = torch.stack(full_masks)
    
    def batch_detect(self,
                    images: List[Union[str, np.ndarray]],
                    mode: Union[str, DetectionMode] = DetectionMode.FULL,
                    show_progress: bool = True) -> List[DetectionResult]:
        """
        Batch detection
        
        Args:
            images: List of images
            mode: Detection mode
            show_progress: Whether to show progress bar
            
        Returns:
            List[DetectionResult]: List of detection results
        """
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(images, desc="Batch detection") if show_progress else images
        
        for image in iterator:
            try:
                result = self.detect(image, mode)
                results.append(result)
            except Exception as e:
                logger.error(f"Detection failed: {e}")
                results.append(None)
        
        return results
    
    def visualize(self,
                  image: Union[str, np.ndarray],
                  result: DetectionResult,
                  save: bool = False,
                  show: bool = True) -> np.ndarray:
        """
        Visualize detection results
        
        Args:
            image: Image
            result: Detection result
            save: Whether to save
            show: Whether to display
            
        Returns:
            np.ndarray: Visualization image
        """
        # Process input image
        if isinstance(image, str):
            img = cv2.imread(image)
            img_name = Path(image).stem
        else:
            img = image
            img_name = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        visualizer = Visualizer(img_rgb.copy(), scale=1.0)
        
        # Draw main body
        if result.main_instances is not None and len(result.main_instances) > 0:
            visualizer = Visualizer(img_rgb.copy(), metadata=self.main_metadata, scale=1.0)
            vis_output = visualizer.draw_instance_predictions(result.main_instances)
            img_rgb = vis_output.get_image()
        
        # Draw antennas
        if result.antenna_instances is not None and len(result.antenna_instances) > 0:
            visualizer = Visualizer(img_rgb, metadata=self.antenna_metadata, scale=1.0)
            vis_output = visualizer.draw_instance_predictions(result.antenna_instances)
            img_rgb = vis_output.get_image()
        
        # Add statistics info
        info_text = f"Mode: {result.mode.value} | "
        if result.main_score is not None:
            info_text += f"Main: {result.main_score:.3f} | "
        info_text += f"Antennas: {result.antenna_count}"
        
        cv2.putText(img_rgb, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                   cv2.LINE_AA)
        
        # Display
        if show:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 8))
            plt.imshow(img_rgb)
            plt.title(f"Detection Result - {img_name}")
            plt.axis('off')
            plt.show()
        
        # Save
        if save:
            save_dir = Path(self.config.visualization_path)
            save_dir.mkdir(exist_ok=True)
            save_path = save_dir / f"{img_name}_detection.jpg"
            cv2.imwrite(str(save_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            logger.info(f"Visualization saved to: {save_path}")
        
        return img_rgb
    
    def update_config(self, **kwargs):
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                logger.info(f"Updated config: {key} = {value}")
            else:
                logger.warning(f"Unknown config parameter: {key}")
    
    def clear_cache(self):
        """Clear cache"""
        self._cache.clear()
        logger.info("Cache cleared")
    
    def get_stats(self) -> Dict:
        """Get detector statistics"""
        return {
            'device': self.config.device,
            'cache_size': len(self._cache),
            'main_threshold': self.config.main_score_threshold,
            'antenna_threshold': self.config.antenna_score_threshold,
            'top_ratio': self.config.top_ratio,
            'expand_ratio': self.config.expand_ratio
        }
    
    def save_model_info(self, save_path: str):
        """Save model information"""
        info = {
            'main_model_config': self.main_cfg.dump(),
            'antenna_model_config': self.antenna_cfg.dump(),
            'detector_config': self.config.__dict__,
            'stats': self.get_stats()
        }
        
        with open(save_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"Model info saved to: {save_path}")

# ============================================
# Convenience Functions
# ============================================

def create_unified_detector(base_path: str = None) -> UnifiedDetector:
    """Convenience function to create unified detector"""
    
    if base_path is None:
        base_path = "./models"
    
    # Find model paths
    main_model_path = os.path.join(base_path, "main_model/model_final.pth")
    antenna_model_path = os.path.join(base_path, "antenna_model/model_final.pth")
    
    if not os.path.exists(main_model_path) or not os.path.exists(antenna_model_path):
        raise FileNotFoundError("Model files not found")
    
    # Create detector
    config = DetectionConfig()
    detector = UnifiedDetector(main_model_path, antenna_model_path, config)
    
    return detector

# ============================================
# Example Usage
# ============================================

if __name__ == "__main__":
    # Create detector
    detector = create_unified_detector()
    
    # Single image detection
    result = detector.detect("test_image.jpg", mode=DetectionMode.FULL)
    print(f"Detection result: {json.dumps(result.to_dict(), indent=2)}")
    
    # Batch detection
    images = ["image1.jpg", "image2.jpg", "image3.jpg"]
    results = detector.batch_detect(images)
    
    # Update configuration
    detector.update_config(top_ratio=0.2, antenna_score_threshold=0.25)