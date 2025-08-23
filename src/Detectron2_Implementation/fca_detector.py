# -*- coding: utf-8 -*-
"""
FCA Detector Module
Specialized detection for Frontoclypeal Apotome (FCA) in caddisfly larvae
Optimized anchor ratios [0.5, 1, 2] and 320px resolution adaptation

Author: Lu Jingzhi
Date: 2024
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.structures import BoxMode
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
import warnings
warnings.filterwarnings('ignore')

# Professional color palette matching project style
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C', 
    'tertiary': '#3498DB',
    'quaternary': '#27AE60',
    'highlight': '#F39C12'
}


class FCADetectorConfig:
    """Configuration parameters for FCA detection module"""
    
    # Model architecture 
    BASE_MODEL = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    
    # FCA-optimized anchor configuration
    ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
    ANCHOR_ASPECT_RATIOS = [[0.5, 1.0, 2.0]]  # Specialized for FCA morphology
    
    # Resolution optimization
    INPUT_MIN_SIZE = 320  # Optimized for small FCA features
    INPUT_MAX_SIZE = 640
    
    # Detection thresholds
    SCORE_THRESH = 0.5
    NMS_THRESH = 0.5
    FCA_MIN_CONFIDENCE = 0.7
    
    # FCA morphological constraints
    FCA_MIN_AREA = 100   # pixels
    FCA_MAX_AREA = 8000  # pixels
    FCA_MIN_WIDTH = 20   # pixels
    FCA_MAX_WIDTH = 200  # pixels
    
    # Training parameters
    BASE_LR = 0.00025
    MAX_ITER = 5000
    BATCH_SIZE = 4
    
    # Class configuration
    NUM_CLASSES = 4  # background, antenna, main_body, fca
    CLASS_NAMES = ['background', 'antenna', 'main_body', 'fca']


class FCADetector:
    """
    Specialized detector for Frontoclypeal Apotome (FCA) detection
    Features optimized anchor ratios and 320px resolution processing
    """
    
    def __init__(self, model_weights_path: Optional[str] = None, device: str = 'cuda'):
        """
        Initialize FCA detector
        
        Args:
            model_weights_path: Path to trained model weights
            device: Device for inference ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.cfg = self._setup_detectron2_config()
        
        # Build and load model
        self.model = build_model(self.cfg)
        self.model.to(self.device)
        self.model.eval()
        
        if model_weights_path:
            self._load_model_weights(model_weights_path)
        
        # Initialize predictor
        self.predictor = DefaultPredictor(self.cfg)
        
        print(f"FCA Detector initialized on {self.device}")
    
    def _setup_detectron2_config(self):
        """Setup Detectron2 configuration for FCA detection"""
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(FCADetectorConfig.BASE_MODEL))
        
        # Model configuration
        cfg.MODEL.DEVICE = self.device
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = FCADetectorConfig.NUM_CLASSES - 1  # exclude background
        
        # Anchor generator for FCA detection
        cfg.MODEL.ANCHOR_GENERATOR.SIZES = FCADetectorConfig.ANCHOR_SIZES
        cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = FCADetectorConfig.ANCHOR_ASPECT_RATIOS
        
        # RPN configuration
        cfg.MODEL.RPN.PRE_NMS_TOPK_TRAIN = 2000
        cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = 1000
        cfg.MODEL.RPN.POST_NMS_TOPK_TRAIN = 1000
        cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 500
        
        # ROI Heads configuration
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = FCADetectorConfig.SCORE_THRESH
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = FCADetectorConfig.NMS_THRESH
        
        # Input resolution optimization
        cfg.INPUT.MIN_SIZE_TRAIN = (FCADetectorConfig.INPUT_MIN_SIZE,)
        cfg.INPUT.MAX_SIZE_TRAIN = FCADetectorConfig.INPUT_MAX_SIZE
        cfg.INPUT.MIN_SIZE_TEST = FCADetectorConfig.INPUT_MIN_SIZE
        cfg.INPUT.MAX_SIZE_TEST = FCADetectorConfig.INPUT_MAX_SIZE
        
        # Training configuration
        cfg.SOLVER.BASE_LR = FCADetectorConfig.BASE_LR
        cfg.SOLVER.MAX_ITER = FCADetectorConfig.MAX_ITER
        cfg.SOLVER.IMS_PER_BATCH = FCADetectorConfig.BATCH_SIZE
        
        return cfg
    
    def _load_model_weights(self, weights_path: str):
        """Load trained model weights"""
        checkpointer = DetectionCheckpointer(self.model)
        checkpointer.load(weights_path)
        print(f"Loaded FCA detector weights from: {weights_path}")
    
    def detect_fca(self, image: np.ndarray) -> Dict:
        """
        Detect FCA regions in input image
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dictionary containing FCA detection results
        """
        # Preprocess image to target resolution
        processed_img = self._preprocess_image(image)
        
        # Run detection
        outputs = self.predictor(processed_img)
        
        # Extract FCA-specific detections
        fca_detections = self._extract_fca_detections(outputs, image.shape)
        
        # Apply morphological constraints
        filtered_detections = self._apply_fca_constraints(fca_detections)
        
        # Calculate FCA measurements
        measurements = self._calculate_fca_measurements(filtered_detections)
        
        return {
            'fca_detections': filtered_detections,
            'fca_measurements': measurements,
            'num_fca_detected': len(filtered_detections),
            'raw_outputs': outputs
        }
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for FCA detection
        
        Args:
            image: Input BGR image
            
        Returns:
            Preprocessed image
        """
        # Ensure image is in correct format
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Input image must be BGR format with 3 channels")
        
        # Resize to optimal resolution for FCA detection
        height, width = image.shape[:2]
        target_size = FCADetectorConfig.INPUT_MIN_SIZE
        
        # Calculate scaling to maintain aspect ratio
        scale = target_size / min(height, width)
        new_height = int(height * scale)
        new_width = int(width * scale)
        
        # Apply limit on maximum size
        if max(new_height, new_width) > FCADetectorConfig.INPUT_MAX_SIZE:
            scale = FCADetectorConfig.INPUT_MAX_SIZE / max(height, width)
            new_height = int(height * scale)
            new_width = int(width * scale)
        
        processed = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        return processed
    
    def _extract_fca_detections(self, outputs, original_shape: Tuple[int, int]) -> List[Dict]:
        """
        Extract FCA-specific detections from model outputs
        
        Args:
            outputs: Model detection outputs
            original_shape: Original image dimensions (H, W)
            
        Returns:
            List of FCA detection dictionaries
        """
        detections = []
        instances = outputs["instances"]
        
        if len(instances) == 0:
            return detections
        
        boxes = instances.pred_boxes.tensor.cpu().numpy()
        scores = instances.scores.cpu().numpy()
        classes = instances.pred_classes.cpu().numpy()
        
        # Scale boxes back to original image size
        scale_y = original_shape[0] / instances.image_size[0]
        scale_x = original_shape[1] / instances.image_size[1]
        
        for box, score, cls in zip(boxes, scores, classes):
            # Only process FCA detections (class index 3 for FCA)
            if cls != 3:  # Skip non-FCA detections
                continue
            
            # Scale coordinates back to original size
            x1, y1, x2, y2 = box
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
            
            # Calculate detection properties
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height > 0 else 0
            
            detection = {
                'bbox': [x1, y1, x2, y2],
                'confidence': float(score),
                'class': 'fca',
                'width': width,
                'height': height,
                'area': area,
                'aspect_ratio': aspect_ratio,
                'centroid': [(x1 + x2) // 2, (y1 + y2) // 2]
            }
            
            detections.append(detection)
        
        return detections
    
    def _apply_fca_constraints(self, detections: List[Dict]) -> List[Dict]:
        """
        Apply morphological constraints specific to FCA
        
        Args:
            detections: Raw FCA detections
            
        Returns:
            Filtered detections meeting FCA constraints
        """
        filtered = []
        
        for det in detections:
            # Check confidence threshold
            if det['confidence'] < FCADetectorConfig.FCA_MIN_CONFIDENCE:
                continue
            
            # Check area constraints
            if not (FCADetectorConfig.FCA_MIN_AREA <= det['area'] <= FCADetectorConfig.FCA_MAX_AREA):
                continue
            
            # Check width constraints
            if not (FCADetectorConfig.FCA_MIN_WIDTH <= det['width'] <= FCADetectorConfig.FCA_MAX_WIDTH):
                continue
            
            # Check aspect ratio (FCA should be relatively elongated)
            if det['aspect_ratio'] < 0.3 or det['aspect_ratio'] > 5.0:
                continue
            
            filtered.append(det)
        
        # Apply Non-Maximum Suppression if multiple FCA detected
        if len(filtered) > 1:
            filtered = self._apply_fca_nms(filtered)
        
        return filtered
    
    def _apply_fca_nms(self, detections: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
        """
        Apply Non-Maximum Suppression for FCA detections
        
        Args:
            detections: List of FCA detections
            iou_threshold: IoU threshold for NMS
            
        Returns:
            Filtered detections after NMS
        """
        if len(detections) <= 1:
            return detections
        
        # Sort by confidence score (descending)
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        for i, det in enumerate(detections):
            should_keep = True
            
            for kept_det in keep:
                iou = self._calculate_bbox_iou(det['bbox'], kept_det['bbox'])
                if iou > iou_threshold:
                    should_keep = False
                    break
            
            if should_keep:
                keep.append(det)
        
        return keep
    
    def _calculate_bbox_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate IoU between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection
        x1_inter = max(x1_1, x1_2)
        y1_inter = max(y1_1, y1_2)
        x2_inter = min(x2_1, x2_2)
        y2_inter = min(y2_1, y2_2)
        
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        
        intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_fca_measurements(self, detections: List[Dict]) -> Dict:
        """
        Calculate detailed FCA measurements
        
        Args:
            detections: List of FCA detections
            
        Returns:
            Dictionary of FCA measurements
        """
        if not detections:
            return {
                'fca_width': 0,
                'fca_height': 0,
                'fca_area': 0,
                'fca_aspect_ratio': 0,
                'fca_confidence': 0,
                'fca_centroid': [0, 0]
            }
        
        # Use highest confidence detection for measurements
        best_detection = max(detections, key=lambda x: x['confidence'])
        
        measurements = {
            'fca_width': best_detection['width'],
            'fca_height': best_detection['height'],
            'fca_area': best_detection['area'],
            'fca_aspect_ratio': best_detection['aspect_ratio'],
            'fca_confidence': best_detection['confidence'],
            'fca_centroid': best_detection['centroid']
        }
        
        return measurements
    
    def visualize_fca_detection(self, image: np.ndarray, results: Dict, 
                               save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize FCA detection results
        
        Args:
            image: Original input image
            results: FCA detection results
            save_path: Optional path to save visualization
            
        Returns:
            Visualization image with FCA detections
        """
        vis_img = image.copy()
        
        # Draw FCA detections
        for detection in results['fca_detections']:
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), 
                         tuple(int(c) for c in self._hex_to_rgb(COLORS['quaternary'])), 3)
            
            # Add confidence label
            label = f"FCA: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Draw label background
            cv2.rectangle(vis_img, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         tuple(int(c) for c in self._hex_to_rgb(COLORS['quaternary'])), -1)
            
            # Draw label text
            cv2.putText(vis_img, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add measurements overlay
        measurements = results['fca_measurements']
        if measurements['fca_width'] > 0:
            info_text = [
                f"FCA Width: {measurements['fca_width']}px",
                f"FCA Area: {measurements['fca_area']}px²",
                f"Aspect Ratio: {measurements['fca_aspect_ratio']:.2f}",
                f"Confidence: {measurements['fca_confidence']:.3f}"
            ]
            
            # Draw info background
            text_height = len(info_text) * 25 + 10
            cv2.rectangle(vis_img, (10, 10), (300, text_height), (0, 0, 0), -1)
            cv2.rectangle(vis_img, (10, 10), (300, text_height), 
                         tuple(int(c) for c in self._hex_to_rgb(COLORS['primary'])), 2)
            
            # Draw info text
            for i, text in enumerate(info_text):
                cv2.putText(vis_img, text, (15, 30 + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if save_path:
            cv2.imwrite(save_path, vis_img)
            print(f"FCA detection visualization saved to: {save_path}")
        
        return vis_img
    
    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def batch_fca_detection(self, image_paths: List[str], 
                           save_visualizations: bool = True) -> List[Dict]:
        """
        Perform batch FCA detection on multiple images
        
        Args:
            image_paths: List of image file paths
            save_visualizations: Whether to save visualization images
            
        Returns:
            List of detection results for each image
        """
        all_results = []
        
        for img_path in image_paths:
            print(f"Processing: {img_path}")
            
            # Load image
            image = cv2.imread(img_path)
            if image is None:
                print(f"Failed to load image: {img_path}")
                continue
            
            # Detect FCA
            results = self.detect_fca(image)
            results['image_path'] = img_path
            
            all_results.append(results)
            
            # Save visualization if requested
            if save_visualizations:
                vis_path = img_path.replace('.jpg', '_fca_detection.jpg')
                self.visualize_fca_detection(image, results, vis_path)
            
            print(f"  Detected {results['num_fca_detected']} FCA regions")
        
        return all_results
    
    def export_detection_results(self, results: List[Dict], output_path: str):
        """
        Export detection results to JSON file
        
        Args:
            results: List of detection results
            output_path: Path to save JSON file
        """
        import json
        from pathlib import Path
        
        # Convert numpy arrays to lists for JSON serialization
        export_data = []
        for result in results:
            export_result = {
                'image_path': result.get('image_path', ''),
                'num_fca_detected': result['num_fca_detected'],
                'fca_measurements': result['fca_measurements'],
                'detections': []
            }
            
            for detection in result['fca_detections']:
                det_data = {
                    'bbox': detection['bbox'],
                    'confidence': detection['confidence'],
                    'width': detection['width'],
                    'height': detection['height'],
                    'area': detection['area'],
                    'aspect_ratio': detection['aspect_ratio']
                }
                export_result['detections'].append(det_data)
            
            export_data.append(export_result)
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"Detection results exported to: {output_path}")


def main():
    """Example usage of FCA Detector"""
    print("FCA Detector for Caddisfly Larvae")
    print("=" * 50)
    
    # Initialize FCA detector
    detector = FCADetector(device='cpu')  # Use 'cuda' if GPU available
    
    print(f"\nFCA Detector Configuration:")
    print(f"  Input resolution: {FCADetectorConfig.INPUT_MIN_SIZE}px")
    print(f"  Anchor ratios: {FCADetectorConfig.ANCHOR_ASPECT_RATIOS[0]}")
    print(f"  Confidence threshold: {FCADetectorConfig.FCA_MIN_CONFIDENCE}")
    print(f"  Area constraints: {FCADetectorConfig.FCA_MIN_AREA}-{FCADetectorConfig.FCA_MAX_AREA} px²")
    
    # Simulate FCA detection
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    print(f"\nRunning FCA detection simulation...")
    results = detector.detect_fca(dummy_image)
    
    print(f"Detection Results:")
    print(f"  FCA regions detected: {results['num_fca_detected']}")
    
    if results['num_fca_detected'] > 0:
        measurements = results['fca_measurements']
        print(f"  FCA width: {measurements['fca_width']}px")
        print(f"  FCA area: {measurements['fca_area']}px²")
        print(f"  Confidence: {measurements['fca_confidence']:.3f}")
    
    print(f"\nFCA detection simulation complete!")


if __name__ == "__main__":
    main()