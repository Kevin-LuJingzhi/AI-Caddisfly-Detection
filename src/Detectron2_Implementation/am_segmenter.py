# -*- coding: utf-8 -*-
"""
AM Segmenter Module  
High-precision anterior margin segmentation for caddisfly larvae
720px ROI processing with morphological mask enhancement

Author: Lu Jingzhi
Date: 2024
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from scipy import ndimage
from skimage import morphology, measure, filters
import matplotlib.pyplot as plt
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


class AMSegmenterConfig:
    """Configuration parameters for Anterior Margin segmentation"""
    
    # ROI processing parameters
    TARGET_ROI_SIZE = 720  # High-resolution ROI processing
    ROI_PADDING = 50       # Additional padding around detected region
    
    # Segmentation thresholds
    CONFIDENCE_THRESHOLD = 0.7
    MIN_MASK_AREA = 800    # Minimum valid mask area
    MAX_MASK_AREA = 50000  # Maximum valid mask area
    
    # Morphological operations
    MORPH_KERNEL_SIZE = 7
    CLOSING_ITERATIONS = 3
    OPENING_ITERATIONS = 2
    DILATION_SIZE = 5
    
    # Edge detection and enhancement
    GAUSSIAN_SIGMA = 1.5
    CANNY_LOW = 30
    CANNY_HIGH = 120
    
    # CLAHE parameters for image enhancement
    CLAHE_CLIP_LIMIT = 3.0
    CLAHE_GRID_SIZE = (8, 8)
    
    # Active contour parameters
    SNAKE_ALPHA = 0.1    # Snake length shape parameter
    SNAKE_BETA = 0.1     # Snake smoothness shape parameter  
    SNAKE_GAMMA = 0.01   # Snake external energy parameter


class UNetAMSegmenter(nn.Module):
    """
    Lightweight U-Net architecture for anterior margin segmentation
    Optimized for 720px ROI processing
    """
    
    def __init__(self, in_channels=3, out_channels=1, base_filters=32):
        super(UNetAMSegmenter, self).__init__()
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_filters)
        self.enc2 = self._conv_block(base_filters, base_filters * 2)
        self.enc3 = self._conv_block(base_filters * 2, base_filters * 4)
        self.enc4 = self._conv_block(base_filters * 4, base_filters * 8)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_filters * 8, base_filters * 16)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(base_filters * 16, base_filters * 8, 2, stride=2)
        self.dec4 = self._conv_block(base_filters * 16, base_filters * 8)
        
        self.upconv3 = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, stride=2)
        self.dec3 = self._conv_block(base_filters * 8, base_filters * 4)
        
        self.upconv2 = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, stride=2)
        self.dec2 = self._conv_block(base_filters * 4, base_filters * 2)
        
        self.upconv1 = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, stride=2)
        self.dec1 = self._conv_block(base_filters * 2, base_filters)
        
        # Output layer
        self.final_conv = nn.Conv2d(base_filters, out_channels, 1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2)
        
    def _conv_block(self, in_channels, out_channels):
        """Double convolution block with batch normalization"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder path with skip connections
        d4 = self.upconv4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Output
        return self.final_conv(d1)


class AMSegmenter:
    """
    High-precision Anterior Margin segmentation system
    Features 720px ROI processing and morphological enhancement
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda'):
        """
        Initialize AM segmenter
        
        Args:
            model_path: Path to trained segmentation model
            device: Device for computation ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.config = AMSegmenterConfig()
        
        # Initialize segmentation model
        self.model = UNetAMSegmenter().to(self.device)
        self.model.eval()
        
        if model_path:
            self._load_model_weights(model_path)
        
        # Initialize morphological kernels
        self._init_morphological_kernels()
        
        print(f"AM Segmenter initialized on {self.device}")
    
    def _load_model_weights(self, model_path: str):
        """Load trained model weights"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        print(f"Loaded AM segmentation model from: {model_path}")
    
    def _init_morphological_kernels(self):
        """Initialize morphological operation kernels"""
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.MORPH_KERNEL_SIZE, self.config.MORPH_KERNEL_SIZE)
        )
        
        self.dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.DILATION_SIZE, self.config.DILATION_SIZE)
        )
    
    def segment_anterior_margin(self, image: np.ndarray, 
                               roi_bbox: Optional[List[int]] = None) -> Dict:
        """
        Perform high-precision anterior margin segmentation
        
        Args:
            image: Input image in BGR format
            roi_bbox: Optional ROI bounding box [x1, y1, x2, y2]
            
        Returns:
            Dictionary containing segmentation results
        """
        # Extract and process ROI
        roi_image, roi_info = self._extract_high_res_roi(image, roi_bbox)
        
        # Enhance image for better segmentation
        enhanced_roi = self._enhance_image_quality(roi_image)
        
        # Run neural network segmentation
        initial_mask = self._run_segmentation_model(enhanced_roi)
        
        # Apply morphological refinement
        refined_mask = self._morphological_mask_enhancement(initial_mask)
        
        # Extract detailed measurements
        measurements = self._extract_am_measurements(refined_mask, roi_info)
        
        # Map back to original image coordinates
        full_mask = self._map_to_original_coordinates(refined_mask, roi_info, image.shape[:2])
        
        return {
            'am_mask': full_mask,
            'roi_mask': refined_mask,
            'measurements': measurements,
            'roi_info': roi_info,
            'enhanced_roi': enhanced_roi
        }
    
    def _extract_high_res_roi(self, image: np.ndarray, 
                             bbox: Optional[List[int]] = None) -> Tuple[np.ndarray, Dict]:
        """
        Extract high-resolution ROI for AM segmentation
        
        Args:
            image: Full input image
            bbox: Optional bounding box
            
        Returns:
            Tuple of (ROI image, ROI information)
        """
        h, w = image.shape[:2]
        
        if bbox is None:
            # Use center region if no bbox provided
            center_x, center_y = w // 2, h // 2
            half_size = self.config.TARGET_ROI_SIZE // 2
            x1 = max(0, center_x - half_size)
            y1 = max(0, center_y - half_size)
            x2 = min(w, center_x + half_size)
            y2 = min(h, center_y + half_size)
        else:
            x1, y1, x2, y2 = bbox
            # Add padding for context
            pad = self.config.ROI_PADDING
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
        
        # Extract ROI
        roi = image[y1:y2, x1:x2]
        
        # Resize to target resolution maintaining aspect ratio
        roi_h, roi_w = roi.shape[:2]
        target_size = self.config.TARGET_ROI_SIZE
        
        # Calculate scale factor
        scale = target_size / max(roi_h, roi_w)
        new_h = int(roi_h * scale)
        new_w = int(roi_w * scale)
        
        # Resize with high-quality interpolation
        roi_resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        roi_info = {
            'original_bbox': [x1, y1, x2, y2],
            'scale_factor': scale,
            'roi_shape': roi_resized.shape[:2],
            'target_size': target_size
        }
        
        return roi_resized, roi_info
    
    def _enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image quality for better segmentation
        
        Args:
            image: Input ROI image
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space for better processing
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(
            clipLimit=self.config.CLAHE_CLIP_LIMIT,
            tileGridSize=self.config.CLAHE_GRID_SIZE
        )
        l_enhanced = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # Apply bilateral filter for noise reduction while preserving edges
        filtered = cv2.bilateralFilter(bgr_enhanced, 9, 75, 75)
        
        # Apply gentle Gaussian blur for smoothing
        smoothed = cv2.GaussianBlur(filtered, (3, 3), self.config.GAUSSIAN_SIGMA)
        
        return smoothed
    
    def _run_segmentation_model(self, image: np.ndarray) -> np.ndarray:
        """
        Run neural network segmentation on enhanced image
        
        Args:
            image: Enhanced ROI image
            
        Returns:
            Initial segmentation mask
        """
        # Preprocess for model input
        input_tensor = self._preprocess_for_model(image)
        
        # Run inference
        with torch.no_grad():
            output = self.model(input_tensor)
            mask_prob = torch.sigmoid(output).squeeze().cpu().numpy()
        
        # Threshold to binary mask
        binary_mask = (mask_prob > self.config.CONFIDENCE_THRESHOLD).astype(np.uint8)
        
        # Resize back to ROI size if needed
        if binary_mask.shape != image.shape[:2]:
            binary_mask = cv2.resize(binary_mask, (image.shape[1], image.shape[0]), 
                                   interpolation=cv2.INTER_NEAREST)
        
        return binary_mask
    
    def _preprocess_for_model(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for neural network input
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed tensor
        """
        # Resize to model input size (512x512 for efficiency)
        model_input_size = 512
        resized = cv2.resize(image, (model_input_size, model_input_size))
        
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1))
        tensor = tensor.unsqueeze(0).to(self.device)
        
        return tensor
    
    def _morphological_mask_enhancement(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply comprehensive morphological operations for mask enhancement
        
        Args:
            mask: Initial binary segmentation mask
            
        Returns:
            Enhanced and refined mask
        """
        # Apply closing to fill gaps and holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel,
                               iterations=self.config.CLOSING_ITERATIONS)
        
        # Apply opening to remove noise and small artifacts
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel,
                               iterations=self.config.OPENING_ITERATIONS)
        
        # Fill holes using scipy
        mask_filled = ndimage.binary_fill_holes(mask).astype(np.uint8)
        
        # Remove small connected components
        min_area = self.config.MIN_MASK_AREA
        mask_cleaned = morphology.remove_small_objects(
            mask_filled.astype(bool), min_size=min_area
        ).astype(np.uint8)
        
        # Keep only the largest connected component
        labels = measure.label(mask_cleaned)
        if labels.max() > 0:
            largest_label = np.argmax(np.bincount(labels.flat)[1:]) + 1
            mask_largest = (labels == largest_label).astype(np.uint8)
        else:
            mask_largest = mask_cleaned
        
        # Apply final dilation for smoother boundaries
        mask_final = cv2.dilate(mask_largest, self.dilation_kernel, iterations=1)
        
        return mask_final
    
    def _extract_am_measurements(self, mask: np.ndarray, roi_info: Dict) -> Dict:
        """
        Extract detailed anterior margin measurements
        
        Args:
            mask: Refined segmentation mask
            roi_info: ROI processing information
            
        Returns:
            Dictionary of detailed measurements
        """
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return self._empty_measurements()
        
        # Use largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Basic geometric measurements
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Fitted ellipse (if possible)
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (center_x, center_y), (major_axis, minor_axis), angle = ellipse
            eccentricity = np.sqrt(1 - (minor_axis/major_axis)**2) if major_axis > 0 else 0
        else:
            center_x, center_y = x + w/2, y + h/2
            major_axis, minor_axis, angle = w, h, 0
            eccentricity = 0
        
        # Convex hull properties
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Compactness (circularity)
        compactness = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        # Minimum enclosing circle
        (circle_x, circle_y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * radius * radius
        extent = area / circle_area if circle_area > 0 else 0
        
        # Scale measurements back to original size
        scale_factor = 1.0 / roi_info['scale_factor']
        
        measurements = {
            # Basic dimensions
            'am_width': w * scale_factor,
            'am_height': h * scale_factor,
            'am_area': area * scale_factor * scale_factor,
            'am_perimeter': perimeter * scale_factor,
            
            # Position
            'am_center_x': roi_info['original_bbox'][0] + center_x * scale_factor,
            'am_center_y': roi_info['original_bbox'][1] + center_y * scale_factor,
            
            # Shape descriptors
            'am_major_axis': major_axis * scale_factor,
            'am_minor_axis': minor_axis * scale_factor,
            'am_orientation': angle,
            'am_eccentricity': eccentricity,
            'am_solidity': solidity,
            'am_compactness': compactness,
            'am_extent': extent,
            
            # Additional properties
            'am_aspect_ratio': w / h if h > 0 else 0,
            'am_hull_area': hull_area * scale_factor * scale_factor,
            'am_min_enclosing_radius': radius * scale_factor
        }
        
        return measurements
    
    def _empty_measurements(self) -> Dict:
        """Return empty measurements dictionary"""
        return {
            'am_width': 0, 'am_height': 0, 'am_area': 0, 'am_perimeter': 0,
            'am_center_x': 0, 'am_center_y': 0,
            'am_major_axis': 0, 'am_minor_axis': 0, 'am_orientation': 0,
            'am_eccentricity': 0, 'am_solidity': 0, 'am_compactness': 0,
            'am_extent': 0, 'am_aspect_ratio': 0,
            'am_hull_area': 0, 'am_min_enclosing_radius': 0
        }
    
    def _map_to_original_coordinates(self, roi_mask: np.ndarray, 
                                   roi_info: Dict, original_shape: Tuple[int, int]) -> np.ndarray:
        """
        Map ROI mask back to original image coordinates
        
        Args:
            roi_mask: Segmentation mask in ROI coordinates
            roi_info: ROI processing information
            original_shape: Original image shape (H, W)
            
        Returns:
            Mask in original image coordinates
        """
        # Create full-size mask
        full_mask = np.zeros(original_shape, dtype=np.uint8)
        
        # Scale ROI mask back to original ROI size
        x1, y1, x2, y2 = roi_info['original_bbox']
        orig_roi_h = y2 - y1
        orig_roi_w = x2 - x1
        
        # Resize mask back to original ROI size
        mask_resized = cv2.resize(roi_mask, (orig_roi_w, orig_roi_h),
                                interpolation=cv2.INTER_NEAREST)
        
        # Place mask in full image
        full_mask[y1:y2, x1:x2] = mask_resized
        
        return full_mask
    
    def visualize_am_segmentation(self, image: np.ndarray, results: Dict,
                                 save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize anterior margin segmentation results
        
        Args:
            image: Original input image
            results: Segmentation results
            save_path: Optional path to save visualization
            
        Returns:
            Visualization image
        """
        vis_img = image.copy()
        mask = results['am_mask']
        
        # Create colored mask overlay
        colored_mask = np.zeros_like(vis_img)
        colored_mask[:, :, 1] = mask * 255  # Green channel for AM
        
        # Blend with original image
        alpha = 0.4
        vis_img = cv2.addWeighted(vis_img, 1-alpha, colored_mask, alpha, 0)
        
        # Draw contour outline
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(vis_img, contours, -1, 
                           tuple(int(c) for c in self._hex_to_rgb(COLORS['quaternary'])), 3)
        
        # Add measurement overlay
        measurements = results['measurements']
        if measurements['am_area'] > 0:
            info_text = [
                f"AM Width: {measurements['am_width']:.1f}px",
                f"AM Height: {measurements['am_height']:.1f}px", 
                f"AM Area: {measurements['am_area']:.0f}px²",
                f"Solidity: {measurements['am_solidity']:.3f}",
                f"Compactness: {measurements['am_compactness']:.3f}",
                f"Eccentricity: {measurements['am_eccentricity']:.3f}"
            ]
            
            # Draw info background
            text_height = len(info_text) * 22 + 20
            cv2.rectangle(vis_img, (10, 10), (280, text_height), (0, 0, 0), -1)
            cv2.rectangle(vis_img, (10, 10), (280, text_height), 
                         tuple(int(c) for c in self._hex_to_rgb(COLORS['primary'])), 2)
            
            # Draw text
            for i, text in enumerate(info_text):
                cv2.putText(vis_img, text, (15, 30 + i * 22),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if save_path:
            cv2.imwrite(save_path, vis_img)
            print(f"AM segmentation visualization saved to: {save_path}")
        
        return vis_img
    
    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def batch_segment(self, image_paths: List[str], 
                     save_masks: bool = True) -> List[Dict]:
        """
        Perform batch anterior margin segmentation
        
        Args:
            image_paths: List of image file paths
            save_masks: Whether to save segmentation masks
            
        Returns:
            List of segmentation results
        """
        all_results = []
        
        for img_path in image_paths:
            print(f"Processing AM segmentation: {img_path}")
            
            # Load image
            image = cv2.imread(img_path)
            if image is None:
                print(f"Failed to load image: {img_path}")
                continue
            
            # Segment anterior margin
            results = self.segment_anterior_margin(image)
            results['image_path'] = img_path
            
            all_results.append(results)
            
            # Save results if requested
            if save_masks:
                base_name = img_path.replace('.jpg', '').replace('.png', '')
                
                # Save binary mask
                mask_path = f"{base_name}_am_mask.png"
                cv2.imwrite(mask_path, results['am_mask'] * 255)
                
                # Save visualization
                vis_path = f"{base_name}_am_segmentation.jpg"
                self.visualize_am_segmentation(image, results, vis_path)
            
            print(f"  AM area: {results['measurements']['am_area']:.0f} px²")
        
        return all_results
    
    def export_measurements(self, results: List[Dict], output_path: str):
        """
        Export measurements to CSV file
        
        Args:
            results: List of segmentation results
            output_path: Path to save CSV file
        """
        import pandas as pd
        
        # Extract measurements data
        data = []
        for result in results:
            row = {'image_path': result.get('image_path', '')}
            row.update(result['measurements'])
            data.append(row)
        
        # Create DataFrame and save
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)
        print(f"AM measurements exported to: {output_path}")


def main():
    """Example usage of AM Segmenter"""
    print("AM Segmenter for Caddisfly Larvae")
    print("=" * 50)
    
    # Initialize AM segmenter
    segmenter = AMSegmenter(device='cpu')  # Use 'cuda' if GPU available
    
    print(f"\nAM Segmenter Configuration:")
    print(f"  Target ROI size: {segmenter.config.TARGET_ROI_SIZE}px")
    print(f"  Morphological kernel: {segmenter.config.MORPH_KERNEL_SIZE}x{segmenter.config.MORPH_KERNEL_SIZE}")
    print(f"  CLAHE enhancement: clip={segmenter.config.CLAHE_CLIP_LIMIT}")
    print(f"  Confidence threshold: {segmenter.config.CONFIDENCE_THRESHOLD}")
    
    # Simulate segmentation
    dummy_image = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
    
    print(f"\nRunning AM segmentation simulation...")
    results = segmenter.segment_anterior_margin(dummy_image)
    
    print(f"Segmentation Results:")
    measurements = results['measurements']
    print(f"  AM Area: {measurements['am_area']:.0f} px²")
    print(f"  AM Solidity: {measurements['am_solidity']:.3f}")
    print(f"  AM Compactness: {measurements['am_compactness']:.3f}")
    print(f"  AM Eccentricity: {measurements['am_eccentricity']:.3f}")
    
    print(f"\nAM segmentation simulation complete!")


if __name__ == "__main__":
    main()