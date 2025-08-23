#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
COCO Format Converter for Caddisfly Larvae Detection
Professional COCO dataset creation from Labelme annotations

Implements comprehensive COCO conversion pipeline:
- Polygon simplification with Douglas-Peucker (ε = 0.01 × perimeter)
- Derived attributes computation (bbox, area)
- Boundary validation and pixel alignment
- Instance segmentation format compliance
- Detectron2 compatibility assurance

Author: Lu Jingzhi
Date: 2024
"""

import json
import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import logging
from datetime import datetime
from dataclasses import dataclass
import base64
from PIL import Image
import warnings
warnings.filterwarnings('ignore')


@dataclass
class COCOAnnotation:
    """COCO annotation data structure"""
    id: int
    image_id: int
    category_id: int
    segmentation: List[List[float]]
    area: float
    bbox: List[float]  # [x, y, width, height]
    iscrowd: int = 0


@dataclass
class COCOImage:
    """COCO image data structure"""
    id: int
    width: int
    height: int
    file_name: str
    date_captured: str = ""


@dataclass
class COCOCategory:
    """COCO category data structure"""
    id: int
    name: str
    supercategory: str = ""


class COCOFormatConverter:
    """
    Professional COCO format converter for caddisfly larvae detection
    Ensures Detectron2 compatibility and optimal instance segmentation format
    """
    
    def __init__(self, douglas_peucker_tolerance: float = 0.01):
        """
        Initialize COCO format converter
        
        Args:
            douglas_peucker_tolerance: Tolerance factor for polygon simplification
        """
        self.douglas_peucker_tolerance = douglas_peucker_tolerance
        
        # Default category mapping for caddisfly detection
        self.default_categories = {
            'fca': {'id': 1, 'name': 'frontoclypeal_apotome', 'supercategory': 'head_structure'},
            'anterior_margin': {'id': 2, 'name': 'anterior_margin', 'supercategory': 'measurement_landmark'},
            'frontoclypeal_apotome': {'id': 1, 'name': 'frontoclypeal_apotome', 'supercategory': 'head_structure'},
            'am': {'id': 2, 'name': 'anterior_margin', 'supercategory': 'measurement_landmark'}
        }
        
        # Conversion statistics
        self.conversion_stats = {
            'total_images': 0,
            'total_annotations': 0,
            'simplified_polygons': 0,
            'invalid_polygons': 0,
            'bbox_corrections': 0
        }
        
        # Professional color scheme for visualization
        self.colors = {
            'fca': '#2E7D32',           # Dark green
            'anterior_margin': '#1565C0', # Dark blue
            'valid': '#38A169',         # Green
            'invalid': '#E53E3E',       # Red
            'simplified': '#F57C00'     # Orange
        }
        
        # Setup logging
        self._setup_logging()
        
        # COCO dataset structure
        self.coco_dataset = {
            'info': {},
            'licenses': [],
            'images': [],
            'annotations': [],
            'categories': []
        }
        
        # ID counters
        self.image_id_counter = 1
        self.annotation_id_counter = 1
    
    def _setup_logging(self):
        """Setup comprehensive logging system"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("COCO format converter initialized")
    
    def create_coco_info(self, description: str = "Caddisfly Larvae Detection Dataset",
                        version: str = "1.0", 
                        contributor: str = "Lu Jingzhi") -> Dict[str, Any]:
        """
        Create COCO dataset info section
        
        Args:
            description: Dataset description
            version: Dataset version
            contributor: Dataset contributor
            
        Returns:
            COCO info dictionary
        """
        return {
            'description': description,
            'url': 'https://github.com/anthropics/caddisfly-detection',
            'version': version,
            'year': datetime.now().year,
            'contributor': contributor,
            'date_created': datetime.now().isoformat()
        }
    
    def create_categories(self, custom_categories: Dict[str, Dict] = None) -> List[COCOCategory]:
        """
        Create COCO categories for caddisfly detection
        
        Args:
            custom_categories: Optional custom category mapping
            
        Returns:
            List of COCO category objects
        """
        categories_dict = custom_categories or self.default_categories
        
        categories = []
        for label, cat_info in categories_dict.items():
            category = COCOCategory(
                id=cat_info['id'],
                name=cat_info['name'],
                supercategory=cat_info.get('supercategory', '')
            )
            categories.append(category)
        
        # Remove duplicates based on ID
        unique_categories = {}
        for cat in categories:
            if cat.id not in unique_categories:
                unique_categories[cat.id] = cat
        
        return list(unique_categories.values())
    
    def apply_douglas_peucker_simplification(self, polygon: np.ndarray) -> np.ndarray:
        """
        Apply Douglas-Peucker polygon simplification
        
        Args:
            polygon: Original polygon vertices [N, 2]
            
        Returns:
            Simplified polygon vertices
        """
        if len(polygon) < 3:
            return polygon
        
        # Calculate perimeter for tolerance
        perimeter = cv2.arcLength(polygon.astype(np.float32), True)
        epsilon = self.douglas_peucker_tolerance * perimeter
        
        # Apply Douglas-Peucker algorithm
        simplified = cv2.approxPolyDP(polygon.astype(np.float32), epsilon, True)
        
        # Ensure minimum vertex count
        if len(simplified) < 3:
            self.logger.warning("Simplification resulted in invalid polygon, keeping original")
            return polygon
        
        # Reshape to [N, 2]
        simplified = simplified.reshape(-1, 2)
        
        # Update statistics
        if len(simplified) < len(polygon):
            self.conversion_stats['simplified_polygons'] += 1
            self.logger.debug(f"Simplified polygon: {len(polygon)} → {len(simplified)} vertices")
        
        return simplified
    
    def validate_and_correct_bbox(self, polygon: np.ndarray, 
                                 image_width: int, image_height: int) -> Tuple[List[float], bool]:
        """
        Calculate and validate bounding box from polygon
        
        Args:
            polygon: Polygon vertices [N, 2]
            image_width: Image width
            image_height: Image height
            
        Returns:
            Tuple of (bbox [x, y, width, height], was_corrected)
        """
        # Calculate bounding box
        x_coords = polygon[:, 0]
        y_coords = polygon[:, 1]
        
        x_min = float(np.min(x_coords))
        y_min = float(np.min(y_coords))
        x_max = float(np.max(x_coords))
        y_max = float(np.max(y_coords))
        
        # Check and correct bounds
        was_corrected = False
        
        if x_min < 0:
            x_min = 0
            was_corrected = True
        if y_min < 0:
            y_min = 0
            was_corrected = True
        if x_max >= image_width:
            x_max = image_width - 1
            was_corrected = True
        if y_max >= image_height:
            y_max = image_height - 1
            was_corrected = True
        
        # Calculate width and height
        width = x_max - x_min
        height = y_max - y_min
        
        if was_corrected:
            self.conversion_stats['bbox_corrections'] += 1
            self.logger.debug(f"Corrected bbox bounds for image {image_width}x{image_height}")
        
        return [x_min, y_min, width, height], was_corrected
    
    def polygon_to_coco_segmentation(self, polygon: np.ndarray) -> List[List[float]]:
        """
        Convert polygon to COCO segmentation format
        
        Args:
            polygon: Polygon vertices [N, 2]
            
        Returns:
            COCO segmentation format (list of flattened coordinates)
        """
        # Apply Douglas-Peucker simplification
        simplified_polygon = self.apply_douglas_peucker_simplification(polygon)
        
        # Flatten coordinates [x1, y1, x2, y2, ...]
        flattened = simplified_polygon.flatten().tolist()
        
        # COCO format expects list of coordinate lists (for multiple parts)
        return [flattened]
    
    def calculate_polygon_area(self, polygon: np.ndarray) -> float:
        """
        Calculate polygon area using OpenCV
        
        Args:
            polygon: Polygon vertices [N, 2]
            
        Returns:
            Polygon area in pixels
        """
        if len(polygon) < 3:
            return 0.0
        
        area = cv2.contourArea(polygon.astype(np.float32))
        return float(area)
    
    def process_labelme_annotation(self, labelme_annotation: Dict[str, Any], 
                                 image_dir: str = None) -> Tuple[COCOImage, List[COCOAnnotation]]:
        """
        Convert single Labelme annotation to COCO format
        
        Args:
            labelme_annotation: Labelme annotation dictionary
            image_dir: Optional image directory override
            
        Returns:
            Tuple of (COCO image, list of COCO annotations)
        """
        # Extract image information
        image_path = labelme_annotation['imagePath']
        if image_dir:
            image_path = os.path.join(image_dir, os.path.basename(image_path))
        
        # Get image dimensions
        if labelme_annotation.get('imageData'):
            # Decode base64 image data
            image_data = base64.b64decode(labelme_annotation['imageData'])
            image = Image.open(io.BytesIO(image_data))
            width, height = image.size
        else:
            # Try to load image file
            if os.path.exists(image_path):
                image = cv2.imread(image_path)
                if image is not None:
                    height, width = image.shape[:2]
                else:
                    # Default to common microscope resolution
                    width, height = 5184, 3456
                    self.logger.warning(f"Could not load image {image_path}, using default size")
            else:
                # Default to common microscope resolution
                width, height = 5184, 3456
                self.logger.warning(f"Image not found {image_path}, using default size")
        
        # Create COCO image
        coco_image = COCOImage(
            id=self.image_id_counter,
            width=width,
            height=height,
            file_name=os.path.basename(image_path),
            date_captured=datetime.now().isoformat()
        )
        
        # Process shapes to annotations
        coco_annotations = []
        
        for shape in labelme_annotation.get('shapes', []):
            if shape.get('shape_type') != 'polygon':
                continue
            
            # Get label and map to category
            label = shape.get('label', '').lower()
            category_id = self._get_category_id(label)
            
            if category_id is None:
                self.logger.warning(f"Unknown label: {label}, skipping annotation")
                continue
            
            # Extract and validate polygon points
            points = np.array(shape.get('points', []), dtype=np.float32)
            
            if len(points) < 3:
                self.logger.warning("Invalid polygon with < 3 points, skipping")
                self.conversion_stats['invalid_polygons'] += 1
                continue
            
            # Validate polygon bounds
            if not self._validate_polygon_bounds(points, width, height):
                self.logger.warning("Polygon out of image bounds, skipping")
                self.conversion_stats['invalid_polygons'] += 1
                continue
            
            # Convert to COCO segmentation
            segmentation = self.polygon_to_coco_segmentation(points)
            
            # Calculate area
            area = self.calculate_polygon_area(points)
            
            # Calculate and validate bbox
            bbox, was_corrected = self.validate_and_correct_bbox(points, width, height)
            
            # Create COCO annotation
            coco_annotation = COCOAnnotation(
                id=self.annotation_id_counter,
                image_id=self.image_id_counter,
                category_id=category_id,
                segmentation=segmentation,
                area=area,
                bbox=bbox,
                iscrowd=0
            )
            
            coco_annotations.append(coco_annotation)
            self.annotation_id_counter += 1
            self.conversion_stats['total_annotations'] += 1
        
        self.image_id_counter += 1
        self.conversion_stats['total_images'] += 1
        
        return coco_image, coco_annotations
    
    def _get_category_id(self, label: str) -> Optional[int]:
        """
        Map label string to category ID
        
        Args:
            label: Label string
            
        Returns:
            Category ID or None if unknown
        """
        label_lower = label.lower()
        
        # Direct mapping
        if label_lower in self.default_categories:
            return self.default_categories[label_lower]['id']
        
        # Fuzzy matching
        if 'fca' in label_lower or 'frontoclypeal' in label_lower or 'apotome' in label_lower:
            return self.default_categories['fca']['id']
        
        if 'anterior' in label_lower or 'margin' in label_lower or 'am' in label_lower:
            return self.default_categories['anterior_margin']['id']
        
        return None
    
    def _validate_polygon_bounds(self, polygon: np.ndarray, 
                               image_width: int, image_height: int) -> bool:
        """
        Validate polygon is within image bounds
        
        Args:
            polygon: Polygon vertices [N, 2]
            image_width: Image width
            image_height: Image height
            
        Returns:
            True if polygon is valid
        """
        x_coords = polygon[:, 0]
        y_coords = polygon[:, 1]
        
        # Check bounds with small tolerance
        tolerance = 1.0
        
        if np.any(x_coords < -tolerance) or np.any(x_coords > image_width + tolerance):
            return False
        
        if np.any(y_coords < -tolerance) or np.any(y_coords > image_height + tolerance):
            return False
        
        return True
    
    def convert_labelme_dataset(self, labelme_dir: str, 
                              image_dir: str = None,
                              output_path: str = None) -> Dict[str, Any]:
        """
        Convert complete Labelme dataset to COCO format
        
        Args:
            labelme_dir: Directory containing Labelme JSON files
            image_dir: Optional image directory
            output_path: Optional output path for COCO JSON
            
        Returns:
            Complete COCO dataset dictionary
        """
        self.logger.info(f"Converting Labelme dataset from: {labelme_dir}")
        
        # Initialize COCO dataset
        self.coco_dataset = {
            'info': self.create_coco_info(),
            'licenses': [
                {
                    'id': 1,
                    'name': 'Academic Use Only',
                    'url': 'https://example.com/license'
                }
            ],
            'images': [],
            'annotations': [],
            'categories': []
        }
        
        # Create categories
        categories = self.create_categories()
        self.coco_dataset['categories'] = [
            {
                'id': cat.id,
                'name': cat.name,
                'supercategory': cat.supercategory
            }
            for cat in categories
        ]
        
        # Process Labelme files
        labelme_files = list(Path(labelme_dir).glob('*.json'))
        
        if not labelme_files:
            self.logger.warning(f"No JSON files found in {labelme_dir}")
            return self.coco_dataset
        
        self.logger.info(f"Found {len(labelme_files)} Labelme annotation files")
        
        for labelme_file in labelme_files:
            try:
                # Load Labelme annotation
                with open(labelme_file, 'r', encoding='utf-8') as f:
                    labelme_annotation = json.load(f)
                
                # Convert to COCO format
                coco_image, coco_annotations = self.process_labelme_annotation(
                    labelme_annotation, image_dir
                )
                
                # Add to dataset
                self.coco_dataset['images'].append({
                    'id': coco_image.id,
                    'width': coco_image.width,
                    'height': coco_image.height,
                    'file_name': coco_image.file_name,
                    'date_captured': coco_image.date_captured
                })
                
                for coco_annotation in coco_annotations:
                    self.coco_dataset['annotations'].append({
                        'id': coco_annotation.id,
                        'image_id': coco_annotation.image_id,
                        'category_id': coco_annotation.category_id,
                        'segmentation': coco_annotation.segmentation,
                        'area': coco_annotation.area,
                        'bbox': coco_annotation.bbox,
                        'iscrowd': coco_annotation.iscrowd
                    })
                
            except Exception as e:
                self.logger.error(f"Error processing {labelme_file}: {e}")
                continue
        
        # Log conversion statistics
        self.logger.info("Conversion completed:")
        self.logger.info(f"  Images: {self.conversion_stats['total_images']}")
        self.logger.info(f"  Annotations: {self.conversion_stats['total_annotations']}")
        self.logger.info(f"  Simplified polygons: {self.conversion_stats['simplified_polygons']}")
        self.logger.info(f"  Invalid polygons: {self.conversion_stats['invalid_polygons']}")
        self.logger.info(f"  Bbox corrections: {self.conversion_stats['bbox_corrections']}")
        
        # Save COCO dataset if output path provided
        if output_path:
            self.save_coco_dataset(output_path)
        
        return self.coco_dataset
    
    def save_coco_dataset(self, output_path: str):
        """
        Save COCO dataset to JSON file
        
        Args:
            output_path: Output file path
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.coco_dataset, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"COCO dataset saved to: {output_path}")
    
    def validate_coco_dataset(self) -> Dict[str, Any]:
        """
        Validate COCO dataset format and integrity
        
        Returns:
            Validation report
        """
        validation_report = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        # Check required fields
        required_sections = ['info', 'images', 'annotations', 'categories']
        for section in required_sections:
            if section not in self.coco_dataset:
                validation_report['errors'].append(f"Missing required section: {section}")
                validation_report['valid'] = False
        
        # Validate images
        image_ids = set()
        for image in self.coco_dataset.get('images', []):
            if 'id' not in image:
                validation_report['errors'].append("Image missing ID")
                validation_report['valid'] = False
            else:
                if image['id'] in image_ids:
                    validation_report['errors'].append(f"Duplicate image ID: {image['id']}")
                    validation_report['valid'] = False
                image_ids.add(image['id'])
        
        # Validate annotations
        annotation_ids = set()
        for annotation in self.coco_dataset.get('annotations', []):
            # Check required fields
            required_fields = ['id', 'image_id', 'category_id', 'segmentation', 'area', 'bbox']
            for field in required_fields:
                if field not in annotation:
                    validation_report['errors'].append(f"Annotation missing field: {field}")
                    validation_report['valid'] = False
            
            # Check ID uniqueness
            if 'id' in annotation:
                if annotation['id'] in annotation_ids:
                    validation_report['errors'].append(f"Duplicate annotation ID: {annotation['id']}")
                    validation_report['valid'] = False
                annotation_ids.add(annotation['id'])
            
            # Check image_id references
            if 'image_id' in annotation and annotation['image_id'] not in image_ids:
                validation_report['errors'].append(f"Annotation references non-existent image: {annotation['image_id']}")
                validation_report['valid'] = False
        
        # Calculate statistics
        validation_report['statistics'] = {
            'total_images': len(self.coco_dataset.get('images', [])),
            'total_annotations': len(self.coco_dataset.get('annotations', [])),
            'total_categories': len(self.coco_dataset.get('categories', [])),
            'annotations_per_image': len(self.coco_dataset.get('annotations', [])) / max(1, len(self.coco_dataset.get('images', [])))
        }
        
        return validation_report


def main():
    """
    Demonstration of COCO format conversion
    """
    print("="*60)
    print("COCO Format Converter")
    print("="*60)
    
    # Initialize converter
    converter = COCOFormatConverter(douglas_peucker_tolerance=0.01)
    
    print("🔄 Conversion Features:")
    print("   ├── Labelme JSON to COCO JSON conversion")
    print("   ├── Douglas-Peucker polygon simplification")
    print("   ├── Automatic bbox and area calculation")
    print("   ├── Boundary validation and correction")
    print("   ├── Detectron2 compatibility assurance")
    print("   └── Comprehensive validation reporting")
    
    print(f"\n📋 COCO Format Compliance:")
    print(f"   ├── Instance segmentation format")
    print(f"   ├── Polygon coordinate flattening")
    print(f"   ├── Category mapping system")
    print(f"   ├── Image metadata preservation")
    print(f"   └── Annotation ID management")
    
    print(f"\n🎯 Default Categories:")
    for label, cat_info in converter.default_categories.items():
        print(f"   ├── {label} → {cat_info['name']} (ID: {cat_info['id']})")
    
    print("\n✅ COCO format converter demonstration complete!")


if __name__ == "__main__":
    main()