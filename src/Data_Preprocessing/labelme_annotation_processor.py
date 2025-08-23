#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Labelme Annotation Processor for Caddisfly Larvae Detection
Multi-round polygon annotation processing and quality control

Handles complex annotation workflows:
- Multi-round fine polygon annotations for FCA and AM pairs
- Minimum area threshold filtering (100 pixels)
- Cross-review harmonization and boundary decisions
- Overlapping specimen prioritization (most complete/clearest)
- Difficult case flagging and adjudication tracking

Author: Lu Jingzhi
Date: 2024
"""

import json
import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import logging
from dataclasses import dataclass
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


@dataclass
class AnnotationMetadata:
    """Metadata for annotation quality control"""
    annotation_id: str
    image_path: str
    annotator: str
    review_status: str  # 'initial', 'reviewed', 'adjudicated'
    difficulty_flags: List[str]  # ['fragmented', 'low_contrast', 'overlapping']
    area_pixels: float
    perimeter_pixels: float
    creation_time: datetime
    review_time: Optional[datetime] = None
    adjudication_notes: str = ""


class LabelmeAnnotationProcessor:
    """
    Professional Labelme annotation processor for caddisfly larvae detection
    Implements multi-round quality control and cross-review workflows
    """
    
    def __init__(self, minimum_area_threshold: int = 100):
        """
        Initialize annotation processor
        
        Args:
            minimum_area_threshold: Minimum area in pixels for valid annotations
        """
        self.minimum_area_threshold = minimum_area_threshold
        
        # Quality control settings
        self.valid_classes = ['fca', 'anterior_margin', 'frontoclypeal_apotome']
        self.difficulty_flags = [
            'fragmented_target', 'low_contrast', 'overlapping_specimens',
            'unclear_boundary', 'partial_occlusion', 'preservation_artifact'
        ]
        
        # Processing statistics
        self.processing_stats = {
            'total_annotations': 0,
            'filtered_by_area': 0,
            'flagged_difficult': 0,
            'cross_reviewed': 0,
            'adjudicated': 0
        }
        
        # Professional color scheme
        self.colors = {
            'fca': '#2E7D32',           # Dark green
            'anterior_margin': '#1565C0', # Dark blue
            'valid': '#38A169',         # Green
            'filtered': '#E53E3E',      # Red
            'flagged': '#F57C00'        # Orange
        }
        
        # Setup logging
        self._setup_logging()
        
        # Storage for processed annotations
        self.annotations_metadata = []
        self.quality_control_log = []
    
    def _setup_logging(self):
        """Setup comprehensive logging system"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("Labelme annotation processor initialized")
    
    def load_labelme_annotation(self, annotation_path: str) -> Dict[str, Any]:
        """
        Load and validate Labelme annotation file
        
        Args:
            annotation_path: Path to Labelme JSON annotation file
            
        Returns:
            Parsed annotation dictionary
        """
        try:
            with open(annotation_path, 'r', encoding='utf-8') as f:
                annotation = json.load(f)
            
            # Validate required fields
            required_fields = ['imagePath', 'imageData', 'shapes']
            for field in required_fields:
                if field not in annotation:
                    raise ValueError(f"Missing required field: {field}")
            
            self.logger.info(f"Loaded annotation: {annotation_path}")
            return annotation
            
        except Exception as e:
            self.logger.error(f"Failed to load annotation {annotation_path}: {e}")
            raise
    
    def validate_polygon_annotation(self, shape: Dict[str, Any], 
                                  image_shape: Tuple[int, int]) -> Dict[str, Any]:
        """
        Validate and process polygon annotation
        
        Args:
            shape: Labelme shape dictionary
            image_shape: Image dimensions (height, width)
            
        Returns:
            Validation results and processed polygon
        """
        validation_result = {
            'valid': False,
            'area': 0,
            'perimeter': 0,
            'issues': [],
            'processed_points': []
        }
        
        # Check shape type
        if shape.get('shape_type') != 'polygon':
            validation_result['issues'].append('Not a polygon annotation')
            return validation_result
        
        # Extract and validate points
        points = shape.get('points', [])
        if len(points) < 3:
            validation_result['issues'].append('Insufficient polygon vertices')
            return validation_result
        
        # Convert to numpy array
        polygon_points = np.array(points, dtype=np.float32)
        
        # Validate bounds
        height, width = image_shape
        if (polygon_points[:, 0] < 0).any() or (polygon_points[:, 0] >= width).any():
            validation_result['issues'].append('X coordinates out of bounds')
        
        if (polygon_points[:, 1] < 0).any() or (polygon_points[:, 1] >= height).any():
            validation_result['issues'].append('Y coordinates out of bounds')
        
        # Calculate area and perimeter
        area = cv2.contourArea(polygon_points)
        perimeter = cv2.arcLength(polygon_points, True)
        
        validation_result['area'] = area
        validation_result['perimeter'] = perimeter
        validation_result['processed_points'] = polygon_points.tolist()
        
        # Check minimum area threshold
        if area < self.minimum_area_threshold:
            validation_result['issues'].append(f'Area {area:.1f} below threshold {self.minimum_area_threshold}')
        
        # Mark as valid if no critical issues
        if not validation_result['issues']:
            validation_result['valid'] = True
        
        return validation_result
    
    def apply_douglas_peucker_simplification(self, polygon_points: np.ndarray, 
                                           epsilon_factor: float = 0.01) -> np.ndarray:
        """
        Apply Douglas-Peucker polygon simplification
        
        Args:
            polygon_points: Original polygon vertices
            epsilon_factor: Simplification tolerance as fraction of perimeter
            
        Returns:
            Simplified polygon vertices
        """
        # Calculate epsilon based on perimeter
        perimeter = cv2.arcLength(polygon_points, True)
        epsilon = epsilon_factor * perimeter
        
        # Apply Douglas-Peucker simplification
        simplified = cv2.approxPolyDP(polygon_points, epsilon, True)
        
        # Ensure minimum vertex count
        if len(simplified) < 3:
            self.logger.warning("Simplification resulted in invalid polygon, keeping original")
            return polygon_points
        
        return simplified.reshape(-1, 2)
    
    def process_annotation_file(self, annotation_path: str, 
                              image_path: str = None,
                              annotator: str = "unknown") -> Dict[str, Any]:
        """
        Process complete Labelme annotation file
        
        Args:
            annotation_path: Path to Labelme JSON file
            image_path: Optional image path override
            annotator: Annotator identifier
            
        Returns:
            Processing results
        """
        # Load annotation
        annotation = self.load_labelme_annotation(annotation_path)
        
        # Determine image path
        if image_path is None:
            image_path = annotation['imagePath']
            if not os.path.isabs(image_path):
                # Make path relative to annotation file
                image_path = os.path.join(os.path.dirname(annotation_path), image_path)
        
        # Load image to get dimensions
        if os.path.exists(image_path):
            image = cv2.imread(image_path)
            if image is not None:
                image_shape = image.shape[:2]  # (height, width)
            else:
                self.logger.warning(f"Could not load image: {image_path}")
                image_shape = (5184, 3456)  # Default microscope image size
        else:
            self.logger.warning(f"Image not found: {image_path}")
            image_shape = (5184, 3456)  # Default microscope image size
        
        processing_results = {
            'annotation_path': annotation_path,
            'image_path': image_path,
            'image_shape': image_shape,
            'processed_shapes': [],
            'filtered_shapes': [],
            'statistics': {
                'total_shapes': len(annotation['shapes']),
                'valid_shapes': 0,
                'filtered_by_area': 0,
                'difficulty_flags': 0
            }
        }
        
        # Process each shape
        for i, shape in enumerate(annotation['shapes']):
            shape_id = f"{os.path.basename(annotation_path)}_{i}"
            
            # Validate polygon
            validation = self.validate_polygon_annotation(shape, image_shape)
            
            if validation['valid']:
                # Apply Douglas-Peucker simplification
                simplified_points = self.apply_douglas_peucker_simplification(
                    np.array(validation['processed_points'])
                )
                
                # Create processed shape
                processed_shape = {
                    'shape_id': shape_id,
                    'label': shape.get('label', 'unknown'),
                    'original_points': validation['processed_points'],
                    'simplified_points': simplified_points.tolist(),
                    'area': validation['area'],
                    'perimeter': validation['perimeter'],
                    'flags': shape.get('flags', {}),
                    'difficulty_assessment': self._assess_difficulty(shape, validation)
                }
                
                processing_results['processed_shapes'].append(processed_shape)
                processing_results['statistics']['valid_shapes'] += 1
                
                # Create metadata entry
                metadata = AnnotationMetadata(
                    annotation_id=shape_id,
                    image_path=image_path,
                    annotator=annotator,
                    review_status='initial',
                    difficulty_flags=processed_shape['difficulty_assessment'],
                    area_pixels=validation['area'],
                    perimeter_pixels=validation['perimeter'],
                    creation_time=datetime.now()
                )
                
                self.annotations_metadata.append(metadata)
                
                if processed_shape['difficulty_assessment']:
                    processing_results['statistics']['difficulty_flags'] += 1
                
            else:
                # Store filtered shape for analysis
                filtered_shape = {
                    'shape_id': shape_id,
                    'label': shape.get('label', 'unknown'),
                    'issues': validation['issues'],
                    'area': validation['area']
                }
                
                processing_results['filtered_shapes'].append(filtered_shape)
                
                if 'Area' in str(validation['issues']):
                    processing_results['statistics']['filtered_by_area'] += 1
        
        # Update global statistics
        self.processing_stats['total_annotations'] += processing_results['statistics']['total_shapes']
        self.processing_stats['filtered_by_area'] += processing_results['statistics']['filtered_by_area']
        self.processing_stats['flagged_difficult'] += processing_results['statistics']['difficulty_flags']
        
        self.logger.info(f"Processed {annotation_path}: "
                        f"{processing_results['statistics']['valid_shapes']} valid, "
                        f"{len(processing_results['filtered_shapes'])} filtered")
        
        return processing_results
    
    def _assess_difficulty(self, shape: Dict[str, Any], 
                          validation: Dict[str, Any]) -> List[str]:
        """
        Assess annotation difficulty and assign flags
        
        Args:
            shape: Original shape dictionary
            validation: Validation results
            
        Returns:
            List of difficulty flags
        """
        flags = []
        
        # Check for user-defined flags
        user_flags = shape.get('flags', {})
        for flag_name in self.difficulty_flags:
            if user_flags.get(flag_name, False):
                flags.append(flag_name)
        
        # Automatic difficulty assessment
        area = validation['area']
        perimeter = validation['perimeter']
        
        # Very small structures (likely AM)
        if area < 500:  # Smaller than typical threshold
            flags.append('small_structure')
        
        # High perimeter-to-area ratio (complex boundary)
        if area > 0:
            complexity_ratio = (perimeter ** 2) / area
            if complexity_ratio > 100:  # Highly irregular shape
                flags.append('complex_boundary')
        
        # Check label for known difficult cases
        label = shape.get('label', '').lower()
        if 'anterior' in label or 'margin' in label:
            flags.append('am_structure')  # AM structures are inherently difficult
        
        return list(set(flags))  # Remove duplicates
    
    def prioritize_overlapping_specimens(self, processing_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Handle overlapping specimens by prioritizing most complete/clearest
        
        Args:
            processing_results: List of processing results from multiple annotations
            
        Returns:
            Prioritized annotations with overlap resolution
        """
        # Group annotations by image
        image_groups = {}
        for result in processing_results:
            image_path = result['image_path']
            if image_path not in image_groups:
                image_groups[image_path] = []
            image_groups[image_path].append(result)
        
        prioritized_results = []
        
        for image_path, results in image_groups.items():
            if len(results) == 1:
                # No overlap, keep as is
                prioritized_results.extend(results)
                continue
            
            # Handle overlapping annotations
            self.logger.info(f"Resolving {len(results)} overlapping annotations for {image_path}")
            
            # Score each annotation based on quality metrics
            scored_results = []
            for result in results:
                score = self._calculate_annotation_quality_score(result)
                scored_results.append((score, result))
            
            # Sort by score (highest first)
            scored_results.sort(key=lambda x: x[0], reverse=True)
            
            # Keep the best annotation, flag others
            best_result = scored_results[0][1]
            prioritized_results.append(best_result)
            
            # Log prioritization decision
            self.quality_control_log.append({
                'action': 'overlap_resolution',
                'image_path': image_path,
                'selected_annotation': best_result['annotation_path'],
                'rejected_annotations': [r[1]['annotation_path'] for r in scored_results[1:]],
                'selection_score': scored_results[0][0],
                'timestamp': datetime.now()
            })
        
        return prioritized_results
    
    def _calculate_annotation_quality_score(self, processing_result: Dict[str, Any]) -> float:
        """
        Calculate quality score for annotation prioritization
        
        Args:
            processing_result: Processing result dictionary
            
        Returns:
            Quality score (higher is better)
        """
        score = 0.0
        
        # Base score from number of valid shapes
        valid_shapes = len(processing_result['processed_shapes'])
        score += valid_shapes * 10
        
        # Penalty for filtered shapes
        filtered_shapes = len(processing_result['filtered_shapes'])
        score -= filtered_shapes * 5
        
        # Bonus for larger total area (more complete specimen)
        total_area = sum(shape['area'] for shape in processing_result['processed_shapes'])
        score += np.log10(total_area + 1) * 2
        
        # Penalty for difficulty flags
        total_flags = sum(len(shape['difficulty_assessment']) 
                         for shape in processing_result['processed_shapes'])
        score -= total_flags * 2
        
        # Bonus for having both FCA and AM annotations
        labels = [shape['label'].lower() for shape in processing_result['processed_shapes']]
        has_fca = any('fca' in label or 'frontoclypeal' in label for label in labels)
        has_am = any('anterior' in label or 'margin' in label for label in labels)
        if has_fca and has_am:
            score += 20  # Significant bonus for complete annotation
        
        return score
    
    def generate_cross_review_report(self, processing_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate cross-review report for quality harmonization
        
        Args:
            processing_results: List of processing results
            
        Returns:
            Cross-review analysis report
        """
        report = {
            'review_timestamp': datetime.now(),
            'total_annotations': len(processing_results),
            'difficulty_distribution': {},
            'quality_metrics': {},
            'recommendations': []
        }
        
        # Analyze difficulty distribution
        all_flags = []
        for result in processing_results:
            for shape in result['processed_shapes']:
                all_flags.extend(shape['difficulty_assessment'])
        
        from collections import Counter
        flag_counts = Counter(all_flags)
        report['difficulty_distribution'] = dict(flag_counts)
        
        # Calculate quality metrics
        total_shapes = sum(len(r['processed_shapes']) for r in processing_results)
        total_filtered = sum(len(r['filtered_shapes']) for r in processing_results)
        
        report['quality_metrics'] = {
            'total_shapes_processed': total_shapes,
            'total_shapes_filtered': total_filtered,
            'retention_rate': total_shapes / (total_shapes + total_filtered) if (total_shapes + total_filtered) > 0 else 0,
            'average_area': np.mean([s['area'] for r in processing_results for s in r['processed_shapes']]),
            'area_std': np.std([s['area'] for r in processing_results for s in r['processed_shapes']])
        }
        
        # Generate recommendations
        recommendations = []
        
        if flag_counts.get('low_contrast', 0) > total_shapes * 0.2:
            recommendations.append("High prevalence of low-contrast annotations - consider imaging parameter review")
        
        if flag_counts.get('fragmented_target', 0) > total_shapes * 0.15:
            recommendations.append("Many fragmented targets - review preservation quality and specimen selection")
        
        if report['quality_metrics']['retention_rate'] < 0.8:
            recommendations.append(f"Low retention rate ({report['quality_metrics']['retention_rate']:.2%}) - review annotation guidelines")
        
        report['recommendations'] = recommendations
        
        return report
    
    def export_processing_summary(self, output_path: str):
        """
        Export comprehensive processing summary
        
        Args:
            output_path: Path to save summary JSON
        """
        summary = {
            'processing_timestamp': datetime.now().isoformat(),
            'processor_config': {
                'minimum_area_threshold': self.minimum_area_threshold,
                'valid_classes': self.valid_classes,
                'difficulty_flags': self.difficulty_flags
            },
            'processing_statistics': self.processing_stats,
            'annotations_metadata': [
                {
                    'annotation_id': m.annotation_id,
                    'image_path': m.image_path,
                    'annotator': m.annotator,
                    'review_status': m.review_status,
                    'difficulty_flags': m.difficulty_flags,
                    'area_pixels': m.area_pixels,
                    'creation_time': m.creation_time.isoformat(),
                    'adjudication_notes': m.adjudication_notes
                }
                for m in self.annotations_metadata
            ],
            'quality_control_log': [
                {
                    **log_entry,
                    'timestamp': log_entry['timestamp'].isoformat()
                }
                for log_entry in self.quality_control_log
            ]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Processing summary exported to: {output_path}")


def main():
    """
    Demonstration of Labelme annotation processing
    """
    print("="*60)
    print("Labelme Annotation Processor")
    print("="*60)
    
    # Initialize processor
    processor = LabelmeAnnotationProcessor(minimum_area_threshold=100)
    
    print("🔧 Processing Features:")
    print("   ├── Multi-round polygon annotation processing")
    print("   ├── Minimum area threshold filtering (100 pixels)")
    print("   ├── Douglas-Peucker simplification (ε=0.01×perimeter)")
    print("   ├── Cross-review harmonization")
    print("   ├── Overlapping specimen prioritization")
    print("   └── Difficulty assessment and flagging")
    
    print(f"\n📋 Quality Control:")
    print(f"   ├── Boundary validation")
    print(f"   ├── Area threshold enforcement")
    print(f"   ├── Difficulty flag assessment")
    print(f"   ├── Annotation prioritization")
    print(f"   └── Cross-review reporting")
    
    print(f"\n📊 Supported Difficulty Flags:")
    for flag in processor.difficulty_flags:
        print(f"   ├── {flag}")
    
    print("\n✅ Labelme annotation processor demonstration complete!")


if __name__ == "__main__":
    main()