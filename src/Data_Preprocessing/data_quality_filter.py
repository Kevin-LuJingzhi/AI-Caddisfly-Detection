#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Quality Control Filter for Caddisfly Detection
Four-stage quality filtering pipeline for microscope slide images

Based on the filtering workflow described in the thesis:
1. Severe overlaps of non-plate structures
2. Extensively fragmented specimens  
3. Frames lacking identifiable plate-like structures
4. Heavy blur at edges or on target

Author: Lu Jingzhi
Date: 2024
Colab Path: /content/drive/MyDrive/d2_project716/
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import warnings
from skimage import filters, measure, morphology
from scipy import ndimage
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataQualityFilter:
    """
    Comprehensive data quality control system for caddisfly specimen images
    
    Implements four-stage filtering pipeline:
    Stage 1: Overlap detection and filtering
    Stage 2: Fragmentation assessment  
    Stage 3: Structure visibility validation
    Stage 4: Blur and focus quality control
    """
    
    def __init__(self, 
                 min_structure_area: int = 1000,
                 max_overlap_ratio: float = 0.3,
                 min_fragment_size: int = 500,
                 max_fragments: int = 5,
                 blur_threshold: float = 100.0,
                 edge_blur_margin: int = 50):
        """
        Initialize quality filter with configurable parameters
        
        Args:
            min_structure_area: Minimum area for identifiable structures (pixels)
            max_overlap_ratio: Maximum allowed overlap ratio (0-1)
            min_fragment_size: Minimum size for valid fragments (pixels)  
            max_fragments: Maximum number of allowed fragments
            blur_threshold: Laplacian variance threshold for blur detection
            edge_blur_margin: Margin from edges to check for blur (pixels)
        """
        self.min_structure_area = min_structure_area
        self.max_overlap_ratio = max_overlap_ratio
        self.min_fragment_size = min_fragment_size
        self.max_fragments = max_fragments
        self.blur_threshold = blur_threshold
        self.edge_blur_margin = edge_blur_margin
        
        self.filter_stats = {
            'stage1_overlap': {'passed': 0, 'failed': 0, 'reasons': []},
            'stage2_fragmentation': {'passed': 0, 'failed': 0, 'reasons': []},
            'stage3_structure': {'passed': 0, 'failed': 0, 'reasons': []}, 
            'stage4_blur': {'passed': 0, 'failed': 0, 'reasons': []}
        }
        
    def detect_overlaps(self, image: np.ndarray) -> Dict:
        """
        Stage 1: Detect severe overlaps of non-plate structures
        
        Args:
            image: Input microscope image
            
        Returns:
            overlap_metrics: Dictionary with overlap detection results
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply threshold to detect structures
        # Use Otsu's method for automatic thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if background is dark
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return {
                'passed': False,
                'reason': 'No structures detected',
                'overlap_ratio': 0.0,
                'num_structures': 0,
                'total_structure_area': 0
            }
        
        # Calculate structure areas
        structure_areas = [cv2.contourArea(cnt) for cnt in contours]
        valid_structures = [area for area in structure_areas if area > self.min_structure_area]
        
        if len(valid_structures) == 0:
            return {
                'passed': False,
                'reason': 'No structures above minimum area threshold',
                'overlap_ratio': 0.0,
                'num_structures': len(contours),
                'total_structure_area': sum(structure_areas)
            }
        
        # Calculate overlap using intersection analysis
        total_individual_area = sum(valid_structures)
        
        # Create masks for overlap detection
        mask_combined = np.zeros_like(binary)
        individual_masks = []
        
        for i, contour in enumerate(contours):
            if cv2.contourArea(contour) > self.min_structure_area:
                mask = np.zeros_like(binary)
                cv2.fillPoly(mask, [contour], 255)
                individual_masks.append(mask)
                mask_combined = cv2.bitwise_or(mask_combined, mask)
        
        combined_area = cv2.countNonZero(mask_combined)
        
        # Calculate overlap ratio
        if total_individual_area > 0:
            overlap_ratio = max(0, (total_individual_area - combined_area) / total_individual_area)
        else:
            overlap_ratio = 0.0
        
        # Determine if image passes overlap test
        passed = overlap_ratio <= self.max_overlap_ratio
        
        return {
            'passed': passed,
            'reason': f'Overlap ratio: {overlap_ratio:.3f}' if not passed else 'Acceptable overlap',
            'overlap_ratio': overlap_ratio,
            'num_structures': len(valid_structures),
            'total_structure_area': total_individual_area,
            'combined_area': combined_area
        }
    
    def assess_fragmentation(self, image: np.ndarray) -> Dict:
        """
        Stage 2: Assess specimen fragmentation
        
        Args:
            image: Input microscope image
            
        Returns:
            fragmentation_metrics: Dictionary with fragmentation assessment
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Enhanced edge detection for fragment identification
        # Use adaptive thresholding for better fragment detection
        adaptive_thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up fragments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # Find connected components (fragments)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cleaned, connectivity=8
        )
        
        # Filter fragments by size
        valid_fragments = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_fragment_size:
                valid_fragments.append({
                    'label': i,
                    'area': area,
                    'centroid': centroids[i],
                    'bbox': stats[i]
                })
        
        # Sort fragments by area (largest first)
        valid_fragments.sort(key=lambda x: x['area'], reverse=True)
        
        # Check if main specimen is excessively fragmented
        num_fragments = len(valid_fragments)
        
        # Calculate fragmentation ratio
        if num_fragments > 0:
            main_fragment_area = valid_fragments[0]['area']
            total_fragment_area = sum(frag['area'] for frag in valid_fragments)
            fragmentation_ratio = 1 - (main_fragment_area / total_fragment_area)
        else:
            fragmentation_ratio = 1.0
        
        # Determine if fragmentation is acceptable
        passed = num_fragments <= self.max_fragments and fragmentation_ratio < 0.7
        
        reason = 'Acceptable fragmentation'
        if num_fragments > self.max_fragments:
            reason = f'Too many fragments: {num_fragments} > {self.max_fragments}'
        elif fragmentation_ratio >= 0.7:
            reason = f'High fragmentation ratio: {fragmentation_ratio:.3f}'
        
        return {
            'passed': passed,
            'reason': reason,
            'num_fragments': num_fragments,
            'fragmentation_ratio': fragmentation_ratio,
            'largest_fragment_area': valid_fragments[0]['area'] if valid_fragments else 0,
            'total_fragment_area': sum(frag['area'] for frag in valid_fragments),
            'fragments': valid_fragments[:5]  # Store top 5 fragments
        }
    
    def validate_structure_visibility(self, image: np.ndarray) -> Dict:
        """
        Stage 3: Validate presence of identifiable plate-like structures
        
        Args:
            image: Input microscope image
            
        Returns:
            structure_metrics: Dictionary with structure visibility assessment
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Use multiple thresholding approaches to detect plate-like structures
        
        # Method 1: Otsu thresholding
        _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Method 2: Adaptive thresholding
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 10
        )
        
        # Combine thresholding results
        combined_thresh = cv2.bitwise_and(otsu_thresh, adaptive_thresh)
        
        # Morphological operations to identify plate-like structures
        # Use elongated kernel to detect plate-like shapes
        kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
        
        horizontal_structures = cv2.morphologyEx(combined_thresh, cv2.MORPH_CLOSE, kernel_horizontal)
        vertical_structures = cv2.morphologyEx(combined_thresh, cv2.MORPH_CLOSE, kernel_vertical)
        
        # Combine horizontal and vertical detections
        plate_structures = cv2.bitwise_or(horizontal_structures, vertical_structures)
        
        # Find contours of potential plate structures
        contours, _ = cv2.findContours(plate_structures, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Analyze contours for plate-like characteristics
        plate_candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_structure_area:
                continue
            
            # Calculate aspect ratio and extent
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / min(w, h)
            extent = area / (w * h)
            
            # Calculate solidity (convexity measure)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # Score plate-like characteristics
            plate_score = 0
            if 1.5 <= aspect_ratio <= 4.0:  # Reasonable aspect ratio for plates
                plate_score += 1
            if extent >= 0.4:  # Good filling of bounding box
                plate_score += 1  
            if solidity >= 0.7:  # Relatively convex structure
                plate_score += 1
            
            if plate_score >= 2:  # At least 2 out of 3 criteria
                plate_candidates.append({
                    'contour': contour,
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'extent': extent,
                    'solidity': solidity,
                    'score': plate_score,
                    'bbox': (x, y, w, h)
                })
        
        # Sort by score and area
        plate_candidates.sort(key=lambda x: (x['score'], x['area']), reverse=True)
        
        # Determine if sufficient plate-like structures are present
        num_plates = len(plate_candidates)
        total_plate_area = sum(plate['area'] for plate in plate_candidates)
        
        # Calculate coverage ratio
        image_area = gray.shape[0] * gray.shape[1]
        coverage_ratio = total_plate_area / image_area
        
        # Pass criteria: at least one good plate structure with reasonable coverage
        passed = num_plates >= 1 and coverage_ratio >= 0.01  # At least 1% coverage
        
        reason = 'Identifiable plate structures detected'
        if num_plates == 0:
            reason = 'No identifiable plate-like structures found'
        elif coverage_ratio < 0.01:
            reason = f'Insufficient structure coverage: {coverage_ratio:.4f}'
        
        return {
            'passed': passed,
            'reason': reason,
            'num_plate_structures': num_plates,
            'total_plate_area': total_plate_area,
            'coverage_ratio': coverage_ratio,
            'best_structures': plate_candidates[:3]  # Top 3 structures
        }
    
    def assess_blur_quality(self, image: np.ndarray) -> Dict:
        """
        Stage 4: Assess blur and focus quality
        
        Args:
            image: Input microscope image
            
        Returns:
            blur_metrics: Dictionary with blur assessment
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Method 1: Laplacian variance (global blur measure)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Method 2: Sobel gradient magnitude (edge sharpness)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel_mean = np.mean(sobel_magnitude)
        
        # Method 3: Focus measure using Tenengrad operator
        tenengrad = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)**2 + cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)**2
        tenengrad_score = np.mean(tenengrad)
        
        # Method 4: Edge blur assessment (check blur at image edges)
        h, w = gray.shape
        margin = self.edge_blur_margin
        
        # Extract edge regions
        top_edge = gray[:margin, :]
        bottom_edge = gray[-margin:, :]
        left_edge = gray[:, :margin]
        right_edge = gray[:, -margin:]
        
        # Calculate blur for each edge
        edge_blur_scores = []
        for edge in [top_edge, bottom_edge, left_edge, right_edge]:
            edge_laplacian = cv2.Laplacian(edge, cv2.CV_64F).var()
            edge_blur_scores.append(edge_laplacian)
        
        min_edge_blur = min(edge_blur_scores)
        mean_edge_blur = np.mean(edge_blur_scores)
        
        # Method 5: Local blur analysis (divide image into blocks)
        block_size = 64
        blur_map = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                block_blur = cv2.Laplacian(block, cv2.CV_64F).var()
                blur_map.append(block_blur)
        
        if blur_map:
            local_blur_std = np.std(blur_map)
            local_blur_min = np.min(blur_map)
        else:
            local_blur_std = 0
            local_blur_min = 0
        
        # Combine blur measures for overall assessment
        blur_scores = {
            'laplacian_variance': laplacian_var,
            'sobel_magnitude': sobel_mean,
            'tenengrad_score': tenengrad_score,
            'min_edge_blur': min_edge_blur,
            'mean_edge_blur': mean_edge_blur,
            'local_blur_std': local_blur_std,
            'local_blur_min': local_blur_min
        }
        
        # Determine if image passes blur quality test
        # Primary criterion: Laplacian variance
        global_blur_passed = laplacian_var >= self.blur_threshold
        
        # Secondary criteria: edge blur should not be excessively worse than center
        edge_blur_passed = min_edge_blur >= self.blur_threshold * 0.5
        
        # Tertiary criterion: local variation indicates focus consistency
        local_consistency = local_blur_std < laplacian_var * 2.0 if laplacian_var > 0 else True
        
        # Overall pass decision
        passed = global_blur_passed and edge_blur_passed and local_consistency
        
        # Generate reason
        if not global_blur_passed:
            reason = f'Global blur too high: {laplacian_var:.1f} < {self.blur_threshold}'
        elif not edge_blur_passed:
            reason = f'Edge blur too high: {min_edge_blur:.1f}'
        elif not local_consistency:
            reason = f'Inconsistent focus across image: std={local_blur_std:.1f}'
        else:
            reason = 'Acceptable focus quality'
        
        return {
            'passed': passed,
            'reason': reason,
            'blur_scores': blur_scores,
            'overall_quality_score': laplacian_var
        }
    
    def filter_single_image(self, image_path: Union[str, Path]) -> Dict:
        """
        Apply complete four-stage filtering to a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            filter_results: Comprehensive filtering results
        """
        image_path = Path(image_path)
        
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                return {
                    'image_path': str(image_path),
                    'passed': False,
                    'overall_reason': 'Failed to load image',
                    'stages': {}
                }
            
            # Apply all four filtering stages
            results = {
                'image_path': str(image_path),
                'image_shape': image.shape,
                'stages': {}
            }
            
            # Stage 1: Overlap detection
            stage1_result = self.detect_overlaps(image)
            results['stages']['stage1_overlap'] = stage1_result
            
            if stage1_result['passed']:
                self.filter_stats['stage1_overlap']['passed'] += 1
            else:
                self.filter_stats['stage1_overlap']['failed'] += 1
                self.filter_stats['stage1_overlap']['reasons'].append(stage1_result['reason'])
            
            # Stage 2: Fragmentation assessment
            stage2_result = self.assess_fragmentation(image)
            results['stages']['stage2_fragmentation'] = stage2_result
            
            if stage2_result['passed']:
                self.filter_stats['stage2_fragmentation']['passed'] += 1
            else:
                self.filter_stats['stage2_fragmentation']['failed'] += 1
                self.filter_stats['stage2_fragmentation']['reasons'].append(stage2_result['reason'])
            
            # Stage 3: Structure visibility
            stage3_result = self.validate_structure_visibility(image)
            results['stages']['stage3_structure'] = stage3_result
            
            if stage3_result['passed']:
                self.filter_stats['stage3_structure']['passed'] += 1
            else:
                self.filter_stats['stage3_structure']['failed'] += 1
                self.filter_stats['stage3_structure']['reasons'].append(stage3_result['reason'])
            
            # Stage 4: Blur quality
            stage4_result = self.assess_blur_quality(image)
            results['stages']['stage4_blur'] = stage4_result
            
            if stage4_result['passed']:
                self.filter_stats['stage4_blur']['passed'] += 1
            else:
                self.filter_stats['stage4_blur']['failed'] += 1
                self.filter_stats['stage4_blur']['reasons'].append(stage4_result['reason'])
            
            # Overall pass/fail decision
            all_stages_passed = all(
                results['stages'][stage]['passed'] 
                for stage in results['stages']
            )
            
            results['passed'] = all_stages_passed
            
            # Generate overall reason
            if all_stages_passed:
                results['overall_reason'] = 'Passed all quality checks'
            else:
                failed_stages = [
                    stage for stage in results['stages'] 
                    if not results['stages'][stage]['passed']
                ]
                results['overall_reason'] = f'Failed stages: {", ".join(failed_stages)}'
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {str(e)}")
            return {
                'image_path': str(image_path),
                'passed': False,
                'overall_reason': f'Processing error: {str(e)}',
                'stages': {}
            }
    
    def filter_image_dataset(self, 
                           image_dir: Union[str, Path], 
                           output_dir: Union[str, Path] = None,
                           image_extensions: List[str] = None) -> Dict:
        """
        Apply filtering pipeline to entire image dataset
        
        Args:
            image_dir: Directory containing images to filter
            output_dir: Directory to save results (optional)
            image_extensions: Allowed image file extensions
            
        Returns:
            filtering_summary: Complete filtering results and statistics
        """
        image_dir = Path(image_dir)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        if image_extensions is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp']
        
        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f'*{ext}'))
            image_files.extend(image_dir.glob(f'*{ext.upper()}'))
        
        logger.info(f"Found {len(image_files)} images in {image_dir}")
        
        # Process all images
        all_results = []
        passed_images = []
        failed_images = []
        
        for image_path in tqdm(image_files, desc="Filtering images"):
            result = self.filter_single_image(image_path)
            all_results.append(result)
            
            if result['passed']:
                passed_images.append(result)
            else:
                failed_images.append(result)
        
        # Generate summary statistics
        total_images = len(all_results)
        passed_count = len(passed_images)
        failed_count = len(failed_images)
        pass_rate = passed_count / total_images if total_images > 0 else 0
        
        filtering_summary = {
            'total_images': total_images,
            'passed_count': passed_count,
            'failed_count': failed_count,
            'pass_rate': pass_rate,
            'stage_statistics': self.filter_stats.copy(),
            'passed_images': [r['image_path'] for r in passed_images],
            'failed_images': [r['image_path'] for r in failed_images],
            'detailed_results': all_results
        }
        
        # Save results if output directory specified
        if output_dir:
            # Save summary JSON
            summary_path = output_dir / 'filtering_summary.json'
            with open(summary_path, 'w', encoding='utf-8') as f:
                # Convert numpy types for JSON serialization
                json_summary = self._convert_for_json(filtering_summary)
                json.dump(json_summary, f, indent=2)
            
            # Save passed images list
            passed_list_path = output_dir / 'passed_images.txt'
            with open(passed_list_path, 'w', encoding='utf-8') as f:
                for img_path in filtering_summary['passed_images']:
                    f.write(f"{img_path}\n")
            
            # Save failed images list with reasons
            failed_list_path = output_dir / 'failed_images.txt'
            with open(failed_list_path, 'w', encoding='utf-8') as f:
                for result in failed_images:
                    f.write(f"{result['image_path']}: {result['overall_reason']}\n")
            
            logger.info(f"Filtering results saved to {output_dir}")
        
        # Print summary
        print(f"\n{'='*60}")
        print("DATA QUALITY FILTERING SUMMARY")
        print(f"{'='*60}")
        print(f"Total images processed: {total_images}")
        print(f"Passed quality control: {passed_count} ({pass_rate:.1%})")
        print(f"Failed quality control: {failed_count} ({1-pass_rate:.1%})")
        print(f"\nStage-wise statistics:")
        for stage, stats in self.filter_stats.items():
            total_stage = stats['passed'] + stats['failed']
            pass_rate_stage = stats['passed'] / total_stage if total_stage > 0 else 0
            print(f"  {stage}: {stats['passed']}/{total_stage} passed ({pass_rate_stage:.1%})")
        
        return filtering_summary
    
    def _convert_for_json(self, obj):
        """Convert numpy types to JSON-serializable types"""
        if isinstance(obj, dict):
            return {key: self._convert_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    def visualize_filtering_results(self, 
                                  filtering_summary: Dict,
                                  output_path: str = None) -> None:
        """
        Create visualizations of filtering results
        
        Args:
            filtering_summary: Results from filter_image_dataset
            output_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Overall pass/fail rates
        ax1 = axes[0, 0]
        labels = ['Passed', 'Failed']
        sizes = [filtering_summary['passed_count'], filtering_summary['failed_count']]
        colors = ['#2E7D32', '#D32F2F']
        
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Overall Quality Control Results')
        
        # Plot 2: Stage-wise pass rates
        ax2 = axes[0, 1]
        stages = list(filtering_summary['stage_statistics'].keys())
        pass_rates = []
        
        for stage in stages:
            stats = filtering_summary['stage_statistics'][stage]
            total = stats['passed'] + stats['failed']
            pass_rate = stats['passed'] / total if total > 0 else 0
            pass_rates.append(pass_rate * 100)
        
        stage_labels = [s.replace('stage', 'Stage ').replace('_', ' ').title() for s in stages]
        bars = ax2.bar(stage_labels, pass_rates, color=['#1E88E5', '#43A047', '#FB8C00', '#8E24AA'])
        ax2.set_ylabel('Pass Rate (%)')
        ax2.set_title('Stage-wise Pass Rates')
        ax2.set_ylim(0, 100)
        
        # Add value labels on bars
        for bar, rate in zip(bars, pass_rates):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{rate:.1f}%', ha='center', va='bottom')
        
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Plot 3: Failure reasons distribution
        ax3 = axes[1, 0]
        all_reasons = []
        for stage_stats in filtering_summary['stage_statistics'].values():
            all_reasons.extend(stage_stats['reasons'])
        
        if all_reasons:
            # Get most common failure reasons
            reason_counts = {}
            for reason in all_reasons:
                # Simplify reason for grouping
                simplified = reason.split(':')[0] if ':' in reason else reason
                reason_counts[simplified] = reason_counts.get(simplified, 0) + 1
            
            # Plot top 5 reasons
            top_reasons = sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            reasons, counts = zip(*top_reasons)
            
            ax3.barh(range(len(reasons)), counts)
            ax3.set_yticks(range(len(reasons)))
            ax3.set_yticklabels(reasons)
            ax3.set_xlabel('Failure Count')
            ax3.set_title('Top Failure Reasons')
        else:
            ax3.text(0.5, 0.5, 'No failures recorded', 
                    transform=ax3.transAxes, ha='center', va='center')
            ax3.set_title('Failure Reasons')
        
        # Plot 4: Processing workflow diagram
        ax4 = axes[1, 1]
        ax4.text(0.5, 0.9, 'Quality Control Pipeline', 
                transform=ax4.transAxes, ha='center', fontsize=14, fontweight='bold')
        
        pipeline_text = """
Stage 1: Overlap Detection
├─ Detect structure overlaps
└─ Filter severe overlaps

Stage 2: Fragmentation Assessment  
├─ Count specimen fragments
└─ Assess fragmentation ratio

Stage 3: Structure Visibility
├─ Detect plate-like structures
└─ Validate sufficient coverage

Stage 4: Blur Quality Control
├─ Global blur assessment
├─ Edge blur analysis
└─ Focus consistency check
        """
        
        ax4.text(0.1, 0.1, pipeline_text, transform=ax4.transAxes, 
                fontfamily='monospace', fontsize=10, va='bottom')
        ax4.axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ Filtering visualization saved to: {output_path}")
        
        plt.show()


def main():
    """
    Main function - demonstrate data quality filtering system
    """
    # Initialize filter with custom parameters
    quality_filter = DataQualityFilter(
        min_structure_area=1000,     # Minimum 1000 pixels for valid structures
        max_overlap_ratio=0.3,       # Maximum 30% overlap allowed
        min_fragment_size=500,       # Minimum 500 pixels per fragment
        max_fragments=5,             # Maximum 5 fragments allowed
        blur_threshold=100.0,        # Laplacian variance threshold
        edge_blur_margin=50          # 50-pixel edge margin for blur check
    )
    
    # Example data paths (adjust for your environment)
    base_path = "/content/drive/MyDrive/d2_project716/dataset/"
    image_dir = base_path + "images_raw/"
    output_dir = base_path + "quality_control_results/"
    
    print("Data Quality Control Filter Demo")
    print("=" * 50)
    
    # Example: Filter entire dataset
    print(f"\nFiltering images from: {image_dir}")
    
    # In practice, you would run:
    # filtering_results = quality_filter.filter_image_dataset(image_dir, output_dir)
    
    # For demo purposes, create mock results
    print("Note: This is a demonstration. In practice, provide actual image directory.")
    print("\nFilter Configuration:")
    print(f"  Minimum structure area: {quality_filter.min_structure_area} pixels")
    print(f"  Maximum overlap ratio: {quality_filter.max_overlap_ratio}")
    print(f"  Maximum fragments: {quality_filter.max_fragments}")
    print(f"  Blur threshold: {quality_filter.blur_threshold}")
    
    print("\n✅ Data Quality Filter System Ready!")
    print(f"Use quality_filter.filter_image_dataset('{image_dir}', '{output_dir}') to process images")


if __name__ == "__main__":
    main()