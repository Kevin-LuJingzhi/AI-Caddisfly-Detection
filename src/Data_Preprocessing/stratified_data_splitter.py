#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stratified Data Splitter for Caddisfly Larvae Detection
Advanced data splitting with distribution preservation

Implements intelligent stratification strategies:
- 80/20 stratified split (213 training, 54 validation)
- Instances per image distribution preservation
- Presence/absence of anterior margins balancing
- Class distribution alignment across splits
- Taxonomic diversity preservation

Author: Lu Jingzhi
Date: 2024
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import logging
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class StratifiedDataSplitter:
    """
    Advanced stratified data splitter for caddisfly larvae detection
    Ensures balanced distribution of critical features across train/validation splits
    """
    
    def __init__(self, train_ratio: float = 0.8, random_state: int = 42):
        """
        Initialize stratified data splitter
        
        Args:
            train_ratio: Proportion of data for training (default 0.8 for 80/20 split)
            random_state: Random seed for reproducible splits
        """
        self.train_ratio = train_ratio
        self.val_ratio = 1.0 - train_ratio
        self.random_state = random_state
        
        # Stratification criteria
        self.stratification_features = [
            'instances_per_image',
            'has_anterior_margins',
            'dominant_class',
            'image_complexity',
            'specimen_count_category'
        ]
        
        # Split statistics
        self.split_stats = {
            'total_images': 0,
            'train_images': 0,
            'val_images': 0,
            'total_annotations': 0,
            'train_annotations': 0,
            'val_annotations': 0
        }
        
        # Professional color scheme
        self.colors = {
            'train': '#2E7D32',         # Dark green
            'validation': '#1565C0',    # Dark blue
            'balanced': '#38A169',      # Green
            'imbalanced': '#E53E3E',    # Red
            'warning': '#F57C00'        # Orange
        }
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup comprehensive logging system"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("Stratified data splitter initialized")
    
    def analyze_dataset_characteristics(self, coco_dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze dataset characteristics for stratification planning
        
        Args:
            coco_dataset: COCO format dataset
            
        Returns:
            Dataset analysis results
        """
        self.logger.info("Analyzing dataset characteristics...")
        
        # Extract basic information
        images = coco_dataset.get('images', [])
        annotations = coco_dataset.get('annotations', [])
        categories = coco_dataset.get('categories', [])
        
        # Create category mapping
        category_map = {cat['id']: cat['name'] for cat in categories}
        
        # Analyze annotations per image
        image_annotations = defaultdict(list)
        for ann in annotations:
            image_annotations[ann['image_id']].append(ann)
        
        # Calculate characteristics for each image
        image_characteristics = []
        
        for image in images:
            image_id = image['id']
            image_anns = image_annotations.get(image_id, [])
            
            # Count instances per image
            instances_count = len(image_anns)
            
            # Check for anterior margins
            has_am = any(
                'anterior' in category_map.get(ann['category_id'], '').lower() or
                'margin' in category_map.get(ann['category_id'], '').lower()
                for ann in image_anns
            )
            
            # Find dominant class
            if image_anns:
                class_counts = Counter(ann['category_id'] for ann in image_anns)
                dominant_class_id = class_counts.most_common(1)[0][0]
                dominant_class = category_map.get(dominant_class_id, 'unknown')
            else:
                dominant_class = 'none'
            
            # Calculate image complexity (total area of annotations / image area)
            total_annotation_area = sum(ann.get('area', 0) for ann in image_anns)
            image_area = image.get('width', 1) * image.get('height', 1)
            complexity = total_annotation_area / image_area if image_area > 0 else 0
            
            # Categorize specimen count
            if instances_count == 0:
                specimen_category = 'empty'
            elif instances_count <= 2:
                specimen_category = 'single'
            elif instances_count <= 5:
                specimen_category = 'few'
            else:
                specimen_category = 'many'
            
            characteristics = {
                'image_id': image_id,
                'file_name': image.get('file_name', ''),
                'instances_per_image': instances_count,
                'has_anterior_margins': has_am,
                'dominant_class': dominant_class,
                'image_complexity': complexity,
                'specimen_count_category': specimen_category,
                'width': image.get('width', 0),
                'height': image.get('height', 0),
                'total_area': total_annotation_area
            }
            
            image_characteristics.append(characteristics)
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(image_characteristics)
        
        # Generate analysis report
        analysis_report = {
            'total_images': len(images),
            'total_annotations': len(annotations),
            'images_with_annotations': len([img for img in image_characteristics if img['instances_per_image'] > 0]),
            'instances_per_image_stats': {
                'mean': df['instances_per_image'].mean(),
                'std': df['instances_per_image'].std(),
                'min': df['instances_per_image'].min(),
                'max': df['instances_per_image'].max(),
                'median': df['instances_per_image'].median()
            },
            'anterior_margin_distribution': {
                'with_am': df['has_anterior_margins'].sum(),
                'without_am': (~df['has_anterior_margins']).sum(),
                'percentage_with_am': df['has_anterior_margins'].mean() * 100
            },
            'class_distribution': df['dominant_class'].value_counts().to_dict(),
            'specimen_count_distribution': df['specimen_count_category'].value_counts().to_dict(),
            'complexity_stats': {
                'mean': df['image_complexity'].mean(),
                'std': df['image_complexity'].std(),
                'median': df['image_complexity'].median()
            }
        }
        
        self.logger.info(f"Dataset analysis complete:")
        self.logger.info(f"  Total images: {analysis_report['total_images']}")
        self.logger.info(f"  Images with annotations: {analysis_report['images_with_annotations']}")
        self.logger.info(f"  Mean instances per image: {analysis_report['instances_per_image_stats']['mean']:.2f}")
        self.logger.info(f"  Images with AM: {analysis_report['anterior_margin_distribution']['percentage_with_am']:.1f}%")
        
        return {
            'analysis_report': analysis_report,
            'image_characteristics': df,
            'category_map': category_map
        }
    
    def create_stratification_key(self, characteristics_df: pd.DataFrame) -> pd.Series:
        """
        Create composite stratification key for balanced splitting
        
        Args:
            characteristics_df: DataFrame with image characteristics
            
        Returns:
            Stratification key series
        """
        # Create binned features for stratification
        
        # 1. Instances per image bins
        instances_bins = pd.cut(
            characteristics_df['instances_per_image'], 
            bins=[0, 1, 2, 5, float('inf')], 
            labels=['0', '1', '2-5', '5+'],
            include_lowest=True
        )
        
        # 2. Complexity bins
        complexity_bins = pd.cut(
            characteristics_df['image_complexity'],
            bins=3,
            labels=['low', 'medium', 'high']
        )
        
        # 3. Binary anterior margin presence
        am_presence = characteristics_df['has_anterior_margins'].map({True: 'with_AM', False: 'without_AM'})
        
        # 4. Specimen count category (already categorical)
        specimen_category = characteristics_df['specimen_count_category']
        
        # 5. Dominant class (limit to top classes for stratification)
        top_classes = characteristics_df['dominant_class'].value_counts().head(3).index.tolist()
        dominant_class_limited = characteristics_df['dominant_class'].apply(
            lambda x: x if x in top_classes else 'other'
        )
        
        # Combine into stratification key
        stratification_key = (
            instances_bins.astype(str) + '_' +
            am_presence + '_' +
            specimen_category + '_' +
            dominant_class_limited + '_' +
            complexity_bins.astype(str)
        )
        
        return stratification_key
    
    def perform_stratified_split(self, coco_dataset: Dict[str, Any], 
                               output_dir: str = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Perform stratified split of COCO dataset
        
        Args:
            coco_dataset: Input COCO dataset
            output_dir: Optional directory to save split datasets
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        self.logger.info(f"Performing stratified split ({self.train_ratio:.0%} train, {self.val_ratio:.0%} validation)")
        
        # Analyze dataset characteristics
        analysis_results = self.analyze_dataset_characteristics(coco_dataset)
        characteristics_df = analysis_results['image_characteristics']
        category_map = analysis_results['category_map']
        
        # Create stratification key
        stratification_key = self.create_stratification_key(characteristics_df)
        
        # Check stratification key distribution
        key_counts = stratification_key.value_counts()
        self.logger.info(f"Created {len(key_counts)} unique stratification groups")
        
        # Handle groups with single samples
        single_sample_groups = key_counts[key_counts == 1]
        if len(single_sample_groups) > 0:
            self.logger.warning(f"Found {len(single_sample_groups)} groups with single samples")
            # Merge single-sample groups with similar groups
            stratification_key = self._handle_single_sample_groups(stratification_key, characteristics_df)
        
        # Perform stratified split
        image_ids = characteristics_df['image_id'].values
        
        try:
            train_ids, val_ids = train_test_split(
                image_ids,
                test_size=self.val_ratio,
                stratify=stratification_key,
                random_state=self.random_state
            )
        except ValueError as e:
            self.logger.warning(f"Stratified split failed: {e}")
            self.logger.info("Falling back to simple random split")
            train_ids, val_ids = train_test_split(
                image_ids,
                test_size=self.val_ratio,
                random_state=self.random_state
            )
        
        # Create train and validation datasets
        train_dataset = self._create_split_dataset(coco_dataset, set(train_ids), 'train')
        val_dataset = self._create_split_dataset(coco_dataset, set(val_ids), 'validation')
        
        # Update statistics
        self.split_stats.update({
            'total_images': len(image_ids),
            'train_images': len(train_ids),
            'val_images': len(val_ids),
            'total_annotations': len(coco_dataset.get('annotations', [])),
            'train_annotations': len(train_dataset.get('annotations', [])),
            'val_annotations': len(val_dataset.get('annotations', []))
        })
        
        # Validate split quality
        split_quality = self._validate_split_quality(
            characteristics_df, set(train_ids), set(val_ids)
        )
        
        # Log split results
        self.logger.info("Split completed:")
        self.logger.info(f"  Train: {len(train_ids)} images, {len(train_dataset['annotations'])} annotations")
        self.logger.info(f"  Validation: {len(val_ids)} images, {len(val_dataset['annotations'])} annotations")
        self.logger.info(f"  Split quality score: {split_quality['overall_score']:.3f}")
        
        # Save datasets if output directory provided
        if output_dir:
            self._save_split_datasets(train_dataset, val_dataset, output_dir)
            self._save_split_analysis(analysis_results, split_quality, output_dir)
        
        return train_dataset, val_dataset
    
    def _handle_single_sample_groups(self, stratification_key: pd.Series, 
                                   characteristics_df: pd.DataFrame) -> pd.Series:
        """
        Handle stratification groups with single samples
        
        Args:
            stratification_key: Original stratification key
            characteristics_df: Image characteristics DataFrame
            
        Returns:
            Modified stratification key
        """
        # Find groups with single samples
        key_counts = stratification_key.value_counts()
        single_sample_groups = key_counts[key_counts == 1].index
        
        # Create a simplified key for single-sample groups
        modified_key = stratification_key.copy()
        
        for idx, key in enumerate(stratification_key):
            if key in single_sample_groups:
                # Simplify to just AM presence and specimen category
                row = characteristics_df.iloc[idx]
                simplified_key = f"{row['has_anterior_margins']}_{row['specimen_count_category']}"
                modified_key.iloc[idx] = simplified_key
        
        return modified_key
    
    def _create_split_dataset(self, coco_dataset: Dict[str, Any], 
                            image_ids: set, split_name: str) -> Dict[str, Any]:
        """
        Create dataset split with specified image IDs
        
        Args:
            coco_dataset: Original COCO dataset
            image_ids: Set of image IDs for this split
            split_name: Name of the split ('train' or 'validation')
            
        Returns:
            Split dataset in COCO format
        """
        # Filter images
        split_images = [
            img for img in coco_dataset.get('images', [])
            if img['id'] in image_ids
        ]
        
        # Filter annotations
        split_annotations = [
            ann for ann in coco_dataset.get('annotations', [])
            if ann['image_id'] in image_ids
        ]
        
        # Create split dataset
        split_dataset = {
            'info': {
                **coco_dataset.get('info', {}),
                'description': f"{coco_dataset.get('info', {}).get('description', '')} - {split_name} split",
                'split': split_name,
                'split_ratio': self.train_ratio if split_name == 'train' else self.val_ratio
            },
            'licenses': coco_dataset.get('licenses', []),
            'images': split_images,
            'annotations': split_annotations,
            'categories': coco_dataset.get('categories', [])
        }
        
        return split_dataset
    
    def _validate_split_quality(self, characteristics_df: pd.DataFrame,
                               train_ids: set, val_ids: set) -> Dict[str, Any]:
        """
        Validate quality of dataset split
        
        Args:
            characteristics_df: Image characteristics DataFrame
            train_ids: Training image IDs
            val_ids: Validation image IDs
            
        Returns:
            Split quality metrics
        """
        train_df = characteristics_df[characteristics_df['image_id'].isin(train_ids)]
        val_df = characteristics_df[characteristics_df['image_id'].isin(val_ids)]
        
        quality_metrics = {}
        
        # 1. Instances per image distribution
        train_instances_mean = train_df['instances_per_image'].mean()
        val_instances_mean = val_df['instances_per_image'].mean()
        instances_balance = 1 - abs(train_instances_mean - val_instances_mean) / max(train_instances_mean, val_instances_mean, 1)
        quality_metrics['instances_balance'] = instances_balance
        
        # 2. Anterior margin presence balance
        train_am_rate = train_df['has_anterior_margins'].mean()
        val_am_rate = val_df['has_anterior_margins'].mean()
        am_balance = 1 - abs(train_am_rate - val_am_rate)
        quality_metrics['am_balance'] = am_balance
        
        # 3. Complexity distribution balance
        train_complexity_mean = train_df['image_complexity'].mean()
        val_complexity_mean = val_df['image_complexity'].mean()
        complexity_balance = 1 - abs(train_complexity_mean - val_complexity_mean) / max(train_complexity_mean, val_complexity_mean, 1e-6)
        quality_metrics['complexity_balance'] = complexity_balance
        
        # 4. Class distribution balance
        train_class_dist = train_df['dominant_class'].value_counts(normalize=True)
        val_class_dist = val_df['dominant_class'].value_counts(normalize=True)
        
        # Calculate Kullback-Leibler divergence (simplified)
        all_classes = set(train_class_dist.index) | set(val_class_dist.index)
        kl_div = 0
        for cls in all_classes:
            p = train_class_dist.get(cls, 1e-6)
            q = val_class_dist.get(cls, 1e-6)
            kl_div += p * np.log(p / q)
        
        class_balance = np.exp(-kl_div)  # Convert to similarity score
        quality_metrics['class_balance'] = class_balance
        
        # 5. Overall quality score
        overall_score = np.mean([
            instances_balance,
            am_balance,
            complexity_balance,
            class_balance
        ])
        quality_metrics['overall_score'] = overall_score
        
        return quality_metrics
    
    def _save_split_datasets(self, train_dataset: Dict[str, Any],
                           val_dataset: Dict[str, Any], output_dir: str):
        """
        Save train and validation datasets
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            output_dir: Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save training dataset
        train_path = os.path.join(output_dir, 'train_annotations.json')
        with open(train_path, 'w', encoding='utf-8') as f:
            json.dump(train_dataset, f, indent=2, ensure_ascii=False)
        
        # Save validation dataset
        val_path = os.path.join(output_dir, 'val_annotations.json')
        with open(val_path, 'w', encoding='utf-8') as f:
            json.dump(val_dataset, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Split datasets saved to: {output_dir}")
    
    def _save_split_analysis(self, analysis_results: Dict[str, Any],
                           split_quality: Dict[str, Any], output_dir: str):
        """
        Save split analysis and quality metrics
        
        Args:
            analysis_results: Dataset analysis results
            split_quality: Split quality metrics
            output_dir: Output directory
        """
        import os
        
        # Create analysis report
        analysis_report = {
            'split_configuration': {
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'random_state': self.random_state
            },
            'dataset_analysis': analysis_results['analysis_report'],
            'split_statistics': self.split_stats,
            'split_quality': split_quality,
            'stratification_features': self.stratification_features
        }
        
        # Save analysis report
        analysis_path = os.path.join(output_dir, 'split_analysis_report.json')
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_report, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Split analysis saved to: {analysis_path}")
    
    def visualize_split_distribution(self, analysis_results: Dict[str, Any],
                                   train_ids: set, val_ids: set,
                                   output_path: str = None) -> plt.Figure:
        """
        Create comprehensive visualization of split distributions
        
        Args:
            analysis_results: Dataset analysis results
            train_ids: Training image IDs
            val_ids: Validation image IDs
            output_path: Optional path to save figure
            
        Returns:
            Matplotlib figure object
        """
        characteristics_df = analysis_results['image_characteristics']
        
        # Separate train and validation data
        train_df = characteristics_df[characteristics_df['image_id'].isin(train_ids)]
        val_df = characteristics_df[characteristics_df['image_id'].isin(val_ids)]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Instances per image distribution
        ax1 = axes[0, 0]
        ax1.hist(train_df['instances_per_image'], bins=20, alpha=0.7, 
                label='Train', color=self.colors['train'], edgecolor='black')
        ax1.hist(val_df['instances_per_image'], bins=20, alpha=0.7,
                label='Validation', color=self.colors['validation'], edgecolor='black')
        ax1.set_xlabel('Instances per Image', fontweight='bold')
        ax1.set_ylabel('Frequency', fontweight='bold')
        ax1.set_title('Instances per Image Distribution', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Anterior margin presence
        ax2 = axes[0, 1]
        am_data = {
            'Train': [train_df['has_anterior_margins'].sum(), (~train_df['has_anterior_margins']).sum()],
            'Validation': [val_df['has_anterior_margins'].sum(), (~val_df['has_anterior_margins']).sum()]
        }
        
        x = np.arange(2)
        width = 0.35
        ax2.bar(x - width/2, am_data['Train'], width, label='Train', 
               color=self.colors['train'], alpha=0.8)
        ax2.bar(x + width/2, am_data['Validation'], width, label='Validation',
               color=self.colors['validation'], alpha=0.8)
        ax2.set_xlabel('Anterior Margin Presence', fontweight='bold')
        ax2.set_ylabel('Count', fontweight='bold')
        ax2.set_title('Anterior Margin Distribution', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(['With AM', 'Without AM'])
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Image complexity distribution
        ax3 = axes[0, 2]
        ax3.hist(train_df['image_complexity'], bins=20, alpha=0.7,
                label='Train', color=self.colors['train'], edgecolor='black')
        ax3.hist(val_df['image_complexity'], bins=20, alpha=0.7,
                label='Validation', color=self.colors['validation'], edgecolor='black')
        ax3.set_xlabel('Image Complexity', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Image Complexity Distribution', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Dominant class distribution
        ax4 = axes[1, 0]
        train_class_counts = train_df['dominant_class'].value_counts()
        val_class_counts = val_df['dominant_class'].value_counts()
        
        all_classes = list(set(train_class_counts.index) | set(val_class_counts.index))
        train_values = [train_class_counts.get(cls, 0) for cls in all_classes]
        val_values = [val_class_counts.get(cls, 0) for cls in all_classes]
        
        x = np.arange(len(all_classes))
        width = 0.35
        ax4.bar(x - width/2, train_values, width, label='Train',
               color=self.colors['train'], alpha=0.8)
        ax4.bar(x + width/2, val_values, width, label='Validation',
               color=self.colors['validation'], alpha=0.8)
        ax4.set_xlabel('Dominant Class', fontweight='bold')
        ax4.set_ylabel('Count', fontweight='bold')
        ax4.set_title('Dominant Class Distribution', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(all_classes, rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Specimen count category
        ax5 = axes[1, 1]
        train_specimen_counts = train_df['specimen_count_category'].value_counts()
        val_specimen_counts = val_df['specimen_count_category'].value_counts()
        
        categories = ['empty', 'single', 'few', 'many']
        train_cat_values = [train_specimen_counts.get(cat, 0) for cat in categories]
        val_cat_values = [val_specimen_counts.get(cat, 0) for cat in categories]
        
        x = np.arange(len(categories))
        ax5.bar(x - width/2, train_cat_values, width, label='Train',
               color=self.colors['train'], alpha=0.8)
        ax5.bar(x + width/2, val_cat_values, width, label='Validation',
               color=self.colors['validation'], alpha=0.8)
        ax5.set_xlabel('Specimen Count Category', fontweight='bold')
        ax5.set_ylabel('Count', fontweight='bold')
        ax5.set_title('Specimen Count Distribution', fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(categories)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Split statistics summary
        ax6 = axes[1, 2]
        stats_labels = ['Images', 'Annotations', 'Avg Instances/Image']
        train_stats = [
            len(train_df),
            self.split_stats['train_annotations'],
            train_df['instances_per_image'].mean()
        ]
        val_stats = [
            len(val_df),
            self.split_stats['val_annotations'],
            val_df['instances_per_image'].mean()
        ]
        
        x = np.arange(len(stats_labels))
        ax6.bar(x - width/2, train_stats, width, label='Train',
               color=self.colors['train'], alpha=0.8)
        ax6.bar(x + width/2, val_stats, width, label='Validation',
               color=self.colors['validation'], alpha=0.8)
        ax6.set_xlabel('Metric', fontweight='bold')
        ax6.set_ylabel('Count', fontweight='bold')
        ax6.set_title('Split Statistics Summary', fontweight='bold')
        ax6.set_xticks(x)
        ax6.set_xticklabels(stats_labels, rotation=45, ha='right')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.suptitle('Stratified Data Split Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure if path provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            self.logger.info(f"Split visualization saved to: {output_path}")
        
        return fig


def main():
    """
    Demonstration of stratified data splitting
    """
    print("="*60)
    print("Stratified Data Splitter")
    print("="*60)
    
    # Initialize splitter
    splitter = StratifiedDataSplitter(train_ratio=0.8, random_state=42)
    
    print("🎯 Stratification Features:")
    for feature in splitter.stratification_features:
        print(f"   ├── {feature}")
    
    print(f"\n📊 Split Configuration:")
    print(f"   ├── Training ratio: {splitter.train_ratio:.0%}")
    print(f"   ├── Validation ratio: {splitter.val_ratio:.0%}")
    print(f"   ├── Target: 213 training, 54 validation images")
    print(f"   └── Random state: {splitter.random_state}")
    
    print(f"\n🔍 Quality Validation:")
    print(f"   ├── Instance distribution preservation")
    print(f"   ├── Anterior margin presence balancing")
    print(f"   ├── Class distribution alignment")
    print(f"   ├── Image complexity balancing")
    print(f"   └── Overall split quality scoring")
    
    print("\n✅ Stratified data splitter demonstration complete!")


if __name__ == "__main__":
    main()