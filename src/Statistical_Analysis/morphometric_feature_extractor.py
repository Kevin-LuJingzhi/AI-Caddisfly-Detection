#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Morphometric Feature Extractor for Caddisfly Larvae
Advanced shape descriptor extraction with calibration integration

Implements six core morphometric features:
- Circularity (roundness)
- Eccentricity  
- Solidity
- Extent
- Compactness
- Aspect ratio

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
import cv2
from skimage import measure
from skimage.morphology import convex_hull_image
from scipy.spatial import distance
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional


class MorphometricFeatureExtractor:
    """
    Extract comprehensive morphometric features from segmented larvae
    Integrates calibration width for size normalization
    """
    
    def __init__(self, calibration_width_mm: float = 10.0):
        """
        Initialize feature extractor
        
        Args:
            calibration_width_mm: Real-world width for calibration (default 10mm)
        """
        self.calibration_width_mm = calibration_width_mm
        self.pixel_to_mm_ratio = None
        
        # Feature names for extraction
        self.feature_names = [
            'circularity', 'eccentricity', 'solidity',
            'extent', 'compactness', 'aspect_ratio',
            'normalized_area', 'normalized_perimeter',
            'hu_moment_1', 'hu_moment_2'
        ]
        
        # Professional color palette
        self.colors = {
            'primary': '#2E7D32',
            'secondary': '#1565C0', 
            'accent': '#F57C00',
            'neutral': '#616161'
        }
    
    def calibrate_scale(self, calibration_object_pixels: int):
        """
        Establish pixel to millimeter conversion ratio
        
        Args:
            calibration_object_pixels: Width of calibration object in pixels
        """
        self.pixel_to_mm_ratio = self.calibration_width_mm / calibration_object_pixels
        print(f"Calibration set: 1 pixel = {self.pixel_to_mm_ratio:.4f} mm")
    
    def extract_features(self, binary_mask: np.ndarray) -> Dict[str, float]:
        """
        Extract all morphometric features from binary mask
        
        Args:
            binary_mask: Binary segmentation mask
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Get region properties
        labeled = measure.label(binary_mask)
        props = measure.regionprops(labeled)[0] if measure.regionprops(labeled) else None
        
        if props is None:
            return {name: 0.0 for name in self.feature_names}
        
        # Basic geometric properties
        area = props.area
        perimeter = props.perimeter
        major_axis = props.major_axis_length
        minor_axis = props.minor_axis_length
        
        # 1. Circularity (roundness) - 4π*area/perimeter²
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        features['circularity'] = circularity
        
        # 2. Eccentricity - measure of elongation
        features['eccentricity'] = props.eccentricity
        
        # 3. Solidity - area/convex_hull_area
        features['solidity'] = props.solidity
        
        # 4. Extent - area/bounding_box_area
        features['extent'] = props.extent
        
        # 5. Compactness - perimeter²/area
        compactness = (perimeter ** 2) / area if area > 0 else 0
        features['compactness'] = compactness
        
        # 6. Aspect ratio - major_axis/minor_axis
        aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 1
        features['aspect_ratio'] = aspect_ratio
        
        # Size features with calibration
        if self.pixel_to_mm_ratio:
            features['normalized_area'] = area * (self.pixel_to_mm_ratio ** 2)
            features['normalized_perimeter'] = perimeter * self.pixel_to_mm_ratio
        else:
            features['normalized_area'] = area
            features['normalized_perimeter'] = perimeter
        
        # Hu moments for shape invariance
        hu_moments = cv2.HuMoments(cv2.moments(binary_mask.astype(np.uint8))).flatten()
        features['hu_moment_1'] = -np.sign(hu_moments[0]) * np.log10(abs(hu_moments[0]) + 1e-10)
        features['hu_moment_2'] = -np.sign(hu_moments[1]) * np.log10(abs(hu_moments[1]) + 1e-10)
        
        return features
    
    def extract_batch_features(self, masks: List[np.ndarray], 
                             labels: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract features from multiple masks
        
        Args:
            masks: List of binary masks
            labels: Optional list of sample labels
            
        Returns:
            DataFrame with extracted features
        """
        all_features = []
        
        for i, mask in enumerate(masks):
            features = self.extract_features(mask)
            if labels:
                features['sample_id'] = labels[i]
            else:
                features['sample_id'] = f'sample_{i}'
            all_features.append(features)
        
        return pd.DataFrame(all_features)
    
    def calculate_shape_indices(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate advanced shape indices from basic features
        
        Args:
            features_df: DataFrame with basic morphometric features
            
        Returns:
            DataFrame with additional shape indices
        """
        df = features_df.copy()
        
        # Fernandez Index - combination of circularity and solidity
        df['fernandez_index'] = df['circularity'] * df['solidity']
        
        # Elongation Index - based on eccentricity and aspect ratio
        df['elongation_index'] = df['eccentricity'] * np.log(df['aspect_ratio'] + 1)
        
        # Regularity Index - combination of multiple factors
        df['regularity_index'] = df['solidity'] * df['circularity'] / df['compactness']
        
        # Form Factor - alternative roundness measure
        df['form_factor'] = df['normalized_area'] / (df['normalized_perimeter'] ** 2)
        
        return df
    
    def visualize_feature_distributions(self, features_df: pd.DataFrame, 
                                       output_path: str = None):
        """
        Create comprehensive visualization of feature distributions
        
        Args:
            features_df: DataFrame with morphometric features
            output_path: Optional path to save figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # Core features to visualize
        core_features = ['circularity', 'eccentricity', 'solidity', 
                        'extent', 'compactness', 'aspect_ratio']
        
        for i, feature in enumerate(core_features):
            if feature in features_df.columns:
                ax = axes[i]
                
                # Histogram with KDE
                features_df[feature].hist(ax=ax, bins=30, alpha=0.7, 
                                         color=self.colors['primary'], 
                                         edgecolor='black')
                
                # Add KDE overlay
                features_df[feature].plot.kde(ax=ax, secondary_y=True, 
                                             color=self.colors['secondary'], 
                                             linewidth=2)
                
                ax.set_xlabel(feature.replace('_', ' ').title(), fontweight='bold')
                ax.set_ylabel('Frequency', fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                # Add statistics
                mean_val = features_df[feature].mean()
                std_val = features_df[feature].std()
                ax.axvline(mean_val, color=self.colors['accent'], 
                          linestyle='--', linewidth=2, alpha=0.8)
                ax.text(0.7, 0.95, f'μ={mean_val:.3f}\nσ={std_val:.3f}',
                       transform=ax.transAxes, fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.suptitle('Morphometric Feature Distributions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Feature distributions saved to: {output_path}")
        
        plt.show()
    
    def create_feature_correlation_matrix(self, features_df: pd.DataFrame, 
                                         output_path: str = None):
        """
        Generate feature correlation heatmap
        
        Args:
            features_df: DataFrame with morphometric features
            output_path: Optional path to save figure
        """
        # Select numerical features
        numerical_features = features_df.select_dtypes(include=[np.number]).columns
        correlation_matrix = features_df[numerical_features].corr()
        
        # Create heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(correlation_matrix), k=1)
        
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=1,
                   cbar_kws={'label': 'Correlation Coefficient'})
        
        plt.title('Morphometric Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Correlation matrix saved to: {output_path}")
        
        plt.show()
        
        return correlation_matrix
    
    def perform_feature_importance_analysis(self, features_df: pd.DataFrame, 
                                           target_column: str) -> pd.Series:
        """
        Analyze feature importance for classification/regression
        
        Args:
            features_df: DataFrame with features
            target_column: Name of target variable column
            
        Returns:
            Series with feature importance scores
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder
        
        # Prepare data
        feature_cols = [col for col in self.feature_names if col in features_df.columns]
        X = features_df[feature_cols]
        
        # Encode target if categorical
        le = LabelEncoder()
        y = le.fit_transform(features_df[target_column])
        
        # Train random forest for feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        # Get feature importance
        importance = pd.Series(rf.feature_importances_, index=feature_cols)
        importance = importance.sort_values(ascending=False)
        
        # Visualize
        plt.figure(figsize=(10, 6))
        importance.plot(kind='barh', color=self.colors['primary'])
        plt.xlabel('Feature Importance', fontweight='bold')
        plt.title('Morphometric Feature Importance Analysis', fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return importance


def main():
    """
    Demonstration of morphometric feature extraction
    """
    print("="*60)
    print("Morphometric Feature Extractor")
    print("="*60)
    
    # Initialize extractor
    extractor = MorphometricFeatureExtractor(calibration_width_mm=10.0)
    
    # Example: create synthetic mask
    mask = np.zeros((500, 500), dtype=np.uint8)
    cv2.ellipse(mask, (250, 250), (100, 60), 30, 0, 360, 255, -1)
    
    # Extract features
    features = extractor.extract_features(mask)
    
    print("\nExtracted Features:")
    for name, value in features.items():
        print(f"  {name}: {value:.4f}")
    
    print("\n✅ Feature extraction complete!")


if __name__ == "__main__":
    main()