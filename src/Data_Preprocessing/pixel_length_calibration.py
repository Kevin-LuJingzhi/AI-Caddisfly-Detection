#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pixel-Length Calibration System for Caddisfly Detection
Based on stage micrometer calibration for different microscope objectives

Implementation extracted from Untitled1.ipynb and Untitled2.ipynb
Provides pixel-to-physical unit conversion with linear calibration

Author: Lu Jingzhi
Date: 2024
Colab Path: /content/drive/MyDrive/d2_project716/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, Union
from scipy import stats
import json
import os

# Microscope calibration constants from stage micrometer measurements
# Values represent µm per pixel for each objective magnification
MICROSCOPE_CALIBRATION = {
    4: 1.625,      # 4x objective: 1.625 µm/pixel
    5: 1.3,        # 5x objective: 1.3 µm/pixel  
    6.4: 1.01562,  # 6.4x objective: 1.01562 µm/pixel
    10: 0.65,      # 10x objective: 0.65 µm/pixel
    12.5: 0.52,    # 12.5x objective: 0.52 µm/pixel
    16: 0.40625,   # 16x objective: 0.40625 µm/pixel
    20: 0.325,     # 20x objective: 0.325 µm/pixel
}

class PixelCalibrationSystem:
    """
    Comprehensive pixel-to-physical unit calibration system
    
    Handles:
    - Stage micrometer-based pixel size determination
    - Linear calibration against reference measurements
    - Multi-objective calibration management
    - Error estimation and validation
    """
    
    def __init__(self, calibration_constants: Dict[float, float] = None):
        """
        Initialize calibration system
        
        Args:
            calibration_constants: Custom calibration constants {magnification: µm_per_pixel}
        """
        self.calibration_constants = calibration_constants or MICROSCOPE_CALIBRATION
        self.linear_calibration_params = {}
        self.validation_results = {}
        
    def get_pixel_size_um(self, magnification_value: float) -> float:
        """
        Get pixel size in micrometers for given magnification
        
        Args:
            magnification_value: Microscope objective magnification (e.g., 10, 20, 40)
            
        Returns:
            pixel_size_um: Pixel size in micrometers per pixel
        """
        if magnification_value in self.calibration_constants:
            return self.calibration_constants[magnification_value]
        else:
            # Linear interpolation for missing magnifications
            # Based on inverse relationship: pixel_size ∝ 1/magnification
            base_mag = 10.0
            base_pixel_size = self.calibration_constants.get(base_mag, 0.65)
            interpolated_size = base_pixel_size * (base_mag / magnification_value)
            
            print(f"⚠️  Warning: No direct calibration for {magnification_value}x. "
                  f"Using interpolated value: {interpolated_size:.6f} µm/pixel")
            
            return interpolated_size
    
    def convert_pixels_to_mm(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert pixel measurements to millimeters
        
        Args:
            df: DataFrame with columns including 'magnification_value' and pixel measurements
            
        Returns:
            df_converted: DataFrame with added millimeter measurements
        """
        df_converted = df.copy()
        
        # Calculate pixel size for each measurement
        df_converted['pixel_size_um'] = df_converted['magnification_value'].apply(
            self.get_pixel_size_um
        )
        
        # Convert FCA width from pixels to millimeters
        if 'fc_width_px' in df_converted.columns:
            df_converted['fc_width_mm'] = (
                df_converted['fc_width_px'] * df_converted['pixel_size_um'] / 1000
            )
        
        # Convert area measurements (square scaling)
        if 'main_area_px' in df_converted.columns:
            df_converted['main_area_mm2'] = (
                df_converted['main_area_px'] * (df_converted['pixel_size_um'] / 1000) ** 2
            )
        
        # Convert linear measurements
        linear_measurements = [
            'main_perimeter_px', 'main_major_axis_px', 'main_minor_axis_px',
            'main_bbox_width', 'main_bbox_height'
        ]
        
        for col in linear_measurements:
            if col in df_converted.columns:
                new_col = col.replace('_px', '_mm').replace('_bbox_', '_bbox_mm_')
                df_converted[new_col] = (
                    df_converted[col] * df_converted['pixel_size_um'] / 1000
                )
        
        return df_converted
    
    def calculate_linear_calibration(self, 
                                   automated_measurements: np.ndarray,
                                   reference_measurements: np.ndarray,
                                   magnification_group: str = 'all') -> Dict:
        """
        Calculate linear calibration parameters against reference measurements
        
        Args:
            automated_measurements: Automated measurement values (mm)
            reference_measurements: Reference/manual measurement values (mm)
            magnification_group: Magnification group identifier
            
        Returns:
            calibration_params: Dictionary with slope, intercept, R², and statistics
        """
        # Remove any NaN or invalid values
        valid_mask = ~(np.isnan(automated_measurements) | np.isnan(reference_measurements))
        auto_clean = automated_measurements[valid_mask]
        ref_clean = reference_measurements[valid_mask]
        
        if len(auto_clean) < 3:
            raise ValueError(f"Insufficient data for calibration: {len(auto_clean)} samples")
        
        # Linear regression: reference = slope * automated + intercept
        slope, intercept, r_value, p_value, std_err = stats.linregress(auto_clean, ref_clean)
        
        # Calculate calibrated values
        calibrated_values = slope * auto_clean + intercept
        
        # Calculate error metrics
        mae = np.mean(np.abs(ref_clean - auto_clean))  # Before calibration
        rmse = np.sqrt(np.mean((ref_clean - auto_clean) ** 2))  # Before calibration
        mae_calibrated = np.mean(np.abs(ref_clean - calibrated_values))  # After calibration
        rmse_calibrated = np.sqrt(np.mean((ref_clean - calibrated_values) ** 2))  # After calibration
        
        # Calculate confidence intervals
        confidence_level = 0.95
        n = len(auto_clean)
        t_value = stats.t.ppf((1 + confidence_level) / 2, n - 2)
        
        # Standard error of the slope
        slope_se = std_err
        slope_ci = slope_se * t_value
        
        calibration_params = {
            'slope': slope,
            'intercept': intercept,
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'n_samples': n,
            'mae_before': mae,
            'rmse_before': rmse,
            'mae_after': mae_calibrated,
            'rmse_after': rmse_calibrated,
            'slope_ci_lower': slope - slope_ci,
            'slope_ci_upper': slope + slope_ci,
            'magnification_group': magnification_group
        }
        
        # Store calibration parameters
        self.linear_calibration_params[magnification_group] = calibration_params
        
        return calibration_params
    
    def apply_linear_calibration(self, 
                               df: pd.DataFrame,
                               method: str = 'linear_regression',
                               target_column: str = 'fc_width_mm') -> pd.DataFrame:
        """
        Apply linear calibration to measurements
        
        Args:
            df: DataFrame with measurements to calibrate
            method: Calibration method ('linear_regression', 'ratio', or 'none')
            target_column: Column to calibrate
            
        Returns:
            df_calibrated: DataFrame with calibrated measurements
        """
        df_calibrated = df.copy()
        
        # Initialize calibration tracking columns
        df_calibrated['calibration_method_used'] = 'none'
        df_calibrated['calibration_factor'] = 1.0
        df_calibrated[f'{target_column}_calibrated'] = df_calibrated[target_column]
        
        if method == 'none' or not self.linear_calibration_params:
            return df_calibrated
        
        # Apply calibration based on magnification groups
        for mag_group, params in self.linear_calibration_params.items():
            if mag_group == 'all':
                # Apply to all measurements
                mask = df_calibrated[target_column].notna()
            else:
                # Apply to specific magnification group
                mag_value = float(mag_group.replace('x', ''))
                mask = df_calibrated['magnification_value'] == mag_value
            
            if not mask.any():
                continue
            
            original_values = df_calibrated.loc[mask, target_column]
            
            if method == 'linear_regression':
                calibrated_values = params['slope'] * original_values + params['intercept']
                calibration_factors = calibrated_values / original_values
                
            elif method == 'ratio':
                # Use mean ratio as calibration factor
                ratio_factor = params.get('ratio_correction', 1.0)
                calibrated_values = original_values * ratio_factor
                calibration_factors = ratio_factor
            
            # Update calibrated values
            df_calibrated.loc[mask, f'{target_column}_calibrated'] = calibrated_values
            df_calibrated.loc[mask, 'calibration_factor'] = calibration_factors
            df_calibrated.loc[mask, 'calibration_method_used'] = f'{method}_{mag_group}'
        
        return df_calibrated
    
    def validate_calibration(self, 
                           df_calibrated: pd.DataFrame,
                           reference_measurements: np.ndarray,
                           target_column: str = 'fc_width_mm_calibrated') -> Dict:
        """
        Validate calibration performance
        
        Args:
            df_calibrated: DataFrame with calibrated measurements
            reference_measurements: Ground truth reference measurements
            target_column: Column with calibrated measurements
            
        Returns:
            validation_metrics: Dictionary with validation statistics
        """
        calibrated_values = df_calibrated[target_column].values
        
        # Remove NaN values
        valid_mask = ~(np.isnan(calibrated_values) | np.isnan(reference_measurements))
        cal_clean = calibrated_values[valid_mask]
        ref_clean = reference_measurements[valid_mask]
        
        if len(cal_clean) == 0:
            return {'error': 'No valid measurements for validation'}
        
        # Calculate validation metrics
        mae = np.mean(np.abs(ref_clean - cal_clean))
        rmse = np.sqrt(np.mean((ref_clean - cal_clean) ** 2))
        mape = np.mean(np.abs((ref_clean - cal_clean) / ref_clean)) * 100
        
        # Correlation
        correlation = np.corrcoef(ref_clean, cal_clean)[0, 1]
        
        # Bias analysis
        bias = np.mean(cal_clean - ref_clean)
        relative_bias = bias / np.mean(ref_clean) * 100
        
        validation_metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'correlation': correlation,
            'bias': bias,
            'relative_bias_percent': relative_bias,
            'n_samples': len(cal_clean),
            'mean_reference': np.mean(ref_clean),
            'mean_calibrated': np.mean(cal_clean)
        }
        
        self.validation_results[target_column] = validation_metrics
        
        return validation_metrics
    
    def plot_calibration_results(self, 
                               automated_measurements: np.ndarray,
                               reference_measurements: np.ndarray,
                               calibrated_measurements: np.ndarray = None,
                               save_path: str = None) -> None:
        """
        Plot calibration results and validation
        
        Args:
            automated_measurements: Original automated measurements
            reference_measurements: Reference measurements
            calibrated_measurements: Calibrated measurements (optional)
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Plot 1: Before calibration
        ax1 = axes[0]
        ax1.scatter(automated_measurements, reference_measurements, alpha=0.6, s=50)
        
        # Perfect agreement line
        min_val = min(np.min(automated_measurements), np.min(reference_measurements))
        max_val = max(np.max(automated_measurements), np.max(reference_measurements))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect agreement')
        
        # Linear fit
        slope, intercept, r_value, _, _ = stats.linregress(automated_measurements, reference_measurements)
        fit_line = slope * automated_measurements + intercept
        ax1.plot(automated_measurements, fit_line, 'b-', alpha=0.8, 
                label=f'Linear fit (R² = {r_value**2:.3f})')
        
        ax1.set_xlabel('Automated measurements (mm)')
        ax1.set_ylabel('Reference measurements (mm)')
        ax1.set_title('Before Calibration')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: After calibration (if available)
        if calibrated_measurements is not None:
            ax2 = axes[1]
            ax2.scatter(calibrated_measurements, reference_measurements, alpha=0.6, s=50, color='green')
            
            min_val = min(np.min(calibrated_measurements), np.min(reference_measurements))
            max_val = max(np.max(calibrated_measurements), np.max(reference_measurements))
            ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect agreement')
            
            # Linear fit for calibrated data
            slope_cal, intercept_cal, r_value_cal, _, _ = stats.linregress(calibrated_measurements, reference_measurements)
            fit_line_cal = slope_cal * calibrated_measurements + intercept_cal
            ax2.plot(calibrated_measurements, fit_line_cal, 'g-', alpha=0.8,
                    label=f'Linear fit (R² = {r_value_cal**2:.3f})')
            
            ax2.set_xlabel('Calibrated measurements (mm)')
            ax2.set_ylabel('Reference measurements (mm)')
            ax2.set_title('After Calibration')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'No calibrated data available', 
                        transform=axes[1].transAxes, ha='center', va='center')
            axes[1].set_title('After Calibration')
        
        # Plot 3: Residuals
        ax3 = axes[2]
        residuals_before = reference_measurements - automated_measurements
        ax3.scatter(automated_measurements, residuals_before, alpha=0.6, s=50, 
                   label='Before calibration')
        
        if calibrated_measurements is not None:
            residuals_after = reference_measurements - calibrated_measurements
            ax3.scatter(calibrated_measurements, residuals_after, alpha=0.6, s=50, 
                       color='green', label='After calibration')
        
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.8)
        ax3.set_xlabel('Predicted measurements (mm)')
        ax3.set_ylabel('Residuals (Reference - Predicted)')
        ax3.set_title('Residual Analysis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Calibration plot saved to: {save_path}")
        
        plt.show()
    
    def save_calibration_config(self, output_path: str) -> None:
        """
        Save calibration configuration to JSON file
        
        Args:
            output_path: Path to save configuration file
        """
        config = {
            'calibration_constants': self.calibration_constants,
            'linear_calibration_params': self.linear_calibration_params,
            'validation_results': self.validation_results,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        # Recursively convert numpy types
        def deep_convert(obj):
            if isinstance(obj, dict):
                return {key: deep_convert(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [deep_convert(item) for item in obj]
            else:
                return convert_numpy(obj)
        
        config_converted = deep_convert(config)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(config_converted, f, indent=2)
        
        print(f"✓ Calibration configuration saved to: {output_path}")
    
    def load_calibration_config(self, config_path: str) -> None:
        """
        Load calibration configuration from JSON file
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        self.calibration_constants = config.get('calibration_constants', MICROSCOPE_CALIBRATION)
        self.linear_calibration_params = config.get('linear_calibration_params', {})
        self.validation_results = config.get('validation_results', {})
        
        print(f"✓ Calibration configuration loaded from: {config_path}")


def main():
    """
    Main function - demonstrate calibration system usage
    """
    # Initialize calibration system
    calibrator = PixelCalibrationSystem()
    
    # Example data paths
    base_path = "/content/drive/MyDrive/d2_project716/dataset/"
    output_dir = base_path + "calibration_results/"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Pixel-Length Calibration System Demo")
    print("=" * 50)
    
    # Example: Create sample data for demonstration
    np.random.seed(42)
    n_samples = 50
    
    # Simulate automated measurements with systematic bias
    true_values = np.random.uniform(0.5, 2.0, n_samples)
    automated_values = true_values * 0.95 + 0.05 + np.random.normal(0, 0.02, n_samples)
    
    # Create sample DataFrame
    sample_df = pd.DataFrame({
        'magnification_value': np.random.choice([10, 20, 16], n_samples),
        'fc_width_px': automated_values / 0.65 * 1000,  # Convert to pixels
        'specimen_id': [f'specimen_{i:03d}' for i in range(n_samples)]
    })
    
    # Step 1: Convert pixels to millimeters
    print("\n1. Converting pixels to millimeters...")
    df_converted = calibrator.convert_pixels_to_mm(sample_df)
    print(f"   ✓ Converted {len(df_converted)} measurements")
    
    # Step 2: Calculate linear calibration
    print("\n2. Calculating linear calibration...")
    calibration_params = calibrator.calculate_linear_calibration(
        automated_values, true_values, 'all'
    )
    print(f"   ✓ Linear calibration: slope={calibration_params['slope']:.4f}, "
          f"R²={calibration_params['r_squared']:.4f}")
    
    # Step 3: Apply calibration
    print("\n3. Applying linear calibration...")
    df_calibrated = calibrator.apply_linear_calibration(df_converted)
    print(f"   ✓ Applied calibration to {len(df_calibrated)} measurements")
    
    # Step 4: Validate calibration
    print("\n4. Validating calibration...")
    validation_metrics = calibrator.validate_calibration(
        df_calibrated, true_values
    )
    print(f"   ✓ Validation MAE: {validation_metrics['mae']:.4f} mm")
    print(f"   ✓ Validation RMSE: {validation_metrics['rmse']:.4f} mm")
    print(f"   ✓ Correlation: {validation_metrics['correlation']:.4f}")
    
    # Step 5: Plot results
    print("\n5. Generating calibration plots...")
    calibrator.plot_calibration_results(
        automated_values,
        true_values,
        df_calibrated['fc_width_mm_calibrated'].values,
        save_path=f"{output_dir}/calibration_validation.png"
    )
    
    # Step 6: Save configuration
    print("\n6. Saving calibration configuration...")
    calibrator.save_calibration_config(f"{output_dir}/calibration_config.json")
    
    print("\n✅ Pixel-Length Calibration System Demo Complete!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()