# -*- coding: utf-8 -*-
"""
Malcolm Data Comparison with New Calibration
Comparing AI-measured FC width with Malcolm's manual measurements
Part of the Statistical_Analysis module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import re
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Professional color palette
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C',
    'tertiary': '#3498DB',
    'quaternary': '#27AE60',
    'highlight': '#F39C12',
    'neutral': '#95A5A6',
    'light': '#ECF0F1',
    'dark': '#34495E'
}

# Set professional plot style
plt.style.use('seaborn-v0_8-white')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.linewidth': 1.5
})


class MalcolmComparison:
    """Class for comparing AI measurements with Malcolm's manual measurements"""
    
    def __init__(self, base_path):
        self.base_path = base_path
        self.output_dir = os.path.join(base_path, "Statistical_Analysis", "malcolm_comparison")
        os.makedirs(self.output_dir, exist_ok=True)
        
    def extract_malcolm_data(self, excel_path):
        """Extract FC width data from The Greenwood Collection Excel file"""
        try:
            # Read all sheets
            xl_file = pd.ExcelFile(excel_path)
            all_data = []
            
            for sheet_name in xl_file.sheet_names:
                try:
                    df_sheet = pd.read_excel(excel_path, sheet_name=sheet_name)
                    
                    # Look for species and FC width columns
                    species_col = None
                    fc_col = None
                    
                    for col in df_sheet.columns:
                        col_lower = str(col).lower()
                        if 'greenwood' in col_lower and 'collection' in col_lower:
                            species_col = col
                        elif 'species' in col_lower and 'collection' not in col_lower:
                            species_col = col
                        
                        if 'fc' in col_lower and 'width' in col_lower and 'mm' in col_lower:
                            fc_col = col
                    
                    if species_col and fc_col:
                        # Extract and clean data
                        temp_df = df_sheet[[species_col, fc_col]].copy()
                        temp_df.columns = ['species', 'malcolm_fc_width']
                        temp_df = temp_df.dropna()
                        
                        # Filter out non-species rows
                        temp_df = temp_df[~temp_df['species'].str.lower().str.contains(
                            'collection|inventory|total|count', na=False)]
                        
                        # Convert FC width to numeric
                        temp_df['malcolm_fc_width'] = pd.to_numeric(
                            temp_df['malcolm_fc_width'], errors='coerce'
                        )
                        temp_df = temp_df.dropna()
                        temp_df = temp_df[temp_df['malcolm_fc_width'] > 0]
                        
                        if len(temp_df) > 0:
                            all_data.append(temp_df)
                            print(f"Found {len(temp_df)} records in sheet '{sheet_name}'")
                
                except Exception as e:
                    continue
            
            if all_data:
                malcolm_data = pd.concat(all_data, ignore_index=True)
                malcolm_data = malcolm_data.drop_duplicates(subset=['species'])
                
                print(f"\nExtracted {len(malcolm_data)} unique Malcolm measurements")
                print(f"FC width range: [{malcolm_data['malcolm_fc_width'].min():.3f}, "
                      f"{malcolm_data['malcolm_fc_width'].max():.3f}] mm")
                
                return malcolm_data
            else:
                print("No data found in Excel file")
                return None
                
        except Exception as e:
            print(f"Error reading Excel file: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_species_name(self, species_name):
        """Clean species name for matching"""
        if pd.isna(species_name):
            return ""
        
        # Convert to string and lowercase
        species_name = str(species_name).lower().strip()
        
        # Check if valid species name
        if len(species_name) < 5 or ' ' not in species_name:
            return ""
        
        # Skip non-species words
        skip_words = ['collection', 'inventory', 'total', 'count', 'sheet', 'page']
        if any(word in species_name for word in skip_words):
            return ""
        
        # Remove everything in parentheses
        species_name = re.sub(r'\([^)]*\)', '', species_name)
        
        # Remove years
        species_name = re.sub(r'\b\d{4}\b', '', species_name)
        
        # Remove common abbreviations
        species_name = re.sub(r'\b(sp\.?|spp\.?|cf\.?|aff\.?|var\.?|nov\.?|gen\.?)\b', '', species_name)
        
        # Remove punctuation
        species_name = re.sub(r'[?!]', '', species_name)
        
        # Extract genus and species
        parts = species_name.split()
        if len(parts) >= 2:
            # Keep only first two parts
            if len(parts[1]) > 2 and parts[1][0].islower():
                species_name = ' '.join(parts[:2])
            else:
                # Look for valid species epithet
                for i in range(len(parts)-1):
                    if i+1 < len(parts) and len(parts[i+1]) > 2 and parts[i+1][0].islower():
                        species_name = ' '.join(parts[i:i+2])
                        break
        
        # Remove special characters but keep hyphens
        species_name = re.sub(r'[^\w\s-]', '', species_name)
        
        # Clean up spaces
        species_name = ' '.join(species_name.split())
        
        # Final validation
        parts = species_name.split()
        if len(parts) == 2 and len(parts[0]) > 2 and len(parts[1]) > 2:
            return species_name
        elif len(parts) == 1 and len(parts[0]) > 5:
            return species_name
        else:
            return ""
    
    def match_with_malcolm(self, df_calibrated, malcolm_data):
        """Match calibrated data with Malcolm measurements"""
        print("\nMatching species names...")
        
        # Clean species names
        df_calibrated = df_calibrated.copy()
        malcolm_data = malcolm_data.copy()
        
        df_calibrated['species_clean'] = df_calibrated['species'].apply(self.clean_species_name)
        malcolm_data['species_clean'] = malcolm_data['species'].apply(self.clean_species_name)
        
        # Remove empty species names
        df_calibrated = df_calibrated[df_calibrated['species_clean'] != '']
        malcolm_data = malcolm_data[malcolm_data['species_clean'] != '']
        
        print(f"Calibrated data: {len(df_calibrated)} samples with valid species names")
        print(f"Malcolm data: {len(malcolm_data)} samples with valid species names")
        
        # Exact match
        df_matched = pd.merge(
            df_calibrated,
            malcolm_data[['species_clean', 'malcolm_fc_width', 'species']].rename(
                columns={'species': 'malcolm_species'}
            ),
            on='species_clean',
            how='inner'
        )
        
        print(f"\nExact matches found: {len(df_matched)}")
        
        # If few matches, try fuzzy matching
        if len(df_matched) < 50:
            print("\nTrying fuzzy matching...")
            from difflib import get_close_matches
            
            calib_species = set(df_calibrated['species_clean'].dropna()) - {''}
            malcolm_species = set(malcolm_data['species_clean'].dropna()) - {''}
            
            fuzzy_matches = []
            for calib_species in calib_species:
                if calib_species and len(calib_species) > 5:
                    matches = get_close_matches(calib_species, malcolm_species, n=1, cutoff=0.85)
                    if matches:
                        fuzzy_matches.append((calib_species, matches[0]))
            
            if fuzzy_matches:
                fuzzy_map = dict(fuzzy_matches)
                df_calibrated['species_fuzzy'] = df_calibrated['species_clean'].map(fuzzy_map)
                malcolm_data['species_fuzzy'] = malcolm_data['species_clean']
                
                reverse_fuzzy = {v: k for k, v in fuzzy_map.items()}
                malcolm_data['species_fuzzy'] = malcolm_data['species_fuzzy'].apply(
                    lambda x: reverse_fuzzy.get(x, x)
                )
                
                df_fuzzy_matched = pd.merge(
                    df_calibrated[df_calibrated['species_fuzzy'].notna()],
                    malcolm_data[['species_fuzzy', 'malcolm_fc_width', 'species']].rename(
                        columns={'species': 'malcolm_species', 'species_fuzzy': 'species_fuzzy'}
                    ),
                    on='species_fuzzy',
                    how='inner'
                )
                
                if len(df_fuzzy_matched) > len(df_matched):
                    print(f"Fuzzy matching increased matches to: {len(df_fuzzy_matched)}")
                    df_matched = df_fuzzy_matched
        
        if len(df_matched) == 0:
            print("\nNo matches found!")
            return pd.DataFrame()
        
        # Calculate differences
        df_matched['difference'] = df_matched['fc_width_mm_cal_mid'] - df_matched['malcolm_fc_width']
        df_matched['percent_difference'] = (df_matched['difference'] / df_matched['malcolm_fc_width']) * 100
        df_matched['abs_difference'] = np.abs(df_matched['difference'])
        
        # Remove duplicates
        df_matched = df_matched.drop_duplicates(subset=['filename'])
        
        print(f"\nFinal matched samples: {len(df_matched)}")
        print(f"Matched species: {df_matched['species'].nunique()}")
        
        return df_matched
    
    def create_comparison_plots(self, df_matched):
        """Create comprehensive comparison plots"""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Main scatter plot
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        
        # Color by magnification if available
        if 'magnification_value' in df_matched.columns:
            scatter = ax1.scatter(df_matched['malcolm_fc_width'],
                                df_matched['fc_width_mm_cal_mid'],
                                c=df_matched['magnification_value'],
                                cmap='viridis', alpha=0.7, s=60,
                                edgecolors='white', linewidth=1)
            cbar = plt.colorbar(scatter, ax=ax1)
            cbar.set_label('Magnification', fontsize=11)
        else:
            ax1.scatter(df_matched['malcolm_fc_width'],
                       df_matched['fc_width_mm_cal_mid'],
                       color=COLORS['tertiary'], alpha=0.7, s=60,
                       edgecolors='white', linewidth=1)
        
        # Add 1:1 line
        lims = [
            np.min([ax1.get_xlim()[0], ax1.get_ylim()[0]]),
            np.max([ax1.get_xlim()[1], ax1.get_ylim()[1]])
        ]
        ax1.plot(lims, lims, '--', color=COLORS['neutral'], alpha=0.8, linewidth=2, label='1:1 Line')
        
        # Add regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            df_matched['malcolm_fc_width'], df_matched['fc_width_mm_cal_mid']
        )
        x_reg = np.linspace(df_matched['malcolm_fc_width'].min(), 
                           df_matched['malcolm_fc_width'].max(), 100)
        y_reg = slope * x_reg + intercept
        ax1.plot(x_reg, y_reg, color=COLORS['secondary'], linewidth=2,
                 label=f'y = {slope:.3f}x + {intercept:.3f}')
        
        # Statistics
        mae = df_matched['abs_difference'].mean()
        rmse = np.sqrt((df_matched['difference']**2).mean())
        
        # Add text box
        textstr = f'n = {len(df_matched)}\nR² = {r_value**2:.3f}\nMAE = {mae:.3f} mm\nRMSE = {rmse:.3f} mm'
        props = dict(boxstyle='round,pad=0.5', facecolor=COLORS['light'],
                    edgecolor=COLORS['neutral'], alpha=0.9)
        ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        ax1.set_xlabel('Malcolm FC Width (mm)', fontsize=12)
        ax1.set_ylabel('Calibrated FC Width (mm)', fontsize=12)
        ax1.set_title('FC Width: Calibrated vs Malcolm Measurements', fontsize=14, pad=15)
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.2)
        
        # 2. Bland-Altman plot
        ax2 = fig.add_subplot(gs[0, 2])
        mean_values = (df_matched['malcolm_fc_width'] + df_matched['fc_width_mm_cal_mid']) / 2
        diff_values = df_matched['difference']
        
        ax2.scatter(mean_values, diff_values, color=COLORS['primary'], alpha=0.6, s=40)
        
        # Mean difference and limits of agreement
        mean_diff = diff_values.mean()
        std_diff = diff_values.std()
        upper_limit = mean_diff + 1.96 * std_diff
        lower_limit = mean_diff - 1.96 * std_diff
        
        ax2.axhline(mean_diff, color=COLORS['secondary'], linestyle='-', linewidth=2,
                    label=f'Mean: {mean_diff:.3f}')
        ax2.axhline(upper_limit, color=COLORS['neutral'], linestyle='--', linewidth=1.5,
                    label=f'±1.96 SD: [{lower_limit:.3f}, {upper_limit:.3f}]')
        ax2.axhline(lower_limit, color=COLORS['neutral'], linestyle='--', linewidth=1.5)
        ax2.axhline(0, color='black', linestyle='-', alpha=0.3, linewidth=1)
        
        ax2.set_xlabel('Mean FC Width (mm)', fontsize=11)
        ax2.set_ylabel('Difference (mm)', fontsize=11)
        ax2.set_title('Bland-Altman Plot', fontsize=12, pad=15)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.2)
        
        # 3. Difference distribution
        ax3 = fig.add_subplot(gs[1, 2])
        ax3.hist(df_matched['difference'], bins=20, color=COLORS['tertiary'],
                 alpha=0.7, edgecolor='white', linewidth=1.5)
        ax3.axvline(0, color=COLORS['secondary'], linestyle='--', linewidth=2)
        ax3.set_xlabel('Difference (mm)', fontsize=11)
        ax3.set_ylabel('Frequency', fontsize=11)
        ax3.set_title('Distribution of Differences', fontsize=12, pad=15)
        ax3.grid(True, alpha=0.2, axis='y')
        
        # 4. Percent difference distribution
        ax4 = fig.add_subplot(gs[2, 2])
        ax4.hist(df_matched['percent_difference'], bins=20, color=COLORS['quaternary'],
                 alpha=0.7, edgecolor='white', linewidth=1.5)
        ax4.axvline(0, color=COLORS['secondary'], linestyle='--', linewidth=2)
        ax4.set_xlabel('Percent Difference (%)', fontsize=11)
        ax4.set_ylabel('Frequency', fontsize=11)
        ax4.set_title('Distribution of Percent Differences', fontsize=12, pad=15)
        ax4.grid(True, alpha=0.2, axis='y')
        
        # 5. By genus comparison
        ax5 = fig.add_subplot(gs[2, 0:2])
        genus_order = df_matched.groupby('genus')['difference'].median().sort_values().index
        
        # Create box plot
        box_plot = ax5.boxplot([df_matched[df_matched['genus'] == g]['difference'].values
                               for g in genus_order],
                              labels=genus_order, patch_artist=True)
        
        # Color boxes
        colors_cycle = [COLORS['primary'], COLORS['tertiary'], COLORS['quaternary'], COLORS['highlight']]
        for patch, color in zip(box_plot['boxes'], colors_cycle * (len(genus_order) // 4 + 1)):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax5.axhline(0, color=COLORS['secondary'], linestyle='--', alpha=0.7, linewidth=2)
        ax5.set_xlabel('Genus', fontsize=11)
        ax5.set_ylabel('Difference (mm)', fontsize=11)
        ax5.set_title('FC Width Differences by Genus', fontsize=12, pad=15)
        ax5.tick_params(axis='x', rotation=45)
        ax5.grid(True, alpha=0.2, axis='y')
        
        plt.suptitle('FC Width Comparison: Calibrated vs Malcolm Measurements',
                     fontsize=16, y=0.98)
        
        # Save plot
        plot_path = os.path.join(self.output_dir, 'fc_width_comparison_malcolm.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        
        return plot_path
    
    def generate_comparison_report(self, df_matched):
        """Generate detailed comparison report"""
        report_lines = []
        report_lines.append("="*60)
        report_lines.append("FC WIDTH COMPARISON REPORT - NEW CALIBRATION")
        report_lines.append("="*60)
        report_lines.append(f"\nAnalysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Overall statistics
        report_lines.append("\n## OVERALL STATISTICS")
        report_lines.append(f"Total matched samples: {len(df_matched)}")
        report_lines.append(f"Mean calibrated FC width: {df_matched['fc_width_mm_cal_mid'].mean():.3f} mm")
        report_lines.append(f"Mean Malcolm FC width: {df_matched['malcolm_fc_width'].mean():.3f} mm")
        report_lines.append(f"Mean difference: {df_matched['difference'].mean():.3f} mm")
        report_lines.append(f"Mean absolute error (MAE): {df_matched['abs_difference'].mean():.3f} mm")
        report_lines.append(f"Root mean square error (RMSE): {np.sqrt((df_matched['difference']**2).mean()):.3f} mm")
        report_lines.append(f"Mean percent difference: {df_matched['percent_difference'].mean():.1f}%")
        
        # Correlation
        corr = df_matched['malcolm_fc_width'].corr(df_matched['fc_width_mm_cal_mid'])
        report_lines.append(f"\nPearson correlation: {corr:.3f}")
        
        # By magnification
        if 'magnification_value' in df_matched.columns:
            report_lines.append("\n## BY MAGNIFICATION")
            for mag in sorted(df_matched['magnification_value'].unique()):
                mag_data = df_matched[df_matched['magnification_value'] == mag]
                report_lines.append(f"\n{mag}x (n={len(mag_data)}):")
                report_lines.append(f"  MAE: {mag_data['abs_difference'].mean():.3f} mm")
                report_lines.append(f"  Mean difference: {mag_data['difference'].mean():.3f} mm")
        
        # By genus
        report_lines.append("\n## BY GENUS")
        genus_stats = df_matched.groupby('genus').agg({
            'difference': ['mean', 'std', 'count'],
            'abs_difference': 'mean'
        }).round(3)
        
        for genus in genus_stats.index:
            n = genus_stats.loc[genus, ('difference', 'count')]
            if n >= 3:  # Only report genera with sufficient samples
                report_lines.append(f"\n{genus} (n={int(n)}):")
                report_lines.append(f"  Mean difference: {genus_stats.loc[genus, ('difference', 'mean')]:.3f} mm")
                report_lines.append(f"  MAE: {genus_stats.loc[genus, ('abs_difference', 'mean')]:.3f} mm")
        
        # Save report
        report_text = '\n'.join(report_lines)
        report_path = os.path.join(self.output_dir, 'fc_width_comparison_report.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(report_text)
        
        return report_path
    
    def run_comparison(self, calibrated_data_path, malcolm_excel_path):
        """Run complete Malcolm comparison analysis"""
        print("Reading calibrated data...")
        df_calibrated = pd.read_csv(calibrated_data_path)
        print(f"Loaded {len(df_calibrated)} calibrated samples")
        
        print("\nExtracting Malcolm data...")
        malcolm_data = self.extract_malcolm_data(malcolm_excel_path)
        
        if malcolm_data is None:
            print("Failed to extract Malcolm data")
            return None
        
        print("\nMatching datasets...")
        df_matched = self.match_with_malcolm(df_calibrated, malcolm_data)
        
        if len(df_matched) == 0:
            print("No matched samples found")
            return None
        
        print(f"Successfully matched {len(df_matched)} samples")
        
        # Save matched data
        matched_path = os.path.join(self.output_dir, "fc_width_matches_malcolm.csv")
        df_matched[['filename', 'species', 'genus', 'fc_width_mm_cal_mid',
                    'malcolm_fc_width', 'malcolm_species', 'difference',
                    'percent_difference', 'magnification_value']].to_csv(matched_path, index=False)
        print(f"\nSaved matched data to: {matched_path}")
        
        # Create plots
        print("\nGenerating comparison plots...")
        plot_path = self.create_comparison_plots(df_matched)
        print(f"Saved plot to: {plot_path}")
        
        # Generate report
        print("\nGenerating comparison report...")
        report_path = self.generate_comparison_report(df_matched)
        print(f"Saved report to: {report_path}")
        
        return {
            'matched_data': df_matched,
            'plot': plot_path,
            'report': report_path,
            'data_file': matched_path
        }


def main():
    """Main function to run Malcolm comparison"""
    # Set paths - adjust these according to your actual directory structure
    base_path = "/content/drive/MyDrive/d2_project716/dataset"
    
    # Initialize comparison
    comparison = MalcolmComparison(base_path)
    
    # Run comparison
    calibrated_data_path = os.path.join(base_path, "shape_analysis_result725/dataset/shape_analysis_phase1_calibrated_sensitivity.csv")
    malcolm_excel_path = os.path.join(base_path, "The_Greenwood_Collection.Inventory.xlsx")
    
    results = comparison.run_comparison(calibrated_data_path, malcolm_excel_path)
    
    if results:
        print("\n✅ Malcolm comparison analysis completed successfully!")
        print(f"Results saved to: {comparison.output_dir}")
    else:
        print("\n❌ Malcolm comparison analysis failed!")


if __name__ == "__main__":
    main()