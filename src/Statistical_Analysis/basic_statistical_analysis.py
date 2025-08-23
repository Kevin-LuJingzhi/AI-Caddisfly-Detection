# -*- coding: utf-8 -*-
"""
Basic Statistical Analysis for Shape Metrics
Non-parametric tests for species, genus, and family comparisons
Part of the Statistical_Analysis module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import os
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# Set professional style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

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

# Set font parameters
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16
})


class BasicStatisticalAnalysis:
    """Class for basic statistical analysis of shape metrics"""
    
    def __init__(self, base_path):
        self.base_path = base_path
        self.output_dir = os.path.join(base_path, "Statistical_Analysis", "basic_statistics")
        self.figures_dir = os.path.join(self.output_dir, "figures")
        self.tables_dir = os.path.join(self.output_dir, "tables")
        
        # Create directories
        for dir_path in [self.output_dir, self.figures_dir, self.tables_dir]:
            os.makedirs(dir_path, exist_ok=True)
    
    def prepare_data(self, df):
        """Prepare data for analysis"""
        print("="*60)
        print("Data Preparation")
        print("="*60)
        
        # Create a copy
        df_clean = df.copy()
        
        # Use calibrated FC width
        if 'fc_width_mm_cal_mid' in df_clean.columns:
            df_clean['fc_width_mm_final'] = df_clean['fc_width_mm_cal_mid']
        elif 'fc_width_mm_calibrated' in df_clean.columns:
            df_clean['fc_width_mm_final'] = df_clean['fc_width_mm_calibrated']
        else:
            df_clean['fc_width_mm_final'] = df_clean['fc_width_mm']
        
        # Filter out samples with missing critical data
        initial_count = len(df_clean)
        required_cols = ['fc_width_mm_final', 'circularity', 'genus', 'species']
        
        # Check which columns exist
        existing_cols = [col for col in required_cols if col in df_clean.columns]
        missing_cols = [col for col in required_cols if col not in df_clean.columns]
        
        if missing_cols:
            print(f"Warning: Missing columns: {missing_cols}")
        
        df_clean = df_clean.dropna(subset=existing_cols)
        final_count = len(df_clean)
        
        print(f"Initial samples: {initial_count}")
        print(f"After removing missing data: {final_count}")
        print(f"Removed: {initial_count - final_count} samples")
        
        # Summary statistics
        print(f"\nData summary:")
        print(f"  Species: {df_clean['species'].nunique()}")
        print(f"  Genera: {df_clean['genus'].nunique()}")
        if 'family' in df_clean.columns:
            print(f"  Families: {df_clean['family'].nunique()}")
        
        return df_clean
    
    def perform_kruskal_wallis_tests(self, df, metrics, grouping_var='genus'):
        """Perform Kruskal-Wallis tests for each metric"""
        print(f"\n{'='*60}")
        print(f"Kruskal-Wallis Tests by {grouping_var.capitalize()}")
        print(f"{'='*60}")
        
        results = {}
        
        for metric in metrics:
            if metric not in df.columns:
                print(f"\n{metric}: Column not found, skipping...")
                continue
            
            # Get groups with at least 3 samples
            group_counts = df.groupby(grouping_var)[metric].count()
            valid_groups = group_counts[group_counts >= 3].index
            
            if len(valid_groups) < 2:
                print(f"\n{metric}: Not enough groups with n≥3")
                continue
            
            # Prepare data for test
            groups = []
            group_names = []
            
            for group in valid_groups:
                group_data = df[df[grouping_var] == group][metric].dropna()
                if len(group_data) >= 3:
                    groups.append(group_data.values)
                    group_names.append(group)
            
            if len(groups) >= 2:
                # Perform Kruskal-Wallis test
                h_stat, p_value = kruskal(*groups)
                
                # Effect size (eta-squared)
                n_total = sum(len(g) for g in groups)
                eta_squared = max(0, (h_stat - len(groups) + 1) / (n_total - len(groups)))
                
                results[metric] = {
                    'statistic': h_stat,
                    'p_value': p_value,
                    'n_groups': len(groups),
                    'n_total': n_total,
                    'eta_squared': eta_squared,
                    'groups': group_names
                }
                
                print(f"\n{metric}:")
                print(f"  H-statistic: {h_stat:.3f}")
                print(f"  p-value: {p_value:.4f}")
                print(f"  Effect size (η²): {eta_squared:.3f}")
                print(f"  Groups compared: {len(groups)}")
                print(f"  Significance: {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
        
        return results
    
    def perform_pairwise_comparisons(self, df, metric, grouping_var='genus', alpha=0.05):
        """Perform pairwise Mann-Whitney U tests with multiple comparison correction"""
        # Get groups with sufficient samples
        group_counts = df.groupby(grouping_var)[metric].count()
        valid_groups = group_counts[group_counts >= 3].index.tolist()
        
        if len(valid_groups) < 2:
            return None
        
        # Perform pairwise comparisons
        pairs = list(combinations(valid_groups, 2))
        p_values = []
        statistics = []
        effect_sizes = []
        
        for group1, group2 in pairs:
            data1 = df[df[grouping_var] == group1][metric].dropna()
            data2 = df[df[grouping_var] == group2][metric].dropna()
            
            stat, p = mannwhitneyu(data1, data2, alternative='two-sided')
            
            # Calculate effect size (r = Z / sqrt(N))
            n1, n2 = len(data1), len(data2)
            z = stats.norm.ppf(1 - p/2)  # Convert p-value to z-score
            r = abs(z) / np.sqrt(n1 + n2)
            
            statistics.append(stat)
            p_values.append(p)
            effect_sizes.append(r)
        
        # Apply multiple comparison correction (FDR)
        if p_values:
            rejected, p_adjusted, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')
        else:
            return None
        
        # Create results DataFrame
        pairwise_results = pd.DataFrame({
            'Group1': [p[0] for p in pairs],
            'Group2': [p[1] for p in pairs],
            'Statistic': statistics,
            'p_value': p_values,
            'p_adjusted': p_adjusted,
            'Effect_size_r': effect_sizes,
            'Significant': rejected
        })
        
        return pairwise_results
    
    def create_shape_metrics_plot(self, df, metrics):
        """Create violin plots for shape metrics by genus"""
        print("\nCreating shape metrics visualization...")
        
        # Filter for valid genera
        genus_counts = df['genus'].value_counts()
        valid_genera = genus_counts[genus_counts >= 5].index
        df_filtered = df[df['genus'].isin(valid_genera)]
        
        print(f"Showing {len(valid_genera)} genera with n≥5")
        
        # Create figure
        n_metrics = len(metrics)
        n_cols = 2
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 6*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, metric in enumerate(metrics):
            if metric not in df.columns:
                continue
            
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            # Create violin plot
            data_to_plot = []
            labels = []
            
            for genus in sorted(valid_genera):
                genus_data = df_filtered[df_filtered['genus'] == genus][metric].dropna()
                if len(genus_data) > 0:
                    data_to_plot.append(genus_data.values)
                    labels.append(f"{genus}\n(n={len(genus_data)})")
            
            if data_to_plot:
                parts = ax.violinplot(data_to_plot, positions=range(len(labels)),
                                     showmeans=True, showextrema=True, showmedians=True)
                
                # Customize colors
                colors = sns.color_palette("husl", len(labels))
                for pc, color in zip(parts['bodies'], colors):
                    pc.set_facecolor(color)
                    pc.set_alpha(0.7)
                    pc.set_edgecolor('black')
                    pc.set_linewidth(1)
                
                # Customize other elements
                for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
                    if partname in parts:
                        vp = parts[partname]
                        vp.set_edgecolor('black')
                        vp.set_linewidth(1.5)
                
                # Labels and formatting
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha='right')
                ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
                ax.set_title(f'{metric.replace("_", " ").title()} by Genus', fontsize=14, pad=15)
                ax.grid(True, alpha=0.2, axis='y')
                
                # Add y-axis margin
                y_data = [item for sublist in data_to_plot for item in sublist]
                if y_data:
                    y_margin = (max(y_data) - min(y_data)) * 0.15
                    ax.set_ylim(min(y_data) - y_margin, max(y_data) + y_margin)
        
        # Remove empty subplots
        for idx in range(n_metrics, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            fig.delaxes(axes[row, col])
        
        plt.suptitle('Shape Metrics Distribution by Genus', fontsize=16, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        # Save
        plot_path = os.path.join(self.figures_dir, 'shape_metrics_by_genus.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✓ Shape metrics plot saved to: {plot_path}")
        
        return plot_path
    
    def create_correlation_matrix(self, df, metrics):
        """Create correlation matrix heatmap"""
        print("\nCreating correlation matrix...")
        
        # Filter metrics that exist
        existing_metrics = [m for m in metrics if m in df.columns]
        
        # Calculate correlation
        corr_data = df[existing_metrics].corr()
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_data, dtype=bool), k=1)
        sns.heatmap(corr_data, mask=mask, annot=True, fmt='.2f',
                    cmap='coolwarm', center=0, square=True,
                    linewidths=1, cbar_kws={"shrink": .8},
                    vmin=-1, vmax=1, ax=ax)
        
        # Labels
        ax.set_title('Shape Metrics Correlation Matrix', fontsize=16, pad=20)
        
        # Save
        plot_path = os.path.join(self.figures_dir, 'correlation_matrix.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✓ Correlation matrix saved to: {plot_path}")
        
        return plot_path
    
    def create_pca_analysis(self, df, metrics):
        """Create PCA analysis plot"""
        print("\nCreating PCA analysis...")
        
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        
        # Filter metrics that exist
        existing_metrics = [m for m in metrics if m in df.columns]
        
        # Prepare data
        df_pca = df[existing_metrics + ['genus']].dropna()
        
        if len(df_pca) < 10:
            print("Not enough data for PCA analysis")
            return None
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_pca[existing_metrics])
        
        # Perform PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot 1: PCA scatter
        genera = df_pca['genus'].value_counts().index
        # Limit colors if too many genera
        if len(genera) > 20:
            genera = df_pca['genus'].value_counts().head(20).index
            colors = sns.color_palette('husl', 20)
            print(f"Showing top 20 genera (out of {df_pca['genus'].nunique()}) for clarity")
        else:
            colors = sns.color_palette('husl', len(genera))
        
        for i, genus in enumerate(genera):
            mask = df_pca['genus'] == genus
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       label=genus, color=colors[i], alpha=0.6, s=60,
                       edgecolors='white', linewidth=1)
        
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=12)
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=12)
        ax1.set_title('PCA of Shape Metrics', fontsize=14, pad=15)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.2)
        
        # Plot 2: Scree plot
        pc_labels = [f'PC{i+1}' for i in range(min(6, len(existing_metrics)))]
        explained_var = pca.explained_variance_ratio_[:len(pc_labels)]
        
        bars = ax2.bar(range(len(pc_labels)), explained_var * 100,
                       color=COLORS['primary'], alpha=0.7)
        
        # Add cumulative variance
        cumvar = np.cumsum(explained_var) * 100
        ax2.plot(range(len(pc_labels)), cumvar, 'o-', color=COLORS['secondary'],
                linewidth=2, markersize=8, label='Cumulative')
        
        # Add value labels
        for i, (bar, var) in enumerate(zip(bars, explained_var)):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{var*100:.1f}%', ha='center', va='bottom', fontsize=10)
        
        ax2.set_xticks(range(len(pc_labels)))
        ax2.set_xticklabels(pc_labels)
        ax2.set_ylabel('Variance Explained (%)', fontsize=12)
        ax2.set_title('Scree Plot', fontsize=14, pad=15)
        ax2.legend()
        ax2.grid(True, alpha=0.2, axis='y')
        
        plt.suptitle('Principal Component Analysis', fontsize=16, y=0.98)
        plt.tight_layout()
        
        # Save
        plot_path = os.path.join(self.figures_dir, 'pca_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✓ PCA analysis saved to: {plot_path}")
        
        return plot_path
    
    def generate_summary_tables(self, df, kw_results):
        """Generate summary statistics tables"""
        print("\nGenerating summary tables...")
        
        # 1. Genus summary statistics
        genus_summary = []
        
        metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
                   'solidity', 'extent', 'normalized_minor_axis']
        
        for genus in df['genus'].value_counts().head(20).index:
            genus_data = df[df['genus'] == genus]
            
            if len(genus_data) >= 3:
                summary_row = {
                    'genus': genus,
                    'n_samples': len(genus_data),
                    'n_species': genus_data['species'].nunique()
                }
                
                # Add statistics for each metric
                for metric in metrics:
                    if metric in genus_data.columns:
                        metric_data = genus_data[metric].dropna()
                        if len(metric_data) > 0:
                            summary_row[f'{metric}_mean'] = metric_data.mean()
                            summary_row[f'{metric}_std'] = metric_data.std()
                            summary_row[f'{metric}_median'] = metric_data.median()
                
                genus_summary.append(summary_row)
        
        genus_summary_df = pd.DataFrame(genus_summary)
        genus_summary_df = genus_summary_df.round(3)
        
        # Save
        genus_file = os.path.join(self.tables_dir, 'genus_summary_statistics.csv')
        genus_summary_df.to_csv(genus_file, index=False)
        print(f"✓ Genus summary saved to: {genus_file}")
        
        # 2. Statistical tests summary
        test_summary = []
        
        for grouping, results in kw_results.items():
            for metric, result in results.items():
                test_summary.append({
                    'grouping': grouping,
                    'metric': metric,
                    'h_statistic': result['statistic'],
                    'p_value': result['p_value'],
                    'eta_squared': result['eta_squared'],
                    'n_groups': result['n_groups'],
                    'n_total': result['n_total'],
                    'significance': '***' if result['p_value'] < 0.001 else
                                   '**' if result['p_value'] < 0.01 else
                                   '*' if result['p_value'] < 0.05 else 'ns'
                })
        
        if test_summary:
            test_summary_df = pd.DataFrame(test_summary)
            test_summary_df = test_summary_df.round(4)
            
            test_file = os.path.join(self.tables_dir, 'statistical_tests_summary.csv')
            test_summary_df.to_csv(test_file, index=False)
            print(f"✓ Statistical tests summary saved to: {test_file}")
        
        return genus_summary_df
    
    def generate_report(self, df, kw_results):
        """Generate comprehensive statistical report"""
        report_lines = []
        report_lines.append("="*60)
        report_lines.append("BASIC STATISTICAL ANALYSIS REPORT")
        report_lines.append("="*60)
        report_lines.append(f"\nAnalysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Dataset overview
        report_lines.append("\n## DATASET OVERVIEW")
        report_lines.append(f"Total samples: {len(df)}")
        report_lines.append(f"Number of species: {df['species'].nunique()}")
        report_lines.append(f"Number of genera: {df['genus'].nunique()}")
        if 'family' in df.columns:
            report_lines.append(f"Number of families: {df['family'].nunique()}")
        
        # Significant findings
        report_lines.append("\n## SIGNIFICANT FINDINGS")
        for grouping, results in kw_results.items():
            sig_findings = [(metric, res) for metric, res in results.items()
                           if res['p_value'] < 0.05]
            
            if sig_findings:
                report_lines.append(f"\n{grouping.upper()} level:")
                for metric, res in sig_findings:
                    report_lines.append(f"  - {metric}: p = {res['p_value']:.4f}, η² = {res['eta_squared']:.3f}")
        
        # Save report
        report_text = '\n'.join(report_lines)
        report_path = os.path.join(self.output_dir, 'statistical_analysis_report.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(f"\n✓ Statistical report saved to: {report_path}")
        
        return report_path
    
    def run_analysis(self, data_path):
        """Run complete basic statistical analysis"""
        print("="*60)
        print("BASIC STATISTICAL ANALYSIS OF SHAPE METRICS")
        print("="*60)
        
        # Load data
        print(f"\nLoading data: {data_path}")
        df = pd.read_csv(data_path)
        
        # Prepare data
        df_clean = self.prepare_data(df)
        
        # Define metrics
        shape_metrics = ['circularity', 'eccentricity', 'solidity', 'extent', 'normalized_minor_axis']
        all_metrics = ['fc_width_mm_final'] + shape_metrics
        
        # Remove metrics that don't exist
        existing_metrics = [m for m in all_metrics if m in df_clean.columns]
        
        # Perform Kruskal-Wallis tests
        kw_results = {}
        
        # By genus
        kw_results['genus'] = self.perform_kruskal_wallis_tests(df_clean, existing_metrics, 'genus')
        
        # By species (if enough)
        species_counts = df_clean['species'].value_counts()
        if len(species_counts[species_counts >= 3]) >= 3:
            kw_results['species'] = self.perform_kruskal_wallis_tests(df_clean, existing_metrics, 'species')
        
        # By family (if exists and enough)
        if 'family' in df_clean.columns:
            family_counts = df_clean['family'].value_counts()
            if len(family_counts[family_counts >= 5]) >= 3:
                kw_results['family'] = self.perform_kruskal_wallis_tests(df_clean, existing_metrics, 'family')
        
        # Perform pairwise comparisons for significant results
        print("\n" + "="*60)
        print("POST-HOC PAIRWISE COMPARISONS")
        print("="*60)
        
        pairwise_results = {}
        
        for metric in existing_metrics:
            if metric in kw_results.get('genus', {}) and kw_results['genus'][metric]['p_value'] < 0.05:
                print(f"\nPairwise comparisons for {metric} by genus:")
                pairwise = self.perform_pairwise_comparisons(df_clean, metric, 'genus')
                
                if pairwise is not None:
                    pairwise_results[f'{metric}_genus'] = pairwise
                    
                    # Save pairwise results
                    pairwise_file = os.path.join(self.tables_dir, f'pairwise_comparisons_{metric}_genus.csv')
                    pairwise.to_csv(pairwise_file, index=False)
                    
                    # Show top significant pairs
                    sig_pairs = pairwise[pairwise['Significant']]
                    if len(sig_pairs) > 0:
                        print(f"  Found {len(sig_pairs)} significant pairwise differences")
        
        # Create visualizations
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        # Shape metrics plot
        self.create_shape_metrics_plot(df_clean, shape_metrics)
        
        # Correlation matrix
        self.create_correlation_matrix(df_clean, existing_metrics)
        
        # PCA analysis
        self.create_pca_analysis(df_clean, existing_metrics)
        
        # Generate summary tables
        self.generate_summary_tables(df_clean, kw_results)
        
        # Generate report
        self.generate_report(df_clean, kw_results)
        
        print("\n" + "="*60)
        print("✅ BASIC STATISTICAL ANALYSIS COMPLETE!")
        print("="*60)
        print(f"\nResults saved to: {self.output_dir}")
        
        return {
            'data': df_clean,
            'kw_results': kw_results,
            'pairwise_results': pairwise_results
        }


def main():
    """Main function"""
    # Set paths - adjust according to your directory structure
    base_path = "/content/drive/MyDrive/d2_project716/dataset"
    data_path = os.path.join(base_path, "shape_analysis_result725/dataset/shape_analysis_phase1_calibrated_sensitivity.csv")
    
    # Initialize analysis
    analyzer = BasicStatisticalAnalysis(base_path)
    
    # Run analysis
    results = analyzer.run_analysis(data_path)
    
    print("\n✅ Basic statistical analysis completed successfully!")
    print(f"Results saved to: {analyzer.output_dir}")


if __name__ == "__main__":
    main()