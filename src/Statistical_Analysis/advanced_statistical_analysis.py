# -*- coding: utf-8 -*-
"""
Advanced Statistical Analysis for Caddisfly Shape Morphology
This module performs comprehensive statistical analyses including:
- Multi-level statistical tests (species, genus, family)
- Species morphological profiles and visualization
- Hierarchical clustering analysis
- Principal Component Analysis (PCA) with morphospace visualization
- Magnification effect analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings('ignore')

# Set global plot style for publication quality
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

# Global settings
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# Professional color schemes
PALETTE = {
    'primary': '#2E86AB',    # Blue
    'secondary': '#A23B72',  # Purple
    'accent': '#F18F01',     # Orange
    'success': '#27AE60',    # Green
    'danger': '#E74C3C',     # Red
    'neutral': '#95A5A6'     # Gray
}

def create_output_directories(base_path):
    """
    Create organized directory structure for advanced analyses
    
    Parameters:
    -----------
    base_path : str
        Base path for output directories
        
    Returns:
    --------
    dict : Dictionary containing paths to created directories
    """
    directories = {
        'multi_level': os.path.join(base_path, "06_multi_level_statistics"),
        'species_profiles': os.path.join(base_path, "07_species_profiles"),
        'magnification': os.path.join(base_path, "08_magnification_analysis"),
        'clustering': os.path.join(base_path, "09_clustering_analysis")
    }
    
    for name, path in directories.items():
        os.makedirs(path, exist_ok=True)
        print(f"✓ Created: {path}")
    
    return directories

def perform_multi_level_statistics(df, output_dir):
    """
    Perform Kruskal-Wallis tests at multiple taxonomic levels with proper sample size requirements
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
        
    Returns:
    --------
    pandas.DataFrame : Results of multi-level statistical tests
    """
    print("\n" + "="*60)
    print("Multi-level Statistical Analysis")
    print("="*60)
    
    # Define metrics
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]
    
    # Define grouping levels with sample size requirements
    levels = {
        'species': {'min_n': 3, 'min_groups': 3},
        'genus': {'min_n': 5, 'min_groups': 3},
        'family': {'min_n': 10, 'min_groups': 2}
    }
    
    all_results = []
    
    for level, requirements in levels.items():
        if level not in df.columns:
            print(f"\n{level.upper()} LEVEL: Column not found, skipping...")
            continue
            
        print(f"\n{level.upper()} LEVEL ANALYSIS")
        print("-"*40)
        
        # Filter groups meeting sample size requirements
        group_counts = df[level].value_counts()
        valid_groups = group_counts[group_counts >= requirements['min_n']].index
        
        if len(valid_groups) < requirements['min_groups']:
            print(f"Not enough {level}s with n≥{requirements['min_n']} "
                  f"(found {len(valid_groups)}, need {requirements['min_groups']})")
            continue
            
        # Filter data
        df_level = df[df[level].isin(valid_groups)]
        print(f"Testing {len(valid_groups)} {level}s with {len(df_level)} total samples")
        
        for metric in metrics:
            # Prepare groups for testing
            groups = []
            group_names = []
            
            for group in valid_groups:
                group_data = df_level[df_level[level] == group][metric].dropna()
                if len(group_data) >= requirements['min_n']:
                    groups.append(group_data.values)
                    group_names.append(group)
            
            if len(groups) >= requirements['min_groups']:
                # Perform Kruskal-Wallis test
                h_stat, p_value = kruskal(*groups)
                
                # Calculate effect size (epsilon squared)
                n_total = sum(len(g) for g in groups)
                k = len(groups)
                epsilon_squared = max(0, (h_stat - k + 1) / (n_total - k))
                
                # Determine effect size magnitude
                if epsilon_squared > 0.14:
                    effect_magnitude = 'large'
                elif epsilon_squared > 0.06:
                    effect_magnitude = 'medium'
                else:
                    effect_magnitude = 'small'
                
                # Store result
                result = {
                    'level': level,
                    'metric': metric,
                    'n_groups': len(groups),
                    'n_samples': n_total,
                    'h_statistic': h_stat,
                    'p_value': p_value,
                    'epsilon_squared': epsilon_squared,
                    'significant': p_value < 0.05,
                    'effect_size': effect_magnitude
                }
                all_results.append(result)
                
                print(f"  {metric}: H={h_stat:.3f}, p={p_value:.4f}, "
                      f"ε²={epsilon_squared:.3f} ({effect_magnitude})")
    
    # Convert to DataFrame and save
    results_df = pd.DataFrame(all_results)
    output_file = os.path.join(output_dir, 'multi_level_statistics.csv')
    results_df.to_csv(output_file, index=False)
    print(f"\n✓ Multi-level statistics saved to: {output_file}")
    
    # Create visualization
    create_multi_level_visualization(results_df, output_dir)
    
    return results_df

def create_multi_level_visualization(results_df, output_dir):
    """Create visualization for multi-level statistical results"""
    if results_df.empty:
        print("No results to visualize for multi-level statistics")
        return
    
    levels = results_df['level'].unique()
    fig, axes = plt.subplots(1, len(levels), figsize=(6*len(levels), 8))
    
    if len(levels) == 1:
        axes = [axes]
    
    for idx, (level, ax) in enumerate(zip(levels, axes)):
        level_data = results_df[results_df['level'] == level]
        
        if level_data.empty:
            continue
        
        # Create bar plot for effect sizes
        metrics = level_data['metric'].values
        effect_sizes = level_data['epsilon_squared'].values
        p_values = level_data['p_value'].values
        
        y_pos = np.arange(len(metrics))
        bars = ax.barh(y_pos, effect_sizes,
                       color=[PALETTE['success'] if p < 0.001 else
                              PALETTE['primary'] if p < 0.01 else
                              PALETTE['accent'] if p < 0.05 else
                              PALETTE['neutral']
                              for p in p_values])
        
        # Add significance indicators
        for i, (effect, p) in enumerate(zip(effect_sizes, p_values)):
            stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            ax.text(effect + 0.005, i, stars, va='center', fontweight='bold')
        
        # Formatting
        ax.set_yticks(y_pos)
        ax.set_yticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.set_xlabel('Effect Size (ε²)', fontweight='bold')
        ax.set_title(f'{level.capitalize()} Level', fontsize=14, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add effect size guidelines
        ax.axvline(0.06, color='gray', linestyle='--', alpha=0.5, label='Medium')
        ax.axvline(0.14, color='gray', linestyle=':', alpha=0.5, label='Large')
        
        if idx == 0:
            ax.legend(loc='lower right')
    
    plt.suptitle('Multi-level Statistical Tests: Effect Sizes',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'multi_level_effect_sizes.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Multi-level visualization saved to: {output_file}")

def create_species_morphological_profiles(df, output_dir):
    """
    Create detailed morphological profiles for each species
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
        
    Returns:
    --------
    pandas.DataFrame : Species morphological profiles
    """
    print("\n" + "="*60)
    print("Creating Species Morphological Profiles")
    print("="*60)
    
    # Filter species with at least 3 samples
    species_counts = df['species'].value_counts()
    valid_species = species_counts[species_counts >= 3].index
    
    print(f"Creating profiles for {len(valid_species)} species")
    
    # Metrics to analyze
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]
    
    profiles = []
    
    for species in valid_species:
        species_data = df[df['species'] == species]
        
        profile = {
            'species': species,
            'genus': species_data['genus'].iloc[0] if 'genus' in species_data.columns else 'Unknown',
            'family': species_data['family'].iloc[0] if 'family' in species_data.columns else 'Unknown',
            'n_samples': len(species_data)
        }
        
        # Calculate statistics for each metric
        for metric in metrics:
            values = species_data[metric].dropna()
            if len(values) > 0:
                profile[f'{metric}_mean'] = values.mean()
                profile[f'{metric}_std'] = values.std()
                profile[f'{metric}_median'] = values.median()
                profile[f'{metric}_q1'] = values.quantile(0.25)
                profile[f'{metric}_q3'] = values.quantile(0.75)
                profile[f'{metric}_cv'] = values.std() / values.mean() if values.mean() != 0 else 0
        
        profiles.append(profile)
    
    # Create DataFrame and save
    profiles_df = pd.DataFrame(profiles)
    output_file = os.path.join(output_dir, 'species_morphological_profiles.csv')
    profiles_df.to_csv(output_file, index=False)
    print(f"✓ Species profiles saved to: {output_file}")
    
    # Create visualization
    create_species_radar_plots(profiles_df, df, output_dir)
    
    return profiles_df

def create_species_radar_plots(profiles_df, df, output_dir):
    """Create radar plots for top species"""
    # Select top 12 species by sample size
    top_species = profiles_df.nlargest(12, 'n_samples')
    
    if len(top_species) == 0:
        print("No species data to create radar plots")
        return
    
    # Create figure with subplots
    n_species = len(top_species)
    n_cols = 3
    n_rows = (n_species + n_cols - 1) // n_cols
    
    fig = plt.figure(figsize=(20, 5*n_rows))
    
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    metric_names = ['FC Width\n(mm)', 'Circularity', 'Eccentricity',
                    'Solidity', 'Extent', 'Norm.\nMinor Axis']
    
    # Filter existing metrics
    existing_metrics = [m for m in metrics if f'{m}_mean' in top_species.columns]
    existing_names = [metric_names[i] for i, m in enumerate(metrics) if m in existing_metrics]
    
    for idx, (_, species_info) in enumerate(top_species.iterrows()):
        # Create radar plot
        ax = plt.subplot(n_rows, n_cols, idx + 1, projection='polar')
        
        species = species_info['species']
        
        # Prepare angles
        angles = np.linspace(0, 2 * np.pi, len(existing_metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        # Normalize values to 0-1 for radar plot
        values = []
        for metric in existing_metrics:
            # Get all values for normalization
            all_values = profiles_df[f'{metric}_mean'].dropna()
            
            if len(all_values) > 0:
                metric_min = all_values.min()
                metric_max = all_values.max()
                species_value = species_info[f'{metric}_mean']
                
                if metric_max > metric_min:
                    normalized = (species_value - metric_min) / (metric_max - metric_min)
                else:
                    normalized = 0.5
                values.append(normalized)
            else:
                values.append(0.5)
        
        values += values[:1]
        
        # Plot
        ax.plot(angles, values, 'o-', linewidth=2, color=PALETTE['primary'])
        ax.fill(angles, values, alpha=0.25, color=PALETTE['primary'])
        
        # Customize
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(existing_names, size=9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8'], size=8)
        ax.grid(True, alpha=0.3)
        
        # Title with info
        genus = species_info.get('genus', 'Unknown')
        n_samples = species_info['n_samples']
        title = f"{species}\n({genus})\nn={n_samples}"
        ax.set_title(title, fontsize=11, fontweight='bold', pad=20)
    
    plt.suptitle('Species Morphological Profiles', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'species_morphological_radar_plots.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Species radar plots saved to: {output_file}")

def perform_hierarchical_clustering(df, output_dir):
    """
    Perform hierarchical clustering based on morphological similarity
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
        
    Returns:
    --------
    tuple : (linkage_matrix, cluster_df)
    """
    print("\n" + "="*60)
    print("Hierarchical Clustering Analysis")
    print("="*60)
    
    # Prepare data using species means
    species_counts = df['species'].value_counts()
    valid_species = species_counts[species_counts >= 3].index
    
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]
    
    if len(metrics) < 2:
        print("Not enough metrics for clustering analysis")
        return None, None
    
    # Calculate species means
    species_means = []
    species_labels = []
    genus_labels = []
    
    for species in valid_species:
        species_data = df[df['species'] == species]
        means = []
        
        all_valid = True
        for metric in metrics:
            mean_val = species_data[metric].mean()
            if pd.isna(mean_val):
                all_valid = False
                break
            means.append(mean_val)
        
        if all_valid:
            species_means.append(means)
            species_labels.append(species)
            genus_labels.append(species_data['genus'].iloc[0] if 'genus' in species_data.columns else 'Unknown')
    
    if len(species_means) < 3:
        print("Not enough species with complete data for clustering")
        return None, None
    
    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(species_means)
    
    # Perform clustering
    linkage_matrix = linkage(X_scaled, method='ward')
    
    # Create dendrogram
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Color by genus
    unique_genera = list(set(genus_labels))
    genus_colors = dict(zip(unique_genera, sns.color_palette('husl', len(unique_genera))))
    
    # Create dendrogram
    dend = dendrogram(linkage_matrix,
                      labels=species_labels,
                      ax=ax,
                      leaf_rotation=90,
                      leaf_font_size=10)
    
    # Color labels by genus
    ax_labels = ax.get_xmajorticklabels()
    for label in ax_labels:
        species_name = label.get_text()
        if species_name in species_labels:
            idx = species_labels.index(species_name)
            genus = genus_labels[idx]
            if genus in genus_colors:
                label.set_color(genus_colors[genus])
    
    ax.set_xlabel('Species', fontweight='bold', fontsize=12)
    ax.set_ylabel('Distance', fontweight='bold', fontsize=12)
    ax.set_title('Hierarchical Clustering of Species Based on Morphology',
                 fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add genus color legend
    from matplotlib.patches import Rectangle
    legend_elements = [Rectangle((0,0),1,1, facecolor=color, label=genus)
                      for genus, color in genus_colors.items()]
    ax.legend(handles=legend_elements, loc='upper right',
             bbox_to_anchor=(1.15, 1), title='Genus')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'species_clustering_dendrogram.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Dendrogram saved to: {output_file}")
    
    # Save cluster assignments
    n_clusters = min(5, len(species_labels) // 3)  # Adaptive number of clusters
    if n_clusters >= 2:
        clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
        
        cluster_df = pd.DataFrame({
            'species': species_labels,
            'genus': genus_labels,
            'cluster': clusters
        })
        
        output_file = os.path.join(output_dir, 'species_clusters.csv')
        cluster_df.to_csv(output_file, index=False)
        print(f"✓ Cluster assignments saved to: {output_file}")
        
        return linkage_matrix, cluster_df
    
    return linkage_matrix, None

def create_morphospace_visualization(df, output_dir):
    """
    Create morphospace visualization using PCA
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
    """
    print("\n" + "="*60)
    print("Creating Morphospace Visualization")
    print("="*60)
    
    # Prepare data
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]
    
    if len(metrics) < 2:
        print("Not enough metrics for PCA visualization")
        return
    
    # Remove missing values
    required_cols = metrics + ['species', 'genus']
    if 'family' in df.columns:
        required_cols.append('family')
    
    df_clean = df[required_cols].dropna(subset=metrics)
    
    if len(df_clean) < 10:
        print("Not enough complete cases for PCA")
        return
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[metrics])
    
    # PCA
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Colored by genus
    ax1 = axes[0]
    genera = df_clean['genus'].value_counts().head(10).index
    colors = sns.color_palette('husl', len(genera))
    genus_colors = dict(zip(genera, colors))
    
    for genus in genera:
        mask = df_clean['genus'] == genus
        ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   label=genus, color=genus_colors[genus],
                   alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
    
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold')
    ax1.set_title('Morphospace by Genus', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Colored by family or show loadings
    ax2 = axes[1]
    if 'family' in df_clean.columns:
        families = df_clean['family'].dropna().value_counts().head(8).index
        family_colors = dict(zip(families, sns.color_palette('Set2', len(families))))
        
        for family in families:
            mask = df_clean['family'] == family
            ax2.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       label=family, color=family_colors[family],
                       alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold')
        ax2.set_title('Morphospace by Family', fontsize=14, fontweight='bold')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    else:
        # Show loadings if no family data
        for i, metric in enumerate(metrics):
            ax2.arrow(0, 0, pca.components_[0, i]*3, pca.components_[1, i]*3,
                     head_width=0.1, head_length=0.1, fc='black', ec='black')
            ax2.text(pca.components_[0, i]*3.5, pca.components_[1, i]*3.5,
                    metric.replace('_', ' ').title(), fontsize=10, ha='center')
        
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold')
        ax2.set_title('PCA Loadings', fontsize=14, fontweight='bold')
        ax2.set_xlim(-4, 4)
        ax2.set_ylim(-4, 4)
    
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Morphological Space Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'morphospace_pca.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Morphospace visualization saved to: {output_file}")
    
    # Save PCA loadings
    n_components = min(3, len(metrics))
    loadings_df = pd.DataFrame(
        pca.components_[:n_components].T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=metrics
    )
    
    # Save explained variance
    variance_df = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(n_components)],
        'explained_variance_ratio': pca.explained_variance_ratio_[:n_components],
        'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_[:n_components])
    })
    
    loadings_file = os.path.join(output_dir, 'pca_loadings.csv')
    loadings_df.to_csv(loadings_file)
    print(f"✓ PCA loadings saved to: {loadings_file}")
    
    variance_file = os.path.join(output_dir, 'pca_explained_variance.csv')
    variance_df.to_csv(variance_file, index=False)
    print(f"✓ PCA variance explained saved to: {variance_file}")

def analyze_magnification_effects(df, output_dir):
    """
    Analyze the effect of magnification on measurements
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
    """
    print("\n" + "="*60)
    print("Magnification Effect Analysis")
    print("="*60)
    
    if 'magnification_value' not in df.columns:
        print("No magnification data available")
        return
    
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]
    
    # Get unique magnifications
    magnifications = sorted(df['magnification_value'].dropna().unique())
    
    print(f"Analyzing {len(magnifications)} magnification levels")
    
    # 1. Correlation analysis
    correlations = {}
    for metric in metrics:
        valid_data = df[[metric, 'magnification_value']].dropna()
        if len(valid_data) > 10:
            corr, p_value = spearmanr(valid_data['magnification_value'],
                                     valid_data[metric])
            correlations[metric] = {'correlation': corr, 'p_value': p_value}
    
    # Save correlation results
    if correlations:
        corr_df = pd.DataFrame(correlations).T
        output_file = os.path.join(output_dir, 'magnification_correlations.csv')
        corr_df.to_csv(output_file)
        print(f"✓ Correlation analysis saved to: {output_file}")
    
    # 2. Create visualization
    n_metrics = len(metrics)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Prepare data for each magnification
        mag_data = []
        mag_labels = []
        
        for mag in magnifications:
            data = df[df['magnification_value'] == mag][metric].dropna()
            if len(data) > 0:
                mag_data.append(data)
                mag_labels.append(f'{int(mag)}x\n(n={len(data)})')
        
        if mag_data:
            # Box plot
            bp = ax.boxplot(mag_data, labels=mag_labels, patch_artist=True)
            
            # Color boxes
            for patch in bp['boxes']:
                patch.set_facecolor(PALETTE['primary'])
                patch.set_alpha(0.7)
            
            # Add trend line if significant correlation
            if len(mag_data) > 1 and metric in correlations:
                if correlations[metric]['p_value'] < 0.05:
                    # Calculate means for trend
                    mag_means = []
                    mag_values = []
                    for i, mag in enumerate(magnifications):
                        data = df[df['magnification_value'] == mag][metric].dropna()
                        if len(data) > 0:
                            mag_means.append(data.mean())
                            mag_values.append(i)
                    
                    if len(mag_means) > 1:
                        # Add trend line
                        z = np.polyfit(mag_values, mag_means, 1)
                        p = np.poly1d(z)
                        ax.plot(mag_values, p(mag_values), 'r--', linewidth=2, alpha=0.7)
            
            # Formatting
            ax.set_xlabel('Magnification', fontweight='bold')
            ax.set_ylabel(metric.replace('_', ' ').title(), fontweight='bold')
            ax.set_title(f'{metric.replace("_", " ").title()} vs Magnification',
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add correlation info
            if metric in correlations:
                corr_info = correlations[metric]
                text = f"ρ = {corr_info['correlation']:.3f}\np = {corr_info['p_value']:.3f}"
                ax.text(0.95, 0.95, text, transform=ax.transAxes,
                       verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Remove empty subplots
    for idx in range(n_metrics, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.suptitle('Magnification Effects on Shape Metrics',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'magnification_effects.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Magnification effects plot saved to: {output_file}")
    
    # 3. Statistical tests
    test_results = []
    for metric in metrics:
        # Prepare groups
        groups = []
        group_names = []
        
        for mag in magnifications:
            data = df[df['magnification_value'] == mag][metric].dropna()
            if len(data) >= 5:
                groups.append(data.values)
                group_names.append(f'{int(mag)}x')
        
        if len(groups) >= 2:
            # Kruskal-Wallis test
            h_stat, p_value = kruskal(*groups)
            
            test_results.append({
                'metric': metric,
                'n_groups': len(groups),
                'h_statistic': h_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })
    
    # Save test results
    if test_results:
        test_df = pd.DataFrame(test_results)
        output_file = os.path.join(output_dir, 'magnification_kruskal_wallis.csv')
        test_df.to_csv(output_file, index=False)
        print(f"✓ Statistical tests saved to: {output_file}")
    
    # 4. Coefficient of variation analysis
    cv_analysis = []
    
    for mag in magnifications:
        mag_data = df[df['magnification_value'] == mag]
        if len(mag_data) >= 10:
            cv_row = {'magnification': f'{int(mag)}x', 'n_samples': len(mag_data)}
            
            for metric in metrics:
                values = mag_data[metric].dropna()
                if len(values) > 0 and values.mean() != 0:
                    cv = values.std() / values.mean()
                    cv_row[f'{metric}_cv'] = cv
            
            cv_analysis.append(cv_row)
    
    if cv_analysis:
        cv_df = pd.DataFrame(cv_analysis)
        
        # Find optimal magnification (lowest average CV)
        cv_metrics = [col for col in cv_df.columns if col.endswith('_cv')]
        if cv_metrics:
            cv_df['mean_cv'] = cv_df[cv_metrics].mean(axis=1)
            optimal_idx = cv_df['mean_cv'].idxmin()
            optimal_mag = cv_df.loc[optimal_idx, 'magnification']
            
            output_file = os.path.join(output_dir, 'magnification_cv_analysis.csv')
            cv_df.to_csv(output_file, index=False)
            print(f"✓ CV analysis saved to: {output_file}")
            print(f"✓ Optimal magnification (lowest CV): {optimal_mag}")

def generate_statistical_report(df, multi_level_results, output_dir):
    """
    Generate comprehensive statistical report
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    multi_level_results : pandas.DataFrame
        Results from multi-level analysis
    output_dir : str
        Directory to save report
    """
    report_lines = []
    report_lines.append("="*60)
    report_lines.append("ADVANCED STATISTICAL ANALYSIS REPORT")
    report_lines.append("="*60)
    report_lines.append(f"\nAnalysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Dataset overview
    report_lines.append("\n## DATASET OVERVIEW")
    report_lines.append(f"Total samples: {len(df)}")
    report_lines.append(f"Number of species: {df['species'].nunique()}")
    report_lines.append(f"Number of genera: {df['genus'].nunique()}")
    if 'family' in df.columns:
        report_lines.append(f"Number of families: {df['family'].nunique()}")
    
    # Multi-level statistics summary
    if multi_level_results is not None and not multi_level_results.empty:
        report_lines.append("\n## MULTI-LEVEL STATISTICAL ANALYSIS")
        
        for level in multi_level_results['level'].unique():
            level_data = multi_level_results[multi_level_results['level'] == level]
            sig_metrics = level_data[level_data['significant']]['metric'].tolist()
            
            report_lines.append(f"\n{level.upper()} Level:")
            report_lines.append(f"  Groups tested: {level_data['n_groups'].iloc[0]}")
            report_lines.append(f"  Total samples: {level_data['n_samples'].iloc[0]}")
            report_lines.append(f"  Significant metrics: {', '.join(sig_metrics) if sig_metrics else 'None'}")
    
    # Save report
    report_text = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, 'advanced_statistical_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Statistical report saved to: {report_path}")
    
    return report_path

def main(data_path, output_base_path):
    """
    Main function to run all advanced statistical analyses
    
    Parameters:
    -----------
    data_path : str
        Path to input data file
    output_base_path : str
        Base path for output directories
    """
    print("="*60)
    print("ADVANCED STATISTICAL ANALYSES")
    print("="*60)
    
    # Create output directories
    dirs = create_output_directories(output_base_path)
    
    # Load data
    print(f"\nLoading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    # Prepare fc_width_mm_final column if needed
    if 'fc_width_mm_final' not in df.columns:
        if 'fc_width_mm_cal_mid' in df.columns:
            df['fc_width_mm_final'] = df['fc_width_mm_cal_mid']
        elif 'fc_width_mm_calibrated' in df.columns:
            df['fc_width_mm_final'] = df['fc_width_mm_calibrated']
        elif 'fc_width_mm' in df.columns:
            df['fc_width_mm_final'] = df['fc_width_mm']
    
    # Clean data
    required_cols = ['fc_width_mm_final', 'genus', 'species']
    df_clean = df.dropna(subset=required_cols)
    print(f"Working with {len(df_clean)} clean samples")
    
    # Run analyses
    
    # 1. Multi-level statistics
    multi_level_results = perform_multi_level_statistics(df_clean, dirs['multi_level'])
    
    # 2. Species morphological profiles
    species_profiles = create_species_morphological_profiles(df_clean, dirs['species_profiles'])
    
    # 3. Hierarchical clustering
    linkage_matrix, cluster_df = perform_hierarchical_clustering(df_clean, dirs['clustering'])
    
    # 4. Morphospace visualization
    create_morphospace_visualization(df_clean, dirs['species_profiles'])
    
    # 5. Magnification effect analysis
    analyze_magnification_effects(df_clean, dirs['magnification'])
    
    # 6. Generate comprehensive report
    report_path = generate_statistical_report(df_clean, multi_level_results, 
                                              os.path.join(output_base_path, "reports"))
    
    print("\n" + "="*60)
    print("✅ All advanced analyses completed!")
    print("="*60)
    
    print("\nGenerated files are organized in:")
    for name, path in dirs.items():
        print(f"  - {name}: {os.path.basename(path)}")
    
    return {
        'multi_level_results': multi_level_results,
        'species_profiles': species_profiles,
        'cluster_df': cluster_df,
        'dirs': dirs
    }

if __name__ == "__main__":
    # Example usage - adjust paths as needed
    base_path = "/content/drive/MyDrive/d2_project716/dataset/shape_analysis_result725"
    data_file = os.path.join(base_path, "dataset", "shape_analysis_phase1_calibrated_sensitivity.csv")
    
    results = main(data_file, base_path)