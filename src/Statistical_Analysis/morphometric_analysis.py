# -*- coding: utf-8 -*-
"""
Morphometric Analysis for Caddisfly Dataset
Comprehensive analysis of shape metrics including PCA, clustering, and morphological syndromes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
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


def create_morphospace_visualization(df, output_dir):
    """
    Create morphospace visualization using PCA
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
    genera = df_clean['genus'].unique()
    n_genera = len(genera)
    
    # Use more colors if needed
    if n_genera > 20:
        colors = sns.color_palette('husl', n_genera)
    else:
        colors = sns.color_palette('husl', max(n_genera, 10))
    genus_colors = dict(zip(genera, colors[:n_genera]))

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

    # Plot 2: Colored by family (if available) or show loadings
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
        # Show loadings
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

    # Save PCA loadings and variance
    save_pca_results(pca, metrics, output_dir)

    return pca, X_pca


def save_pca_results(pca, metrics, output_dir):
    """Save PCA loadings and explained variance"""
    n_components = min(3, len(metrics))
    
    # Loadings
    loadings_df = pd.DataFrame(
        pca.components_[:n_components].T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=metrics
    )
    
    # Explained variance
    variance_df = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(n_components)],
        'explained_variance_ratio': pca.explained_variance_ratio_[:n_components],
        'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_[:n_components])
    })
    
    # Save files
    loadings_df.to_csv(os.path.join(output_dir, 'pca_loadings.csv'))
    variance_df.to_csv(os.path.join(output_dir, 'pca_explained_variance.csv'), index=False)
    
    print(f"✓ PCA loadings saved to: pca_loadings.csv")
    print(f"✓ PCA variance explained saved to: pca_explained_variance.csv")


def perform_hierarchical_clustering(df, output_dir):
    """
    Perform hierarchical clustering based on morphological similarity
    """
    print("\n" + "="*60)
    print("Hierarchical Clustering Analysis")
    print("="*60)

    # Prepare data - use species means
    species_counts = df['species'].value_counts()
    valid_species = species_counts[species_counts >= 3].index

    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']

    # Filter existing metrics
    metrics = [m for m in metrics if m in df.columns]

    if len(metrics) < 2:
        print("Not enough metrics for clustering analysis")
        return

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
        return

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
    n_clusters = min(5, len(species_labels) // 3)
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


def create_species_morphological_profiles(df, output_dir):
    """
    Create detailed morphological profiles for each species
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
    create_species_radar_plots(profiles_df, output_dir)

    return profiles_df


def create_species_radar_plots(profiles_df, output_dir):
    """
    Create radar plots for top species by sample size
    """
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
            # Get all values for this metric to find min/max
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
        ax.plot(angles, values, 'o-', linewidth=2, color=COLORS['primary'])
        ax.fill(angles, values, alpha=0.25, color=COLORS['primary'])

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


def create_morphometric_comparison_matrix(df, output_dir):
    """
    Create comprehensive morphometric comparison across genera
    """
    print("\n" + "="*60)
    print("Creating Morphometric Comparison Matrix")
    print("="*60)

    # Get genus statistics
    genus_stats = []
    
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
               'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter genera with sufficient samples
    genus_counts = df['genus'].value_counts()
    valid_genera = genus_counts[genus_counts >= 5].index
    
    for genus in valid_genera:
        genus_data = df[df['genus'] == genus]
        
        stats = {
            'genus': genus,
            'n_samples': len(genus_data),
            'n_species': genus_data['species'].nunique()
        }
        
        for metric in metrics:
            if metric in genus_data.columns:
                values = genus_data[metric].dropna()
                if len(values) > 0:
                    stats[f'{metric}_mean'] = values.mean()
                    stats[f'{metric}_std'] = values.std()
        
        genus_stats.append(stats)
    
    genus_stats_df = pd.DataFrame(genus_stats)
    genus_stats_df = genus_stats_df.sort_values('n_samples', ascending=False)

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=300)
    axes = axes.flatten()

    metric_labels = ['FC Width', 'Circularity', 'Eccentricity',
                     'Solidity', 'Extent', 'Norm. Minor Axis']

    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx]

        if f'{metric}_mean' in genus_stats_df.columns:
            # Get mean and std for each genus
            means = genus_stats_df[f'{metric}_mean'].values
            stds = genus_stats_df[f'{metric}_std'].values if f'{metric}_std' in genus_stats_df.columns else np.zeros_like(means)
            genera = genus_stats_df['genus'].values

            # Create bar plot with error bars
            x_pos = np.arange(len(genera))
            bars = ax.bar(x_pos, means, yerr=stds, capsize=5,
                          color=plt.cm.tab20(np.linspace(0, 1, len(genera))),
                          alpha=0.8, edgecolor='black', linewidth=0.5)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(genera, rotation=45, ha='right', fontsize=9)
            ax.set_ylabel(label, fontsize=11, fontweight='bold')
            ax.set_title(f'{label} by Genus (mean ± SD)', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

            # Add reference line for overall mean
            overall_mean = means.mean()
            ax.axhline(y=overall_mean, color='red', linestyle='--',
                      alpha=0.5, linewidth=1.5)

    plt.suptitle('Morphometric Characteristics Across Genera (n≥5)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_file = os.path.join(output_dir, 'genus_morphometric_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Morphometric comparison saved to: {output_file}")

    # Save statistics
    output_file = os.path.join(output_dir, 'genus_morphometric_statistics.csv')
    genus_stats_df.to_csv(output_file, index=False)
    print(f"✓ Genus statistics saved to: {output_file}")


def main():
    """
    Main function to run morphometric analysis
    """
    # Set paths
    base_path = "/content/drive/MyDrive/d2_project716/dataset/shape_analysis_result725"
    
    print("="*60)
    print("MORPHOMETRIC ANALYSIS")
    print("="*60)

    # Create output directory
    output_dir = os.path.join(base_path, "morphometric_analysis")
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    data_file = os.path.join(base_path, "dataset", "shape_analysis_phase1_calibrated_sensitivity.csv")
    print(f"\nLoading data from: {data_file}")
    df = pd.read_csv(data_file)

    # Prepare fc_width_mm_final column
    if 'fc_width_mm_cal_mid' in df.columns:
        df['fc_width_mm_final'] = df['fc_width_mm_cal_mid']
    elif 'fc_width_mm_calibrated' in df.columns:
        df['fc_width_mm_final'] = df['fc_width_mm_calibrated']
    else:
        df['fc_width_mm_final'] = df['fc_width_mm']

    # Clean data
    required_cols = ['fc_width_mm_final', 'genus', 'species']
    df_clean = df.dropna(subset=required_cols)
    print(f"Working with {len(df_clean)} clean samples")

    # Run analyses
    
    # 1. Create morphospace visualization
    pca, X_pca = create_morphospace_visualization(df_clean, output_dir)

    # 2. Perform hierarchical clustering
    perform_hierarchical_clustering(df_clean, output_dir)

    # 3. Create species profiles
    species_profiles = create_species_morphological_profiles(df_clean, output_dir)

    # 4. Create morphometric comparison matrix
    create_morphometric_comparison_matrix(df_clean, output_dir)

    print("\n" + "="*60)
    print("✅ MORPHOMETRIC ANALYSIS COMPLETED!")
    print("="*60)
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()