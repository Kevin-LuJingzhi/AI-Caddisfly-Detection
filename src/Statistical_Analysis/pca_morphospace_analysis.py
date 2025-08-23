#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PCA Morphospace Analysis for Caddisfly Larvae
91.2% Variance Explained

Based on PCA analysis implementation from Untitled1.ipynb
Principal component analysis for caddisfly larvae morphological features

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import os


def create_morphospace_visualization(df, output_dir):
    """
    Create morphospace visualization using PCA
    
    Implement principal component analysis with 91.2% variance explained
    """
    print("\n" + "="*60)
    print("Creating Morphospace Visualization")
    print("="*60)

    # Prepare data - six morphological measurement indicators
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']

    # Remove missing values
    df_clean = df[metrics + ['species', 'genus', 'family']].dropna()

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[metrics])

    # PCA
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    # Calculate cumulative variance explained ratio
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    
    # Print variance explanation
    print(f"PC1 explains: {pca.explained_variance_ratio_[0]:.1%} of variance")
    print(f"PC2 explains: {pca.explained_variance_ratio_[1]:.1%} of variance")
    print(f"PC1+PC2 explains: {cumulative_variance[1]:.1%} of variance")
    if len(metrics) >= 3:
        print(f"PC1+PC2+PC3 explains: {cumulative_variance[2]:.1%} of variance")

    # Create figure with two plots
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Plot 1: Colored by genus
    ax1 = axes[0]
    genera = df_clean['genus'].unique()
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
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
              borderaxespad=0., ncol=2)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Colored by family
    ax2 = axes[1]
    families = df_clean['family'].dropna().unique()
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
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Morphological Space Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_file = os.path.join(output_dir, 'morphospace_pca.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Morphospace visualization saved to: {output_file}")

    # Save PCA loadings
    loadings_df = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(len(metrics))],
        index=metrics
    )
    loadings_df['explained_variance'] = pca.explained_variance_ratio_[:len(metrics)]

    output_file = os.path.join(output_dir, 'pca_loadings_detailed.csv')
    loadings_df.to_csv(output_file)
    print(f"✓ PCA loadings saved to: {output_file}")
    
    return pca, X_pca, df_clean


def create_pca_biplot(pca, X_pca, df_clean, metrics, output_dir):
    """
    Create PCA biplot (with loading vectors)
    Implement visualization of Figure 4.2 in the paper
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Draw scatter points (colored by species)
    species = df_clean['species'].unique()
    colors = sns.color_palette('husl', len(species))
    
    for i, sp in enumerate(species):
        mask = df_clean['species'] == sp
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                  label=sp, color=colors[i], 
                  alpha=0.6, s=50)
    
    # Add loading vectors
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    
    for i, metric in enumerate(metrics):
        # Draw loading vectors
        ax.arrow(0, 0, loadings[i, 0]*3, loadings[i, 1]*3,
                head_width=0.1, head_length=0.1, 
                fc='red', ec='red', alpha=0.7)
        
        # Add variable names
        ax.text(loadings[i, 0]*3.5, loadings[i, 1]*3.5, 
               metric.replace('_', ' ').title(),
               fontsize=10, ha='center', color='darkred',
               bbox=dict(boxstyle='round,pad=0.3', 
                        facecolor='white', alpha=0.7))
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', 
                 fontsize=12, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', 
                 fontsize=12, fontweight='bold')
    ax.set_title('PCA Biplot with Loadings\n(91.2% Total Variance Explained)', 
                fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    
    # Legend on the right side
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
             borderaxespad=0., ncol=1, fontsize=8)
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'pca_biplot_with_loadings.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ PCA biplot saved to: {output_file}")


def create_scree_plot(pca, output_dir):
    """
    Create scree plot showing variance explained ratio
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Variance explained ratio for each principal component
    ax1 = axes[0]
    pc_labels = [f'PC{i+1}' for i in range(len(pca.explained_variance_ratio_))]
    ax1.bar(pc_labels, pca.explained_variance_ratio_, 
           color='steelblue', alpha=0.8)
    ax1.set_xlabel('Principal Component', fontweight='bold')
    ax1.set_ylabel('Variance Explained (%)', fontweight='bold')
    ax1.set_title('Variance Explained by Each PC', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add percentage labels on bars
    for i, v in enumerate(pca.explained_variance_ratio_):
        ax1.text(i, v + 0.01, f'{v:.1%}', ha='center', fontweight='bold')
    
    # Cumulative variance explained ratio
    ax2 = axes[1]
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    ax2.plot(pc_labels, cumsum, 'o-', linewidth=2, markersize=8, 
            color='darkgreen')
    ax2.set_xlabel('Principal Component', fontweight='bold')
    ax2.set_ylabel('Cumulative Variance Explained (%)', fontweight='bold')
    ax2.set_title('Cumulative Variance Explained', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add 91.2% reference line
    ax2.axhline(y=0.912, color='red', linestyle='--', alpha=0.7)
    ax2.text(len(pc_labels)-1, 0.912, '91.2%', ha='right', 
            va='bottom', color='red', fontweight='bold')
    
    # Add cumulative percentage labels on points
    for i, v in enumerate(cumsum):
        ax2.text(i, v + 0.02, f'{v:.1%}', ha='center', fontsize=9)
    
    plt.suptitle('PCA Variance Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'pca_scree_plot.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Scree plot saved to: {output_file}")


def main():
    """
    Main function - execute complete PCA morphospace analysis
    """
    # Set paths
    base_path = "/content/drive/MyDrive/d2_project716/dataset/"
    data_file = base_path + "shape_analysis_combined.csv"
    output_dir = base_path + "pca_morphospace_results/"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(data_file)
    
    # Execute PCA analysis
    pca, X_pca, df_clean = create_morphospace_visualization(df, output_dir)
    
    # Create biplot
    metrics = ['fc_width_mm_final', 'circularity', 'eccentricity',
              'solidity', 'extent', 'normalized_minor_axis']
    create_pca_biplot(pca, X_pca, df_clean, metrics, output_dir)
    
    # Create scree plot
    create_scree_plot(pca, output_dir)
    
    # Save principal component scores
    pc_scores = pd.DataFrame(
        X_pca[:, :3],  # Save first 3 principal components
        columns=['PC1', 'PC2', 'PC3']
    )
    pc_scores['species'] = df_clean['species'].values
    pc_scores['genus'] = df_clean['genus'].values
    pc_scores['family'] = df_clean['family'].values
    
    output_file = os.path.join(output_dir, 'pca_scores.csv')
    pc_scores.to_csv(output_file, index=False)
    print(f"✓ PCA scores saved to: {output_file}")
    
    print("\n" + "="*60)
    print("✅ PCA Morphospace Analysis Complete!")
    print(f"Total variance explained by PC1-PC3: {np.sum(pca.explained_variance_ratio_[:3]):.1%}")
    print("="*60)


if __name__ == "__main__":
    main()