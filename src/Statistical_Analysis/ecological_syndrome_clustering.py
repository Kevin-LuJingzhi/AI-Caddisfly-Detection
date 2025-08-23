#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ecological Syndrome Clustering for Caddisfly Larvae
Three Ecological Syndrome Types

Based on clustering analysis implementation from Untitled2.ipynb
Identify three ecological syndromes: rheophilic, lentic, generalist

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


def identify_ecological_syndromes(df, n_clusters=3):
    """
    Identify ecological syndromes of caddisfly larvae
    Based on morphological feature clustering analysis
    
    Three ecological types:
    1. Wide-short - lentic environment
    2. Elongated - lotic environment  
    3. Intermediate - generalist type
    """
    
    print("\n" + "="*60)
    print("Ecological Syndrome Clustering Analysis")
    print("="*60)
    
    # Select morphological features for clustering
    features = ['circularity', 'eccentricity', 'solidity', 
                'extent', 'normalized_minor_axis']
    
    # Prepare data
    df_clean = df[features + ['species', 'genus']].dropna()
    X = df_clean[features].values
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Add clustering results to dataframe
    df_clean['ecological_syndrome'] = clusters
    
    # Analyze features of each cluster
    syndrome_profiles = {}
    syndrome_names = ['Wide-short', 'Elongated', 'Intermediate']
    
    for i in range(n_clusters):
        cluster_data = df_clean[df_clean['ecological_syndrome'] == i]
        profile = {}
        
        # Calculate mean for each feature
        for feature in features:
            profile[feature] = cluster_data[feature].mean()
        
        # Identify ecological type based on features
        if profile['eccentricity'] < 0.7 and profile['circularity'] > 0.6:
            syndrome_name = 'Wide-short'
        elif profile['eccentricity'] > 0.8 and profile['circularity'] < 0.5:
            syndrome_name = 'Elongated'
        else:
            syndrome_name = 'Intermediate'
        
        syndrome_profiles[syndrome_name] = profile
        
        # Update cluster labels to ecological type names
        df_clean.loc[df_clean['ecological_syndrome'] == i, 
                    'ecological_syndrome'] = syndrome_name
        
        print(f"\nCluster {i} - {syndrome_name}:")
        print(f"  Sample size: {len(cluster_data)}")
        print(f"  Circularity: {profile['circularity']:.3f}")
        print(f"  Eccentricity: {profile['eccentricity']:.3f}")
        print(f"  Solidity: {profile['solidity']:.3f}")
    
    return df_clean, syndrome_profiles, kmeans


def plot_ecological_syndromes(df_clean, syndrome_profiles, output_dir):
    """
    Visualize ecological syndrome distribution
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Define color mapping
    syndrome_colors = {
        'Wide-short': '#2E7D32',    # Dark green - lentic
        'Elongated': '#1565C0',      # Dark blue - lotic
        'Intermediate': '#F57C00'    # Orange - generalist
    }
    
    # 1. Circularity vs Eccentricity散点图
    ax1 = axes[0, 0]
    for syndrome in syndrome_colors:
        mask = df_clean['ecological_syndrome'] == syndrome
        ax1.scatter(df_clean[mask]['circularity'], 
                   df_clean[mask]['eccentricity'],
                   label=syndrome, color=syndrome_colors[syndrome],
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    ax1.set_xlabel('Circularity', fontweight='bold')
    ax1.set_ylabel('Eccentricity', fontweight='bold')
    ax1.set_title('Ecological Syndromes Distribution', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Feature box plots by ecological type
    ax2 = axes[0, 1]
    features_to_plot = ['circularity', 'eccentricity', 'solidity']
    syndrome_data = []
    
    for syndrome in syndrome_colors:
        for feature in features_to_plot:
            syndrome_data.append({
                'Syndrome': syndrome,
                'Feature': feature,
                'Value': df_clean[df_clean['ecological_syndrome'] == syndrome][feature].mean()
            })
    
    plot_df = pd.DataFrame(syndrome_data)
    sns.barplot(data=plot_df, x='Feature', y='Value', hue='Syndrome',
               palette=syndrome_colors, ax=ax2)
    ax2.set_title('Mean Feature Values by Syndrome', fontweight='bold')
    ax2.set_ylabel('Mean Value', fontweight='bold')
    ax2.legend(title='Ecological Syndrome')
    
    # 3. Species distribution across ecological types
    ax3 = axes[1, 0]
    species_syndrome = df_clean.groupby(['species', 'ecological_syndrome']).size().unstack(fill_value=0)
    species_syndrome.plot(kind='bar', stacked=True, ax=ax3, 
                         color=[syndrome_colors[s] for s in species_syndrome.columns])
    ax3.set_xlabel('Species', fontweight='bold')
    ax3.set_ylabel('Count', fontweight='bold')
    ax3.set_title('Species Distribution across Syndromes', fontweight='bold')
    ax3.legend(title='Ecological Syndrome', bbox_to_anchor=(1.05, 1))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 4. Ecological type proportion pie chart
    ax4 = axes[1, 1]
    syndrome_counts = df_clean['ecological_syndrome'].value_counts()
    colors = [syndrome_colors[s] for s in syndrome_counts.index]
    wedges, texts, autotexts = ax4.pie(syndrome_counts.values, 
                                        labels=syndrome_counts.index,
                                        colors=colors,
                                        autopct='%1.1f%%',
                                        startangle=90)
    ax4.set_title('Ecological Syndrome Proportions', fontweight='bold')
    
    # Set percentage text to white bold
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    plt.suptitle('Ecological Syndrome Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save chart
    output_file = f"{output_dir}/ecological_syndromes_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Ecological syndromes plot saved to: {output_file}")


def create_syndrome_habitat_matrix(df_clean, output_dir):
    """
    Create ecological syndrome-habitat association matrix
    """
    
    # Define habitat types (inferred from genus names)
    habitat_mapping = {
        'Hydropsyche': 'Lotic',      # flowing water
        'Rhyacophila': 'Lotic',
        'Limnephilus': 'Lentic',     # still water
        'Mystacides': 'Lentic',
        'Oecetis': 'Both',            # both types
        'Ceraclea': 'Both'
    }
    
    # Add habitat information
    df_clean['habitat'] = df_clean['genus'].map(habitat_mapping).fillna('Unknown')
    
    # Create association matrix
    matrix = pd.crosstab(df_clean['ecological_syndrome'], 
                         df_clean['habitat'], 
                         normalize='columns')
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt='.2f', cmap='YlOrRd',
               cbar_kws={'label': 'Proportion'},
               linewidths=1, linecolor='gray', ax=ax)
    ax.set_xlabel('Habitat Type', fontweight='bold')
    ax.set_ylabel('Ecological Syndrome', fontweight='bold')
    ax.set_title('Ecological Syndrome - Habitat Association Matrix', 
                fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    
    output_file = f"{output_dir}/syndrome_habitat_matrix.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Syndrome-habitat matrix saved to: {output_file}")
    
    return matrix


def calculate_syndrome_metrics(df_clean, syndrome_profiles, output_dir):
    """
    Calculate quantitative metrics for ecological syndromes
    """
    
    metrics_summary = {}
    
    for syndrome in syndrome_profiles:
        syndrome_data = df_clean[df_clean['ecological_syndrome'] == syndrome]
        
        metrics = {
            'sample_size': len(syndrome_data),
            'species_diversity': syndrome_data['species'].nunique(),
            'genus_diversity': syndrome_data['genus'].nunique(),
            'mean_circularity': syndrome_data['circularity'].mean(),
            'std_circularity': syndrome_data['circularity'].std(),
            'mean_eccentricity': syndrome_data['eccentricity'].mean(),
            'std_eccentricity': syndrome_data['eccentricity'].std(),
            'mean_solidity': syndrome_data['solidity'].mean(),
            'std_solidity': syndrome_data['solidity'].std()
        }
        
        metrics_summary[syndrome] = metrics
    
    # Convert to DataFrame
    metrics_df = pd.DataFrame(metrics_summary).T
    
    # Save to CSV
    output_file = f"{output_dir}/syndrome_metrics_summary.csv"
    metrics_df.to_csv(output_file)
    print(f"✓ Syndrome metrics saved to: {output_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("Ecological Syndrome Metrics Summary")
    print("="*60)
    for syndrome in metrics_summary:
        print(f"\n{syndrome}:")
        print(f"  Samples: {metrics_summary[syndrome]['sample_size']}")
        print(f"  Species diversity: {metrics_summary[syndrome]['species_diversity']}")
        print(f"  Mean circularity: {metrics_summary[syndrome]['mean_circularity']:.3f} ± {metrics_summary[syndrome]['std_circularity']:.3f}")
        print(f"  Mean eccentricity: {metrics_summary[syndrome]['mean_eccentricity']:.3f} ± {metrics_summary[syndrome]['std_eccentricity']:.3f}")
    
    return metrics_df


def main():
    """
    Main function - execute ecological syndrome clustering analysis
    """
    # Set paths
    base_path = "/content/drive/MyDrive/d2_project716/dataset/"
    data_file = base_path + "shape_analysis_combined.csv"
    output_dir = base_path + "ecological_syndrome_results/"
    
    # Create output directory
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(data_file)
    
    # Identify ecological syndromes
    df_clean, syndrome_profiles, kmeans = identify_ecological_syndromes(df, n_clusters=3)
    
    # Visualization
    plot_ecological_syndromes(df_clean, syndrome_profiles, output_dir)
    
    # Create habitat association matrix
    habitat_matrix = create_syndrome_habitat_matrix(df_clean, output_dir)
    
    # Calculate quantitative metrics
    metrics_df = calculate_syndrome_metrics(df_clean, syndrome_profiles, output_dir)
    
    # Save complete results
    output_file = f"{output_dir}/ecological_syndrome_assignments.csv"
    df_clean.to_csv(output_file, index=False)
    print(f"✓ Complete results saved to: {output_file}")
    
    print("\n" + "="*60)
    print("✅ Ecological Syndrome Analysis Complete!")
    print("="*60)
    print(f"Identified {len(syndrome_profiles)} ecological syndromes:")
    for syndrome in syndrome_profiles:
        print(f"  - {syndrome}")


if __name__ == "__main__":
    main()