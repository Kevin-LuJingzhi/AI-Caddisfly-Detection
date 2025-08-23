#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multi-Level Morphological Assessment for Caddisfly Larvae
Hierarchical analysis at family, genus, and species levels

Implements three-tier morphological assessment:
- Family level: Broad morphological patterns
- Genus level: Intermediate characteristics
- Species level: Fine-grained distinctions

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class MultiLevelMorphologicalAssessment:
    """
    Perform hierarchical morphological assessment across taxonomic levels
    Integrates clustering analysis with classification performance evaluation
    """
    
    def __init__(self):
        """
        Initialize multi-level assessment system
        """
        # Taxonomic hierarchy
        self.taxonomic_levels = ['family', 'genus', 'species']
        
        # Morphological feature groups
        self.feature_groups = {
            'shape': ['circularity', 'eccentricity', 'solidity', 'extent'],
            'size': ['area', 'perimeter', 'major_axis', 'minor_axis'],
            'texture': ['mean_intensity', 'std_intensity', 'entropy'],
            'complexity': ['fractal_dimension', 'convexity', 'compactness']
        }
        
        # Professional visualization colors
        self.level_colors = {
            'family': '#2E7D32',    # Dark green
            'genus': '#1565C0',     # Dark blue
            'species': '#F57C00'    # Orange
        }
        
        # Store assessment results
        self.assessment_results = {}
        self.clustering_models = {}
        self.feature_importance = {}
    
    def prepare_hierarchical_data(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Prepare data for multi-level analysis
        
        Args:
            df: DataFrame with morphological features and taxonomic labels
            
        Returns:
            Dictionary of DataFrames for each taxonomic level
        """
        hierarchical_data = {}
        
        for level in self.taxonomic_levels:
            if level in df.columns:
                level_df = df.copy()
                # Aggregate features by taxonomic level
                feature_cols = [col for col in df.columns 
                              if col not in self.taxonomic_levels + ['sample_id']]
                
                # Group by taxonomic level
                grouped = level_df.groupby(level)[feature_cols].agg(['mean', 'std', 'min', 'max'])
                grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
                
                hierarchical_data[level] = grouped
                print(f"Prepared {level} level data: {grouped.shape[0]} groups")
        
        return hierarchical_data
    
    def perform_hierarchical_clustering(self, data: pd.DataFrame, 
                                       n_clusters: int = None) -> Dict:
        """
        Execute hierarchical clustering analysis
        
        Args:
            data: Feature matrix for clustering
            n_clusters: Number of clusters (auto-determined if None)
            
        Returns:
            Dictionary with clustering results
        """
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data)
        
        # Determine optimal cluster number if not specified
        if n_clusters is None:
            n_clusters = self._determine_optimal_clusters(X_scaled)
        
        # Perform clustering
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage='ward',
            distance_threshold=None
        )
        labels = clustering.fit_predict(X_scaled)
        
        # Calculate metrics
        silhouette = silhouette_score(X_scaled, labels)
        davies_bouldin = davies_bouldin_score(X_scaled, labels)
        
        results = {
            'model': clustering,
            'labels': labels,
            'n_clusters': n_clusters,
            'silhouette_score': silhouette,
            'davies_bouldin_score': davies_bouldin,
            'scaled_data': X_scaled,
            'scaler': scaler
        }
        
        return results
    
    def _determine_optimal_clusters(self, X: np.ndarray, 
                                   max_clusters: int = 10) -> int:
        """
        Determine optimal number of clusters using elbow method
        
        Args:
            X: Scaled feature matrix
            max_clusters: Maximum clusters to test
            
        Returns:
            Optimal number of clusters
        """
        scores = []
        K = range(2, min(max_clusters, len(X)))
        
        for k in K:
            clustering = AgglomerativeClustering(n_clusters=k, linkage='ward')
            labels = clustering.fit_predict(X)
            score = silhouette_score(X, labels)
            scores.append(score)
        
        # Find elbow point
        optimal_k = K[np.argmax(scores)]
        return optimal_k
    
    def assess_taxonomic_level(self, df: pd.DataFrame, level: str) -> Dict:
        """
        Perform comprehensive assessment for a taxonomic level
        
        Args:
            df: DataFrame with features and labels
            level: Taxonomic level ('family', 'genus', 'species')
            
        Returns:
            Assessment results dictionary
        """
        print(f"\n{'='*60}")
        print(f"Assessing {level.upper()} Level Morphology")
        print('='*60)
        
        # Prepare features
        feature_cols = [col for col in df.columns 
                       if col not in self.taxonomic_levels + ['sample_id']]
        X = df[feature_cols]
        
        # Get true labels if available
        if level in df.columns:
            true_labels = df[level]
            n_true_classes = true_labels.nunique()
        else:
            true_labels = None
            n_true_classes = None
        
        # Perform clustering
        cluster_results = self.perform_hierarchical_clustering(
            X, n_clusters=n_true_classes
        )
        
        # Assess feature importance
        importance = self._assess_feature_importance(X, cluster_results['labels'])
        
        # Store results
        results = {
            'level': level,
            'n_samples': len(df),
            'n_features': len(feature_cols),
            'n_clusters': cluster_results['n_clusters'],
            'clustering': cluster_results,
            'feature_importance': importance,
            'true_labels': true_labels
        }
        
        self.assessment_results[level] = results
        
        # Print summary
        print(f"  Samples: {results['n_samples']}")
        print(f"  Features: {results['n_features']}")
        print(f"  Clusters found: {results['n_clusters']}")
        print(f"  Silhouette score: {cluster_results['silhouette_score']:.3f}")
        print(f"  Davies-Bouldin score: {cluster_results['davies_bouldin_score']:.3f}")
        
        return results
    
    def _assess_feature_importance(self, X: pd.DataFrame, 
                                  labels: np.ndarray) -> pd.Series:
        """
        Assess feature importance for clustering
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            
        Returns:
            Feature importance scores
        """
        from sklearn.ensemble import RandomForestClassifier
        
        # Use Random Forest to assess feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, labels)
        
        importance = pd.Series(rf.feature_importances_, index=X.columns)
        importance = importance.sort_values(ascending=False)
        
        return importance
    
    def create_dendrogram_visualization(self, df: pd.DataFrame, level: str, 
                                       output_path: str = None):
        """
        Create hierarchical clustering dendrogram
        
        Args:
            df: DataFrame with features
            level: Taxonomic level for labeling
            output_path: Optional path to save figure
        """
        # Prepare data
        feature_cols = [col for col in df.columns 
                       if col not in self.taxonomic_levels + ['sample_id']]
        X = df[feature_cols]
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create linkage matrix
        linkage_matrix = linkage(X_scaled, method='ward')
        
        # Create dendrogram
        plt.figure(figsize=(15, 8))
        
        # Get labels if available
        if level in df.columns:
            labels = df[level].values
        else:
            labels = None
        
        dendrogram(
            linkage_matrix,
            labels=labels,
            leaf_rotation=90,
            leaf_font_size=10,
            color_threshold=0.7*max(linkage_matrix[:,2])
        )
        
        plt.title(f'Hierarchical Clustering Dendrogram - {level.upper()} Level', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Sample', fontweight='bold')
        plt.ylabel('Distance', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Dendrogram saved to: {output_path}")
        
        plt.show()
    
    def visualize_multi_level_assessment(self, output_path: str = None):
        """
        Create comprehensive multi-level visualization
        """
        if not self.assessment_results:
            print("No assessment results available. Run assess_taxonomic_level first.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Row 1: Clustering quality metrics
        ax1 = axes[0, 0]
        levels = list(self.assessment_results.keys())
        silhouette_scores = [self.assessment_results[l]['clustering']['silhouette_score'] 
                            for l in levels]
        db_scores = [self.assessment_results[l]['clustering']['davies_bouldin_score'] 
                     for l in levels]
        
        x = np.arange(len(levels))
        width = 0.35
        
        ax1.bar(x - width/2, silhouette_scores, width, label='Silhouette Score',
               color=self.level_colors['family'], alpha=0.8)
        ax1.bar(x + width/2, db_scores, width, label='Davies-Bouldin Score',
               color=self.level_colors['genus'], alpha=0.8)
        
        ax1.set_xlabel('Taxonomic Level', fontweight='bold')
        ax1.set_ylabel('Score', fontweight='bold')
        ax1.set_title('Clustering Quality Metrics', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(levels)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Row 1: Number of clusters
        ax2 = axes[0, 1]
        n_clusters = [self.assessment_results[l]['n_clusters'] for l in levels]
        
        ax2.bar(levels, n_clusters, color=[self.level_colors[l] for l in levels], 
               alpha=0.8, edgecolor='black', linewidth=2)
        ax2.set_xlabel('Taxonomic Level', fontweight='bold')
        ax2.set_ylabel('Number of Clusters', fontweight='bold')
        ax2.set_title('Cluster Distribution Across Levels', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Row 1: Feature importance heatmap
        ax3 = axes[0, 2]
        
        # Combine top features from each level
        top_features_per_level = {}
        for level in levels:
            importance = self.assessment_results[level]['feature_importance']
            top_features_per_level[level] = importance.head(5).values
        
        importance_matrix = pd.DataFrame(top_features_per_level)
        sns.heatmap(importance_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                   ax=ax3, cbar_kws={'label': 'Importance'})
        ax3.set_title('Top Feature Importance by Level', fontweight='bold')
        ax3.set_xlabel('Taxonomic Level', fontweight='bold')
        ax3.set_ylabel('Feature Rank', fontweight='bold')
        
        # Row 2: PCA visualization for each level
        for i, level in enumerate(levels):
            ax = axes[1, i]
            
            # Get scaled data and labels
            X_scaled = self.assessment_results[level]['clustering']['scaled_data']
            labels = self.assessment_results[level]['clustering']['labels']
            
            # PCA projection
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            # Scatter plot
            scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, 
                               cmap='viridis', alpha=0.6, edgecolors='black', 
                               linewidth=0.5, s=50)
            
            ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', 
                         fontweight='bold')
            ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', 
                         fontweight='bold')
            ax.set_title(f'{level.upper()} Level Clustering', fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            plt.colorbar(scatter, ax=ax, label='Cluster')
        
        plt.suptitle('Multi-Level Morphological Assessment Results', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Multi-level assessment visualization saved to: {output_path}")
        
        plt.show()
    
    def generate_assessment_report(self) -> pd.DataFrame:
        """
        Generate comprehensive assessment report
        
        Returns:
            DataFrame with assessment metrics for all levels
        """
        if not self.assessment_results:
            print("No assessment results available.")
            return None
        
        report_data = []
        
        for level, results in self.assessment_results.items():
            clustering = results['clustering']
            
            report_row = {
                'Taxonomic Level': level,
                'Samples': results['n_samples'],
                'Features': results['n_features'],
                'Clusters': results['n_clusters'],
                'Silhouette Score': clustering['silhouette_score'],
                'Davies-Bouldin Score': clustering['davies_bouldin_score'],
                'Top Feature 1': results['feature_importance'].index[0],
                'Top Feature 2': results['feature_importance'].index[1],
                'Top Feature 3': results['feature_importance'].index[2]
            }
            
            report_data.append(report_row)
        
        report_df = pd.DataFrame(report_data)
        
        print("\n" + "="*60)
        print("Multi-Level Assessment Report")
        print("="*60)
        print(report_df.to_string(index=False))
        
        return report_df
    
    def perform_cross_level_analysis(self, df: pd.DataFrame) -> Dict:
        """
        Analyze relationships between taxonomic levels
        
        Args:
            df: DataFrame with multi-level taxonomic information
            
        Returns:
            Cross-level analysis results
        """
        cross_level_results = {}
        
        # Analyze family-genus relationship
        if 'family' in df.columns and 'genus' in df.columns:
            family_genus = df.groupby('family')['genus'].nunique()
            cross_level_results['genera_per_family'] = family_genus.to_dict()
            cross_level_results['avg_genera_per_family'] = family_genus.mean()
        
        # Analyze genus-species relationship  
        if 'genus' in df.columns and 'species' in df.columns:
            genus_species = df.groupby('genus')['species'].nunique()
            cross_level_results['species_per_genus'] = genus_species.to_dict()
            cross_level_results['avg_species_per_genus'] = genus_species.mean()
        
        # Morphological variation across levels
        feature_cols = [col for col in df.columns 
                       if col not in self.taxonomic_levels + ['sample_id']]
        
        for level in self.taxonomic_levels:
            if level in df.columns:
                # Calculate within-group variation
                within_var = df.groupby(level)[feature_cols].var().mean().mean()
                cross_level_results[f'{level}_within_variation'] = within_var
        
        return cross_level_results


def main():
    """
    Demonstration of multi-level morphological assessment
    """
    print("="*60)
    print("Multi-Level Morphological Assessment System")
    print("="*60)
    
    # Initialize assessment system
    assessor = MultiLevelMorphologicalAssessment()
    
    # Create synthetic demonstration data
    np.random.seed(42)
    n_samples = 150
    
    demo_data = pd.DataFrame({
        'sample_id': [f'sample_{i}' for i in range(n_samples)],
        'family': np.random.choice(['Hydropsychidae', 'Limnephilidae', 'Rhyacophilidae'], n_samples),
        'genus': np.random.choice(['Hydropsyche', 'Limnephilus', 'Rhyacophila', 'Mystacides'], n_samples),
        'species': np.random.choice(['sp1', 'sp2', 'sp3', 'sp4', 'sp5'], n_samples),
        'circularity': np.random.uniform(0.3, 0.9, n_samples),
        'eccentricity': np.random.uniform(0.2, 0.8, n_samples),
        'solidity': np.random.uniform(0.6, 1.0, n_samples),
        'extent': np.random.uniform(0.4, 0.8, n_samples),
        'area': np.random.uniform(100, 1000, n_samples),
        'perimeter': np.random.uniform(50, 500, n_samples)
    })
    
    # Perform multi-level assessment
    for level in ['family', 'genus', 'species']:
        assessor.assess_taxonomic_level(demo_data, level)
    
    # Generate report
    report = assessor.generate_assessment_report()
    
    print("\n✅ Multi-level morphological assessment complete!")


if __name__ == "__main__":
    main()