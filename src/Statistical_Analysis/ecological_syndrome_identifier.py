#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ecological Syndrome Identifier for Caddisfly Larvae
Advanced ecological pattern recognition system

Identifies three primary ecological syndromes:
1. Rheophilic (slender-flowing-water type)
2. Lentic (compact-still-water type)  
3. Generalist (intermediate-generic type)

Implements unsupervised pattern recognition and morphology-ecology correlation

Author: Lu Jingzhi
Date: 2024
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, MeanShift
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class EcologicalSyndromeIdentifier:
    """
    Advanced ecological syndrome identification system
    Combines multiple clustering approaches with ecological validation
    """
    
    def __init__(self):
        """
        Initialize ecological syndrome identifier
        """
        # Define three ecological syndromes
        self.syndrome_types = {
            'rheophilic': {
                'name': 'Rheophilic (Flowing-water)',
                'characteristics': {
                    'eccentricity': (0.75, 0.95),  # High elongation
                    'circularity': (0.2, 0.5),      # Low roundness
                    'streamlined_index': (0.7, 1.0), # High streamlining
                    'aspect_ratio': (2.5, 5.0)       # High length/width
                },
                'color': '#1565C0',  # Blue for flowing water
                'habitat': 'Lotic environments (rivers, streams)'
            },
            'lentic': {
                'name': 'Lentic (Still-water)',
                'characteristics': {
                    'eccentricity': (0.2, 0.6),      # Low elongation
                    'circularity': (0.6, 0.9),       # High roundness
                    'streamlined_index': (0.2, 0.5), # Low streamlining
                    'aspect_ratio': (1.0, 2.0)       # Near-circular
                },
                'color': '#2E7D32',  # Green for still water
                'habitat': 'Lentic environments (ponds, lakes)'
            },
            'generalist': {
                'name': 'Generalist (Intermediate)',
                'characteristics': {
                    'eccentricity': (0.5, 0.75),     # Moderate elongation
                    'circularity': (0.45, 0.65),     # Moderate roundness
                    'streamlined_index': (0.4, 0.7), # Moderate streamlining
                    'aspect_ratio': (1.8, 2.8)       # Intermediate ratio
                },
                'color': '#F57C00',  # Orange for generalist
                'habitat': 'Both lotic and lentic environments'
            }
        }
        
        # Morphological-ecological correlation features
        self.eco_morph_features = [
            'eccentricity',       # Flow adaptation indicator
            'circularity',        # Resistance indicator
            'solidity',          # Body robustness
            'extent',            # Space utilization
            'compactness',       # Hydrodynamic efficiency
            'aspect_ratio',      # Length-width relationship
            'fractal_dimension', # Surface complexity
            'streamlined_index'  # Flow optimization
        ]
        
        # Store identification results
        self.identification_results = {}
        self.clustering_models = {}
        self.eco_morph_correlations = {}
    
    def calculate_ecological_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate specialized ecological indices from morphological features
        
        Args:
            df: DataFrame with basic morphological features
            
        Returns:
            DataFrame with additional ecological indices
        """
        df = df.copy()
        
        # Streamlined Index - combination of eccentricity and inverse circularity
        if 'eccentricity' in df.columns and 'circularity' in df.columns:
            df['streamlined_index'] = df['eccentricity'] * (1 - df['circularity'])
        
        # Hydrodynamic Coefficient - flow adaptation measure
        if 'solidity' in df.columns and 'extent' in df.columns:
            df['hydrodynamic_coefficient'] = df['solidity'] / df['extent']
        
        # Surface Complexity Index - habitat specialization indicator
        if 'perimeter' in df.columns and 'area' in df.columns:
            df['surface_complexity'] = df['perimeter'] / np.sqrt(df['area'])
        
        # Resistance Index - water flow resistance
        if 'circularity' in df.columns and 'compactness' in df.columns:
            df['resistance_index'] = df['circularity'] * df['compactness']
        
        # Habitat Versatility Score - generalist indicator
        if 'eccentricity' in df.columns and 'solidity' in df.columns:
            df['habitat_versatility'] = 1 - np.abs(df['eccentricity'] - 0.6) * np.abs(df['solidity'] - 0.8)
        
        return df
    
    def identify_syndromes_unsupervised(self, df: pd.DataFrame, 
                                       method: str = 'ensemble') -> pd.DataFrame:
        """
        Identify ecological syndromes using unsupervised learning
        
        Args:
            df: DataFrame with morphological features
            method: Clustering method ('kmeans', 'gmm', 'dbscan', 'ensemble')
            
        Returns:
            DataFrame with syndrome assignments
        """
        print(f"\n{'='*60}")
        print(f"Identifying Ecological Syndromes ({method})")
        print('='*60)
        
        # Calculate ecological indices
        df = self.calculate_ecological_indices(df)
        
        # Select features for clustering
        feature_cols = [col for col in self.eco_morph_features if col in df.columns]
        X = df[feature_cols].dropna()
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply clustering method
        if method == 'kmeans':
            labels = self._kmeans_clustering(X_scaled)
        elif method == 'gmm':
            labels = self._gmm_clustering(X_scaled)
        elif method == 'dbscan':
            labels = self._dbscan_clustering(X_scaled)
        elif method == 'ensemble':
            labels = self._ensemble_clustering(X_scaled)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Map clusters to ecological syndromes
        syndrome_assignments = self._map_clusters_to_syndromes(X, labels)
        
        # Add to dataframe
        df.loc[X.index, 'ecological_syndrome'] = syndrome_assignments
        
        # Calculate confidence scores
        confidence_scores = self._calculate_syndrome_confidence(X, syndrome_assignments)
        df.loc[X.index, 'syndrome_confidence'] = confidence_scores
        
        # Store results
        self.identification_results[method] = {
            'labels': labels,
            'syndromes': syndrome_assignments,
            'confidence': confidence_scores,
            'features_used': feature_cols,
            'scaler': scaler
        }
        
        # Print summary
        syndrome_counts = pd.Series(syndrome_assignments).value_counts()
        print("\nSyndrome Distribution:")
        for syndrome, count in syndrome_counts.items():
            percentage = (count / len(syndrome_assignments)) * 100
            print(f"  {self.syndrome_types[syndrome]['name']}: {count} ({percentage:.1f}%)")
        
        return df
    
    def _kmeans_clustering(self, X_scaled: np.ndarray) -> np.ndarray:
        """K-means clustering"""
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)
        self.clustering_models['kmeans'] = kmeans
        return labels
    
    def _gmm_clustering(self, X_scaled: np.ndarray) -> np.ndarray:
        """Gaussian Mixture Model clustering"""
        gmm = GaussianMixture(n_components=3, covariance_type='full', 
                             random_state=42, n_init=10)
        labels = gmm.fit_predict(X_scaled)
        self.clustering_models['gmm'] = gmm
        return labels
    
    def _dbscan_clustering(self, X_scaled: np.ndarray) -> np.ndarray:
        """DBSCAN clustering with parameter optimization"""
        # Optimize eps parameter
        from sklearn.neighbors import NearestNeighbors
        neighbors = NearestNeighbors(n_neighbors=5)
        neighbors_fit = neighbors.fit(X_scaled)
        distances, indices = neighbors_fit.kneighbors(X_scaled)
        distances = np.sort(distances[:, -1], axis=0)
        eps = distances[int(len(distances) * 0.9)]  # 90th percentile
        
        dbscan = DBSCAN(eps=eps, min_samples=5)
        labels = dbscan.fit_predict(X_scaled)
        
        # Map to 3 clusters
        unique_labels = np.unique(labels[labels != -1])
        if len(unique_labels) > 3:
            # Use KMeans on DBSCAN results
            kmeans = KMeans(n_clusters=3, random_state=42)
            labels = kmeans.fit_predict(X_scaled)
        
        self.clustering_models['dbscan'] = dbscan
        return labels
    
    def _ensemble_clustering(self, X_scaled: np.ndarray) -> np.ndarray:
        """Ensemble of multiple clustering methods"""
        # Get predictions from multiple methods
        kmeans_labels = self._kmeans_clustering(X_scaled)
        gmm_labels = self._gmm_clustering(X_scaled)
        
        # Consensus clustering
        from sklearn.metrics import adjusted_rand_score
        
        # Create consensus matrix
        n_samples = len(X_scaled)
        consensus_matrix = np.zeros((n_samples, n_samples))
        
        for labels in [kmeans_labels, gmm_labels]:
            for i in range(n_samples):
                for j in range(n_samples):
                    if labels[i] == labels[j]:
                        consensus_matrix[i, j] += 1
        
        consensus_matrix /= 2  # Number of methods
        
        # Final clustering on consensus matrix
        kmeans_final = KMeans(n_clusters=3, random_state=42)
        final_labels = kmeans_final.fit_predict(consensus_matrix)
        
        return final_labels
    
    def _map_clusters_to_syndromes(self, X: pd.DataFrame, 
                                  labels: np.ndarray) -> np.ndarray:
        """
        Map cluster labels to ecological syndrome types
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            
        Returns:
            Array of syndrome assignments
        """
        syndrome_assignments = np.empty(len(labels), dtype=object)
        
        # Calculate cluster centroids
        unique_labels = np.unique(labels)
        centroids = {}
        
        for label in unique_labels:
            mask = labels == label
            cluster_features = X[mask].mean()
            centroids[label] = cluster_features
        
        # Map each cluster to most similar syndrome
        cluster_to_syndrome = {}
        
        for label, centroid in centroids.items():
            best_syndrome = None
            best_score = -np.inf
            
            for syndrome_key, syndrome_info in self.syndrome_types.items():
                score = 0
                n_features = 0
                
                # Calculate similarity based on characteristic ranges
                for feature, (min_val, max_val) in syndrome_info['characteristics'].items():
                    if feature in centroid.index:
                        feature_val = centroid[feature]
                        # Score based on how well feature fits in range
                        if min_val <= feature_val <= max_val:
                            score += 1
                        else:
                            # Penalize based on distance from range
                            if feature_val < min_val:
                                score -= (min_val - feature_val) / min_val
                            else:
                                score -= (feature_val - max_val) / max_val
                        n_features += 1
                
                if n_features > 0:
                    score /= n_features
                    if score > best_score:
                        best_score = score
                        best_syndrome = syndrome_key
            
            cluster_to_syndrome[label] = best_syndrome
        
        # Assign syndromes based on mapping
        for i, label in enumerate(labels):
            syndrome_assignments[i] = cluster_to_syndrome[label]
        
        return syndrome_assignments
    
    def _calculate_syndrome_confidence(self, X: pd.DataFrame, 
                                      syndromes: np.ndarray) -> np.ndarray:
        """
        Calculate confidence scores for syndrome assignments
        
        Args:
            X: Feature matrix
            syndromes: Syndrome assignments
            
        Returns:
            Array of confidence scores (0-1)
        """
        confidence_scores = np.zeros(len(syndromes))
        
        for i, syndrome in enumerate(syndromes):
            if syndrome in self.syndrome_types:
                sample_features = X.iloc[i]
                characteristics = self.syndrome_types[syndrome]['characteristics']
                
                scores = []
                for feature, (min_val, max_val) in characteristics.items():
                    if feature in sample_features.index:
                        feature_val = sample_features[feature]
                        if min_val <= feature_val <= max_val:
                            # Calculate how centered the value is in the range
                            center = (min_val + max_val) / 2
                            range_width = max_val - min_val
                            distance_from_center = abs(feature_val - center)
                            score = 1 - (distance_from_center / (range_width / 2))
                            scores.append(score)
                        else:
                            scores.append(0)
                
                if scores:
                    confidence_scores[i] = np.mean(scores)
        
        return confidence_scores
    
    def analyze_morphology_ecology_correlation(self, df: pd.DataFrame, 
                                              habitat_column: str = None) -> Dict:
        """
        Analyze correlation between morphology and ecological patterns
        
        Args:
            df: DataFrame with syndrome assignments
            habitat_column: Optional column with habitat information
            
        Returns:
            Dictionary with correlation analysis results
        """
        if 'ecological_syndrome' not in df.columns:
            print("No syndrome assignments found. Run identify_syndromes_unsupervised first.")
            return {}
        
        correlation_results = {}
        
        # Analyze feature distributions by syndrome
        feature_cols = [col for col in self.eco_morph_features if col in df.columns]
        
        for syndrome in self.syndrome_types.keys():
            syndrome_mask = df['ecological_syndrome'] == syndrome
            if syndrome_mask.sum() > 0:
                syndrome_data = df[syndrome_mask][feature_cols]
                
                correlation_results[syndrome] = {
                    'n_samples': syndrome_mask.sum(),
                    'feature_means': syndrome_data.mean().to_dict(),
                    'feature_stds': syndrome_data.std().to_dict()
                }
        
        # If habitat information available, analyze habitat-syndrome association
        if habitat_column and habitat_column in df.columns:
            habitat_syndrome_crosstab = pd.crosstab(
                df[habitat_column], 
                df['ecological_syndrome'],
                normalize='columns'
            )
            correlation_results['habitat_association'] = habitat_syndrome_crosstab.to_dict()
        
        # Calculate morphological divergence between syndromes
        divergence_matrix = np.zeros((3, 3))
        syndrome_list = list(self.syndrome_types.keys())
        
        for i, syndrome1 in enumerate(syndrome_list):
            for j, syndrome2 in enumerate(syndrome_list):
                if i != j and syndrome1 in correlation_results and syndrome2 in correlation_results:
                    # Calculate Euclidean distance between mean feature vectors
                    means1 = np.array(list(correlation_results[syndrome1]['feature_means'].values()))
                    means2 = np.array(list(correlation_results[syndrome2]['feature_means'].values()))
                    divergence_matrix[i, j] = np.linalg.norm(means1 - means2)
        
        correlation_results['morphological_divergence'] = divergence_matrix
        
        self.eco_morph_correlations = correlation_results
        return correlation_results
    
    def visualize_syndrome_identification(self, df: pd.DataFrame, 
                                         output_path: str = None):
        """
        Create comprehensive visualization of ecological syndrome identification
        
        Args:
            df: DataFrame with syndrome assignments
            output_path: Optional path to save figure
        """
        if 'ecological_syndrome' not in df.columns:
            print("No syndrome assignments found. Run identify_syndromes_unsupervised first.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Prepare data
        feature_cols = [col for col in self.eco_morph_features if col in df.columns]
        X = df[feature_cols].dropna()
        syndromes = df.loc[X.index, 'ecological_syndrome']
        
        # 1. PCA visualization
        ax1 = axes[0, 0]
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(StandardScaler().fit_transform(X))
        
        for syndrome in self.syndrome_types.keys():
            mask = syndromes == syndrome
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       label=self.syndrome_types[syndrome]['name'],
                       color=self.syndrome_types[syndrome]['color'],
                       alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontweight='bold')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontweight='bold')
        ax1.set_title('Ecological Syndromes - PCA Projection', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. t-SNE visualization
        ax2 = axes[0, 1]
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(StandardScaler().fit_transform(X))
        
        for syndrome in self.syndrome_types.keys():
            mask = syndromes == syndrome
            ax2.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                       label=self.syndrome_types[syndrome]['name'],
                       color=self.syndrome_types[syndrome]['color'],
                       alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel('t-SNE 1', fontweight='bold')
        ax2.set_ylabel('t-SNE 2', fontweight='bold')
        ax2.set_title('Ecological Syndromes - t-SNE Projection', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Syndrome distribution pie chart
        ax3 = axes[0, 2]
        syndrome_counts = syndromes.value_counts()
        colors = [self.syndrome_types[s]['color'] for s in syndrome_counts.index]
        labels = [self.syndrome_types[s]['name'] for s in syndrome_counts.index]
        
        wedges, texts, autotexts = ax3.pie(syndrome_counts.values, labels=labels,
                                           colors=colors, autopct='%1.1f%%',
                                           startangle=90)
        ax3.set_title('Ecological Syndrome Distribution', fontweight='bold')
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        # 4. Feature importance for syndrome identification
        ax4 = axes[1, 0]
        
        # Calculate feature importance using Random Forest
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder
        
        le = LabelEncoder()
        y_encoded = le.fit_transform(syndromes)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y_encoded)
        
        importance = pd.Series(rf.feature_importances_, index=feature_cols)
        importance = importance.sort_values(ascending=True).tail(10)
        
        importance.plot(kind='barh', ax=ax4, color=self.syndrome_types['generalist']['color'])
        ax4.set_xlabel('Feature Importance', fontweight='bold')
        ax4.set_title('Key Features for Syndrome Identification', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 5. Morphological characteristics by syndrome
        ax5 = axes[1, 1]
        
        # Select key features to display
        key_features = ['eccentricity', 'circularity', 'streamlined_index']
        key_features = [f for f in key_features if f in df.columns]
        
        syndrome_means = df.groupby('ecological_syndrome')[key_features].mean()
        syndrome_means.T.plot(kind='bar', ax=ax5, 
                             color=[self.syndrome_types[s]['color'] 
                                   for s in syndrome_means.index])
        
        ax5.set_xlabel('Morphological Feature', fontweight='bold')
        ax5.set_ylabel('Mean Value', fontweight='bold')
        ax5.set_title('Mean Feature Values by Syndrome', fontweight='bold')
        ax5.legend(title='Syndrome', bbox_to_anchor=(1.05, 1))
        ax5.grid(True, alpha=0.3)
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 6. Confidence distribution
        ax6 = axes[1, 2]
        
        if 'syndrome_confidence' in df.columns:
            for syndrome in self.syndrome_types.keys():
                mask = syndromes == syndrome
                confidence = df.loc[syndromes[mask].index, 'syndrome_confidence']
                ax6.hist(confidence, alpha=0.6, bins=20,
                        label=self.syndrome_types[syndrome]['name'],
                        color=self.syndrome_types[syndrome]['color'],
                        edgecolor='black', linewidth=1)
            
            ax6.set_xlabel('Confidence Score', fontweight='bold')
            ax6.set_ylabel('Frequency', fontweight='bold')
            ax6.set_title('Syndrome Assignment Confidence', fontweight='bold')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        plt.suptitle('Ecological Syndrome Identification Analysis', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Syndrome visualization saved to: {output_path}")
        
        plt.show()
    
    def generate_syndrome_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate detailed syndrome identification report
        
        Args:
            df: DataFrame with syndrome assignments
            
        Returns:
            DataFrame with syndrome statistics
        """
        if 'ecological_syndrome' not in df.columns:
            print("No syndrome assignments found.")
            return None
        
        report_data = []
        
        for syndrome_key, syndrome_info in self.syndrome_types.items():
            syndrome_mask = df['ecological_syndrome'] == syndrome_key
            n_samples = syndrome_mask.sum()
            
            if n_samples > 0:
                syndrome_df = df[syndrome_mask]
                
                # Calculate statistics
                report_row = {
                    'Syndrome': syndrome_info['name'],
                    'Samples': n_samples,
                    'Percentage': f"{(n_samples/len(df))*100:.1f}%",
                    'Habitat': syndrome_info['habitat']
                }
                
                # Add mean confidence if available
                if 'syndrome_confidence' in syndrome_df.columns:
                    report_row['Mean Confidence'] = f"{syndrome_df['syndrome_confidence'].mean():.3f}"
                    report_row['Std Confidence'] = f"{syndrome_df['syndrome_confidence'].std():.3f}"
                
                # Add key morphological features
                for feature in ['eccentricity', 'circularity', 'streamlined_index']:
                    if feature in syndrome_df.columns:
                        report_row[f'Mean {feature}'] = f"{syndrome_df[feature].mean():.3f}"
                
                report_data.append(report_row)
        
        report_df = pd.DataFrame(report_data)
        
        print("\n" + "="*60)
        print("Ecological Syndrome Identification Report")
        print("="*60)
        print(report_df.to_string(index=False))
        
        return report_df


def main():
    """
    Demonstration of ecological syndrome identification
    """
    print("="*60)
    print("Ecological Syndrome Identifier")
    print("="*60)
    
    # Initialize identifier
    identifier = EcologicalSyndromeIdentifier()
    
    # Create synthetic demonstration data
    np.random.seed(42)
    n_samples = 200
    
    # Generate data with ecological patterns
    demo_data = pd.DataFrame({
        'sample_id': [f'sample_{i}' for i in range(n_samples)],
        'eccentricity': np.concatenate([
            np.random.normal(0.85, 0.05, 60),  # Rheophilic
            np.random.normal(0.35, 0.08, 70),  # Lentic
            np.random.normal(0.60, 0.10, 70)   # Generalist
        ]),
        'circularity': np.concatenate([
            np.random.normal(0.35, 0.08, 60),  # Rheophilic
            np.random.normal(0.75, 0.08, 70),  # Lentic
            np.random.normal(0.55, 0.10, 70)   # Generalist
        ]),
        'solidity': np.random.uniform(0.7, 0.95, n_samples),
        'extent': np.random.uniform(0.5, 0.8, n_samples),
        'compactness': np.random.uniform(10, 30, n_samples),
        'aspect_ratio': np.concatenate([
            np.random.normal(3.5, 0.5, 60),    # Rheophilic
            np.random.normal(1.5, 0.3, 70),    # Lentic
            np.random.normal(2.3, 0.4, 70)     # Generalist
        ]),
        'area': np.random.uniform(200, 1500, n_samples),
        'perimeter': np.random.uniform(100, 600, n_samples)
    })
    
    # Identify ecological syndromes
    demo_data = identifier.identify_syndromes_unsupervised(demo_data, method='ensemble')
    
    # Analyze morphology-ecology correlation
    correlations = identifier.analyze_morphology_ecology_correlation(demo_data)
    
    # Generate report
    report = identifier.generate_syndrome_report(demo_data)
    
    print("\n✅ Ecological syndrome identification complete!")


if __name__ == "__main__":
    main()