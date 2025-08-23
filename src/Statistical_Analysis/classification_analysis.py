# -*- coding: utf-8 -*-
"""
Classification Analysis for Caddisfly Shape Morphology
This module performs comprehensive classification analyses including:
- Linear Discriminant Analysis (LDA)
- Random Forest classification with feature importance
- Multi-threshold classification for imbalanced datasets
- Cross-validation and performance evaluation
- Handling of class imbalance through various strategies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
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

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 15
})

def create_classification_directory(base_path):
    """
    Create directory for classification results
    
    Parameters:
    -----------
    base_path : str
        Base path for output directory
        
    Returns:
    --------
    str : Path to created directory
    """
    class_dir = os.path.join(base_path, "10_classification_analysis")
    os.makedirs(class_dir, exist_ok=True)
    print(f"✓ Created: {class_dir}")
    return class_dir

def perform_lda_analysis(df, output_dir, target='genus', min_samples=5):
    """
    Perform Linear Discriminant Analysis
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
    target : str
        Target variable for classification ('genus', 'species', or 'family')
    min_samples : int
        Minimum samples per group for inclusion
        
    Returns:
    --------
    tuple : (results_dict, lda_model, scaler)
    """
    print(f"\n{'='*60}")
    print(f"Linear Discriminant Analysis - {target.upper()} level")
    print(f"{'='*60}")
    
    # Prepare data
    features = ['fc_width_mm_final', 'circularity', 'eccentricity',
               'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing features
    features = [f for f in features if f in df.columns]
    
    if len(features) < 2:
        print(f"Not enough features for LDA (found {len(features)})")
        return None, None, None
    
    # Filter groups with sufficient samples
    group_counts = df[target].value_counts()
    valid_groups = group_counts[group_counts >= min_samples].index
    
    if len(valid_groups) < 2:
        print(f"Not enough {target}s with sufficient samples")
        return None, None, None
    
    df_lda = df[df[target].isin(valid_groups)].copy()
    
    # Remove rows with missing values
    df_lda = df_lda.dropna(subset=features + [target])
    
    X = df_lda[features].values
    y = df_lda[target].values
    
    print(f"Analyzing {len(valid_groups)} {target}s with {len(df_lda)} samples")
    print(f"Features used: {', '.join(features)}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform LDA
    lda = LinearDiscriminantAnalysis()
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(lda, X_scaled, y, cv=cv)
    
    print(f"Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    
    # Fit LDA for visualization
    try:
        X_lda = lda.fit_transform(X_scaled, y)
    except Exception as e:
        print(f"LDA failed: {str(e)}")
        return None, None, None
    
    # Calculate explained variance ratio
    explained_variance = lda.explained_variance_ratio_
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: LDA scatter plot
    ax1 = axes[0]
    
    unique_groups = np.unique(y)
    colors = sns.color_palette('husl', len(unique_groups))
    
    # Handle case where we only have 1 discriminant
    if X_lda.shape[1] == 1:
        # Create a jittered y-axis for visualization
        for idx, group in enumerate(unique_groups):
            mask = y == group
            y_jitter = np.random.normal(0, 0.1, size=np.sum(mask))
            ax1.scatter(X_lda[mask, 0], y_jitter,
                       label=group, color=colors[idx], alpha=0.6, s=60,
                       edgecolors='black', linewidth=0.5)
        ax1.set_ylabel('(jittered for visualization)', fontweight='bold')
    else:
        # Normal 2D plot
        for idx, group in enumerate(unique_groups):
            mask = y == group
            ax1.scatter(X_lda[mask, 0], X_lda[mask, 1],
                       label=group, color=colors[idx], alpha=0.6, s=60,
                       edgecolors='black', linewidth=0.5)
        ax1.set_ylabel(f'LD2 ({explained_variance[1]:.1%})', fontweight='bold')
    
    ax1.set_xlabel(f'LD1 ({explained_variance[0]:.1%})', fontweight='bold')
    ax1.set_title(f'LDA Projection - {target.capitalize()}', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Feature coefficients
    ax2 = axes[1]
    
    # Get LDA coefficients
    if len(lda.coef_) == 1:
        coefficients = np.abs(lda.coef_[0])
    else:
        # Average absolute coefficients across all discriminants
        coefficients = np.mean(np.abs(lda.coef_), axis=0)
    
    feature_importance = pd.DataFrame({
        'feature': features,
        'coefficient': coefficients
    }).sort_values('coefficient', ascending=True)
    
    y_pos = np.arange(len(features))
    bars = ax2.barh(y_pos, feature_importance['coefficient'].values,
                     color=COLORS['primary'], alpha=0.8)
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feature_importance['feature'].str.replace('_', ' ').str.title())
    ax2.set_xlabel('Absolute Coefficient', fontweight='bold')
    ax2.set_title('LDA Feature Importance', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add values on bars
    for bar in bars:
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2,
                f'{width:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.suptitle(f'Linear Discriminant Analysis - {target.capitalize()} Classification',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'lda_analysis_{target}.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ LDA plot saved to: {output_file}")
    
    # Save results
    results = {
        'target': target,
        'n_groups': len(unique_groups),
        'n_samples': len(X),
        'n_features': len(features),
        'n_components': len(explained_variance),
        'explained_variance': explained_variance.tolist(),
        'cv_accuracy_mean': cv_scores.mean(),
        'cv_accuracy_std': cv_scores.std(),
        'features': features
    }
    
    return results, lda, scaler

def perform_random_forest_analysis(df, output_dir, target='genus', min_samples=5):
    """
    Perform Random Forest classification and feature importance analysis
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with morphological measurements
    output_dir : str
        Directory to save output files
    target : str
        Target variable for classification
    min_samples : int
        Minimum samples per group for inclusion
        
    Returns:
    --------
    tuple : (results_dict, rf_model)
    """
    print(f"\n{'='*60}")
    print(f"Random Forest Analysis - {target.upper()} level")
    print(f"{'='*60}")
    
    # Prepare data
    features = ['fc_width_mm_final', 'circularity', 'eccentricity',
               'solidity', 'extent', 'normalized_minor_axis']
    
    # Filter existing features
    features = [f for f in features if f in df.columns]
    
    if len(features) < 2:
        print(f"Not enough features for Random Forest (found {len(features)})")
        return None, None
    
    # Filter groups
    group_counts = df[target].value_counts()
    valid_groups = group_counts[group_counts >= min_samples].index
    
    if len(valid_groups) < 2:
        print(f"Not enough {target}s with sufficient samples")
        return None, None
    
    df_rf = df[df[target].isin(valid_groups)].copy()
    df_rf = df_rf.dropna(subset=features + [target])
    
    X = df_rf[features].values
    y = df_rf[target].values
    
    print(f"Analyzing {len(valid_groups)} {target}s with {len(df_rf)} samples")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train Random Forest with class weighting
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', 
                                random_state=42, n_jobs=-1)
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X, y_encoded, cv=cv)
    cv_balanced = cross_val_score(rf, X, y_encoded, cv=cv, scoring='balanced_accuracy')
    
    print(f"Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"Cross-validation balanced accuracy: {cv_balanced.mean():.3f} ± {cv_balanced.std():.3f}")
    
    # Split data for confusion matrix
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    # Fit and predict
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    # Calculate metrics
    test_accuracy = accuracy_score(y_test, y_pred)
    test_balanced = balanced_accuracy_score(y_test, y_pred)
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Feature importance
    ax1 = axes[0]
    
    sns.barplot(data=feature_importance, y='feature', x='importance',
                ax=ax1, palette='viridis')
    ax1.set_xlabel('Importance', fontweight='bold')
    ax1.set_ylabel('')
    ax1.set_title('Random Forest Feature Importance', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Format feature names
    ax1.set_yticklabels([f.replace('_', ' ').title() for f in feature_importance['feature']])
    
    # Add values
    for idx, row in feature_importance.iterrows():
        ax1.text(row['importance'], list(feature_importance['feature']).index(row['feature']),
                f'{row["importance"]:.3f}', va='center', fontweight='bold')
    
    # Plot 2: Confusion matrix
    ax2 = axes[1]
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Limit to top classes for readability
    if len(le.classes_) > 10:
        # Find top 10 classes by frequency
        top_indices = np.argsort(np.bincount(y_encoded))[-10:]
        cm_subset = cm[np.ix_(top_indices, top_indices)]
        labels_subset = le.classes_[top_indices]
        title_suffix = " (Top 10)"
    else:
        cm_subset = cm
        labels_subset = le.classes_
        title_suffix = ""
    
    # Plot confusion matrix
    sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=labels_subset,
                yticklabels=labels_subset,
                cbar_kws={'label': 'Count'})
    ax2.set_xlabel('Predicted', fontweight='bold')
    ax2.set_ylabel('Actual', fontweight='bold')
    ax2.set_title(f'Confusion Matrix (Test Set){title_suffix}', fontsize=14, fontweight='bold')
    
    # Rotate labels if many classes
    if len(labels_subset) > 5:
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)
    
    plt.suptitle(f'Random Forest Classification - {target.capitalize()}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'random_forest_{target}.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Random Forest plot saved to: {output_file}")
    
    print(f"Test set accuracy: {test_accuracy:.3f}")
    print(f"Test set balanced accuracy: {test_balanced:.3f}")
    
    # Save detailed results
    results = {
        'target': target,
        'n_groups': len(valid_groups),
        'n_samples': len(X),
        'n_features': len(features),
        'cv_accuracy_mean': cv_scores.mean(),
        'cv_accuracy_std': cv_scores.std(),
        'cv_balanced_mean': cv_balanced.mean(),
        'cv_balanced_std': cv_balanced.std(),
        'test_accuracy': test_accuracy,
        'test_balanced': test_balanced,
        'feature_importance': feature_importance.to_dict('records')
    }
    
    return results, rf

def perform_multi_threshold_classification(df, features, thresholds, output_dir):
    """
    Perform classification at multiple sample size thresholds for imbalanced data
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    features : list
        List of feature columns
    thresholds : list
        List of minimum sample thresholds
    output_dir : str
        Output directory
        
    Returns:
    --------
    pandas.DataFrame : Results summary
    """
    print(f"\n{'='*60}")
    print("Multi-threshold Classification Analysis")
    print(f"{'='*60}")
    
    results_summary = []
    
    # Create figure for comparison
    fig, axes = plt.subplots(len(thresholds), 3, figsize=(18, 5*len(thresholds)))
    if len(thresholds) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, min_samples in enumerate(thresholds):
        print(f"\nAnalyzing threshold: ≥{min_samples} samples per genus")
        
        # Get genera meeting threshold
        genus_counts = df['genus'].value_counts()
        valid_genera = genus_counts[genus_counts >= min_samples].index
        
        if len(valid_genera) < 2:
            print("Too few genera for classification")
            continue
        
        # Filter data
        df_filtered = df[df['genus'].isin(valid_genera)].copy()
        df_clean = df_filtered.dropna(subset=features + ['genus'])
        
        print(f"Genera: {len(valid_genera)}, Samples: {len(df_clean)}")
        
        # Prepare data
        X = df_clean[features].values
        y = df_clean['genus'].values
        
        # Encode labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
        )
        
        # Models to compare
        models = {
            'LDA': LinearDiscriminantAnalysis(),
            'RF (Balanced)': RandomForestClassifier(
                n_estimators=100, class_weight='balanced', random_state=42
            ),
            'RF (SMOTE)': Pipeline([
                ('sampler', SMOTE(random_state=42, k_neighbors=min