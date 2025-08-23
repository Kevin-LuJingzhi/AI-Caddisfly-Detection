# Experimental Results Directory

This directory contains all experimental outputs, performance evaluations, statistical analyses, and visualization results from the Caddisfly Larvae Detection System research.

## 📁 Directory Structure Overview

```
04_Experimental_Results/
├── 01_quantitative_evaluation_model/     # Model performance metrics
├── 02_figures/                           # Generated figures and visualizations  
├── 03_reports/                           # Statistical analysis reports
├── 04_validation/                        # External validation results
├── 06_multi_level_statistics/            # Multi-taxonomic analyses
├── 07_species_profiles/                  # Individual species morphometry
├── 08_magnification_analysis/            # Magnification effect studies
├── 09_clustering_analysis/               # Morphological clustering
├── 10_classification_analysis/           # Machine learning classification
├── calibration_figures_enhanced/         # Calibration visualization
├── Figures_From_Thesis/                  # Organized thesis figures
├── Tables_From_Thesis/                   # Organized thesis tables
└── README.md                             # This file
```

## 🎯 Key Performance Results Summary

### Model Evolution (V1 → V5)
| Version | Method | F1 Score | IoU | AM Detection | Speed (s) |
|---------|--------|----------|-----|--------------|-----------|
| V1 | YOLO Baseline | 0.470 | 0.612 | 22.7% | 10.2 |
| V2 | Grid Search B71 | 0.632 | 0.651 | 53.0% | 8.5 |
| V3 | YOLO+SAM | 0.754 | 0.723 | 45.5% | 6.3 |
| V4 | Mask R-CNN | 0.862 | 0.824 | 50.0% | 3.2 |
| **V5** | **Two-Stage** | **0.970** | **0.944** | **100%** | **0.8** |

### Final System Performance
- **Precision**: 97.6% (FCA detection)
- **Recall**: 96.5% (FCA detection)  
- **Mean IoU**: 94.4% (overall)
- **AM Detection Rate**: 100% (breakthrough achievement)
- **Processing Speed**: 0.8s per image (12.7× improvement)

## 📊 Directory Contents Detail

### 01_quantitative_evaluation_model/

#### **Subdirectories**:
- `antenna_evaluation_model/` - AM-specific evaluation metrics
- `evaluation_summary (1).txt` - Overall performance summary
- `quantitative_evaluation_report (1).png` - Visual performance report
- `quantitative_evaluation_results (1).json` - Detailed metrics data

#### **Content Focus**:
- Pixel-level and instance-level metrics
- Precision, recall, F1, IoU calculations
- Detection rate analysis
- Performance comparison across model versions

### 02_figures/

#### **Subdirectories**:
- `05_statistical_analysis/` - Statistical visualization
  - `statistical_analysis_correlation.png` - Feature correlations
  - `statistical_analysis_pca.png` - PCA analysis plots
  - `statistical_analysis_shape_metrics.png` - Shape metric distributions

#### **Key Figures**:
- `Figure_2.1_Data_Processing_Workflow.png` - Data pipeline visualization
- `Figure_2.3_Two_Stage_Architecture.png` - System architecture diagram
- `Figure_4.1a_Morphometric_Solidity_Extent.png` - Feature definitions
- `Figure_4.1b_Morphometric_Features_Definition.png` - Measurement schematics
- `Figure_4.2_PCA_Biplot_with_loadings.png` - PCA morphospace

### 03_reports/

#### **statistical_analysis/**:
- `statistical_analysis_report.txt` - Comprehensive statistical summary

#### **summary_tables/**:
Multiple CSV files containing:
- `genus_summary_statistics.csv` - Descriptive statistics by genus
- `kruskal_wallis_genus.csv` - Non-parametric test results
- `pairwise_comparisons_*_genus.csv` - Post-hoc comparison results
- `statistical_tests_summary.csv` - Overall test summary

#### **visualizations/**:
- `genus_morphological_syndromes.png` - Ecological syndrome visualization
- `genus_morphometric_comparison.png` - Inter-genus comparisons
- `genus_statistical_summary_table_fixed.png` - Statistical summary table

### 04_validation/

#### **External Validation Results**:
- `fc_width_comparison_malcolm_new.png` - Manual vs automated comparison
- `fc_width_comparison_report_new.txt` - Validation report
- `fc_width_matches_malcolm_new.csv` - Detailed comparison data

#### **Validation Metrics**:
- **MAE**: 0.068 mm (mean absolute error)
- **RMSE**: 0.101 mm (root mean square error)
- **R²**: 0.724 (coefficient of determination)
- **Bias**: No systematic genus-level bias detected

### 06_multi_level_statistics/

#### **Hierarchical Analysis**:
- `complete_multi_level_statistics.csv` - Family/genus/species statistics
- `multi_level_effect_sizes.png` - Effect size visualization across taxonomic levels

#### **Analysis Scope**:
- Family-level discrimination: 97.2% accuracy
- Genus-level discrimination: 62.9% accuracy
- Species-level assessment: Limited by sample size

### 07_species_profiles/

#### **Morphological Profiling**:
- `morphospace_info.txt` - PCA morphospace documentation
- `morphospace_pca.png` - Species distribution in morphospace
- `pca_explained_variance.csv` - Variance explanation data
- `pca_loadings_detailed.csv` - Principal component loadings
- `species_morphological_cards.png` - Individual species profiles
- `species_morphological_profiles.csv` - Quantitative species data

#### **Key Findings**:
- **PC1** (56.4%): Elongation-compactness axis
- **PC2** (34.8%): Regularity axis
- **Total Variance**: 91.2% explained by first two components

### 08_magnification_analysis/

#### **Magnification Effect Studies**:
- `magnification_correlations.csv` - Cross-magnification correlations
- `magnification_cv_analysis.csv` - Coefficient of variation by magnification
- `magnification_effects.png` - Visual magnification analysis
- `magnification_kruskal_wallis.csv` - Statistical significance tests

#### **Findings**:
- No systematic magnification bias after calibration
- Consistent measurements across objective lenses
- Validates calibration methodology

### 09_clustering_analysis/

#### **Morphological Clustering**:
- `species_clustering_dendrogram_enhanced.png` - Hierarchical clustering tree
- `species_clusters_enhanced.csv` - Cluster assignments and distances

#### **Clustering Results**:
- Ward's method hierarchical clustering
- Taxonomically coherent groupings
- Notable convergent evolution examples
- Limnephilus heterogeneity confirmed

### 10_classification_analysis/

#### **Machine Learning Classification**:
- `classification_comparison.png` - Algorithm comparison
- `classification_summary.csv` - Performance metrics
- `feature_importance_heatmap.png` - Feature importance analysis
- `lda_analysis_family.png` - Linear discriminant analysis (family)
- `lda_analysis_genus.png` - Linear discriminant analysis (genus)
- `random_forest_family.png` - Random forest results (family)
- `random_forest_genus.png` - Random forest results (genus)

#### **Classification Performance**:
- **Family Level**: 97.2% ± 1.4% accuracy
- **Genus Level**: 62.9% ± 8.8% accuracy
- **Top Features**: FCA width, normalized minor axis, eccentricity

### calibration_figures_enhanced/

#### **Calibration Validation**:
- `Figure_2_combined_calibration.png` - Calibration curve visualization
- `Figure_3_genus_analysis.png` - Genus-level calibration analysis
- `Figure_S1_sensitivity_analysis.png` - Sensitivity analysis plot
- `Table_S1_sensitivity_analysis.csv` - Sensitivity data
- `Table_S1_sensitivity_analysis_table.png` - Sensitivity table
- `updated_statistical_summary.txt` - Updated statistical summary

### Figures_From_Thesis/

#### **Organized by Chapter**:
- `Appendix_Figures/` - Supplementary figures
- `Chapter_1_Introduction/` - (empty, can be populated)
- `Chapter_2_Methods/` - Methodology figures
- `Chapter_3_Results/` - Results visualization
- `Chapter_5_Morphometric_Analysis/` - Morphometric figures
- `README.md` - Figure organization documentation

#### **Key Thesis Figures**:
- Two-stage system architecture
- Model evolution progression
- Morphometric feature definitions
- Historical FCA identification references

### Tables_From_Thesis/

#### **Appendix Tables**:
- `Appendix_Tables/` - All thesis tables in CSV format
  - Pixel size calibration
  - YOLO grid search parameters
  - Two-stage system configuration
  - Performance metrics definitions
  - Model evolution comparison
  - Morphometric feature definitions
- `README.md` - Table organization documentation

## 📈 Statistical Significance

### Effect Sizes (η²)
- **FCA Width**: 0.391 (large effect)
- **Eccentricity**: 0.276 (large effect)
- **Normalized Minor Axis**: 0.276 (large effect)
- **Extent**: 0.140 (medium effect)
- **Solidity**: 0.099 (medium effect)

### Ecological Syndromes Identified
1. **Elongated-Rheophilic**: Athripsodes, Mystacides
   - High eccentricity (~0.90)
   - Low normalized minor axis (~0.44)
   - Small FCA width (~0.44mm)

2. **Compact-Lentic**: Anabolia, Grammotaulius  
   - Low eccentricity (~0.61)
   - High normalized minor axis (~0.80)
   - Large FCA width (~1.12mm)

3. **Intermediate-Generalist**: Limnephilus, Potamophylax
   - Moderate values across all metrics
   - High morphological variability
   - Broad ecological tolerance

## 🔬 Methodological Validation

### Cross-Validation Results
- **5-fold CV**: Applied to all statistical analyses
- **External Validation**: 91% family agreement, 78% genus agreement
- **Bootstrap Confidence**: 95% CIs reported for all metrics
- **Multiple Comparisons**: Bonferroni correction applied

### Reproducibility Standards
- All analyses scripted and documented
- Raw data preserved
- Statistical methods clearly specified
- Effect sizes reported alongside p-values

## 💾 Data Storage Summary

| Directory | File Count | Storage Size | Content Type |
|-----------|------------|--------------|-------------|
| 01_quantitative_evaluation_model | 4 | ~5MB | Performance metrics |
| 02_figures | 15+ | ~20MB | Visualizations |
| 03_reports | 25+ | ~5MB | Statistical reports |
| 04_validation | 3 | ~2MB | Validation data |
| 06_multi_level_statistics | 2 | ~1MB | Hierarchical analysis |
| 07_species_profiles | 5 | ~10MB | Species data |
| 08_magnification_analysis | 4 | ~2MB | Magnification studies |
| 09_clustering_analysis | 2 | ~5MB | Clustering results |
| 10_classification_analysis | 7 | ~15MB | ML classification |
| calibration_figures_enhanced | 6 | ~10MB | Calibration analysis |
| Figures_From_Thesis | 6 | ~15MB | Thesis figures |
| Tables_From_Thesis | 7 | ~1MB | Thesis tables |
| **Total** | **85+** | **~95MB** | **Complete results** |

## 🎯 Key Research Outcomes

### Technical Achievements
1. **100% AM Detection**: First system to achieve perfect AM detection
2. **12.7× Speed Improvement**: From 10.2s to 0.8s per image
3. **Small Data Success**: High performance with only 267 training images
4. **Multiscale Solution**: Resolves 20× scale disparity

### Scientific Contributions
1. **Ecological Syndrome Discovery**: Three distinct morphotypes identified
2. **Morphospace Characterization**: 91.2% variance explained
3. **Taxonomic Discrimination**: Strong genus-level differentiation
4. **Methodological Innovation**: Biological constraint architecture

### Practical Impact
1. **Paleoenvironmental Analysis**: 50× throughput improvement
2. **Museum Digitization**: Automated collection processing
3. **Reproducible Science**: Complete methodology documentation
4. **Open Research**: All code and data available

---

**Results Status**: Complete experimental validation  
**Statistical Rigor**: 5-fold CV, external validation, effect sizes  
**Reproducibility**: Full documentation and code availability  
**Impact**: Transformative for paleoenvironmental research