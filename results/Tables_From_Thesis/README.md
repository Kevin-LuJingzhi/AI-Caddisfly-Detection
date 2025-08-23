# Thesis Tables Organization

This directory contains all tables extracted and generated from the final thesis (Thesis_LUJINGZHI_8.21.docx), organized by content type.

## Directory Structure

### Appendix_Tables/
Contains all appendix tables referenced in the thesis:

## Main Thesis Tables

### 1. Calibration and Technical Configuration Tables

#### **Appendix_Table_1_Pixel_Size_Calibration.csv**
- **Reference**: Appendix Table 1 in thesis
- **Description**: Pixel size calibration data derived from 1 mm/100-division stage micrometer
- **Content**: Objective magnifications (4×, 5×, 6.4×, 10×, 12.5×, 16×, 20×) with corresponding pixel sizes (µm/px)
- **Notes**: 4× and 10× from linear fits; others from direct readings

#### **Appendix_Table_2_YOLO_Grid_Search_Parameters.csv**
- **Reference**: Appendix Table 2 in thesis
- **Description**: YOLO hyperparameter grid search parameter space and B71 optimal configuration
- **Content**: Complete search space (96 combinations) and optimal B71 configuration
- **Key Finding**: YOLOv8s + AdamW + 0.005 LR + 0.95 momentum + 320px + 150 epochs

#### **Appendix_Table_3_Two_Stage_System_Configuration.csv**
- **Reference**: Appendix Table 3 in thesis
- **Description**: Complete configuration details for the two-stage detection system
- **Content**: 
  - Stage 1 (FCA Detection): Mask R-CNN, 320px, anchor ratios [0.5, 1.0, 2.0]
  - Stage 2 (AM Segmentation): Specialized Mask R-CNN, 720px ROI, anchor ratios [0.125-8]
  - Performance metrics: 97.6% precision, 96.5% recall, 100% AM detection

### 2. Performance Evaluation Tables

#### **Appendix_Table_Performance_Metrics_Definitions.csv**
- **Reference**: Appendix Table 1 (Performance section) in thesis
- **Description**: Comprehensive definitions of evaluation metrics used throughout the study
- **Content**: Pixel-level, instance-level, speed, and specialized metrics with formulas

#### **Appendix_Table_Model_Evolution_V1_V5.csv**
- **Reference**: Appendix Table 2 (Performance section) in thesis
- **Description**: Complete model evolution performance comparison from V1 (baseline) to V5 (two-stage)
- **Content**: Precision, Recall, F1, IoU, AM Detection Rate, and Speed for all 5 versions
- **Key Achievement**: V5 achieves 100% AM detection with 12.7× speed improvement

### 3. Morphometric Analysis Tables

#### **Appendix_Table_Morphometric_Feature_Definitions.csv**
- **Reference**: Appendix Table 3 (Morphometric section) in thesis
- **Description**: Mathematical definitions and properties of six morphometric features
- **Content**: FC width, circularity, eccentricity, solidity, extent, normalized minor axis
- **Properties**: Scale-invariant, rotation-invariant descriptors for robust comparison

#### **Appendix_Table_4_Statistical_Summary_Morphometric_Traits.csv**
- **Reference**: Appendix Table 4 in thesis
- **Description**: Statistical summary of morphometric traits across 16 genera
- **Content**: Mean ± SD, range, CV, Kruskal-Wallis H, p-values, effect sizes (η²)
- **Key Finding**: FC width shows largest effect (η² = 0.391), spanning 0.439-1.117 mm

### 4. Existing Related Tables (Cross-Reference)

The following tables exist elsewhere in the project and relate to thesis content:

#### **Calibration Sensitivity Analysis**
- **Location**: `calibration_figures_enhanced/Table_S1_sensitivity_analysis.csv`
- **Description**: Sensitivity analysis for calibration coefficient uncertainty
- **Content**: Low/Mid/High scenarios with Kruskal-Wallis p-values and LDA accuracy

#### **Greenwood Collection Inventory**
- **Location**: `The_Greenwood_Collection.Inventory.xlsx`
- **Description**: Complete specimen inventory from the Natural History Museum collection
- **Content**: Taxonomic identifications, slide references, and metadata

## Table Mapping to Thesis References

| Thesis Reference | File Location | Content Type | Status |
|-----------------|---------------|--------------|---------|
| Appendix Table 1 | Appendix_Table_1_Pixel_Size_Calibration.csv | Technical calibration | Generated |
| Appendix Table 2 | Appendix_Table_2_YOLO_Grid_Search_Parameters.csv | Hyperparameter optimization | Generated |
| Appendix Table 3 | Appendix_Table_3_Two_Stage_System_Configuration.csv | System architecture | Generated |
| Appendix Table 4 | Table_S1_sensitivity_analysis.csv | Calibration sensitivity | Existing |
| Appendix Table 1 (Perf) | Appendix_Table_Performance_Metrics_Definitions.csv | Metric definitions | Generated |
| Appendix Table 2 (Perf) | Appendix_Table_Model_Evolution_V1_V5.csv | Performance evolution | Generated |
| Appendix Table 3 (Morph) | Appendix_Table_Morphometric_Feature_Definitions.csv | Feature definitions | Generated |
| Appendix Table 4 (Morph) | genus_summary_statistics_complete.csv | Statistical summary | Existing |

## Key Technical Specifications from Tables

### Model Performance Evolution
- **V1 → V5 Improvement**: F1 score 0.470 → 0.970 (+106%)
- **Speed Optimization**: 10.2s → 0.8s per image (12.7× faster)
- **AM Detection Breakthrough**: 22.7% → 100% detection rate

### Two-Stage Architecture
- **Stage 1**: 320px resolution, 97.6% precision, 96.5% recall
- **Stage 2**: 720px ROI, 100% AM detection, 71.4% pixel precision
- **Key Innovation**: Hierarchical processing resolving 20× scale disparity

### Morphometric Analysis
- **Sample Size**: 129 specimens from 16 genera
- **Variance Explained**: 91.2% (PC1: 56.4%, PC2: 34.8%)
- **Classification Accuracy**: 97.2% family-level, 62.9% genus-level
- **Effect Sizes**: FC width (η² = 0.391), eccentricity (η² = 0.276)

## Data Quality and Validation

- **Cross-validation**: 5-fold CV for all statistical analyses
- **Calibration Validation**: R² = 0.724, MAE = 0.068 mm, RMSE = 0.101 mm
- **External Validation**: 91% family agreement, 78% genus agreement with expert IDs
- **Statistical Significance**: Multiple Kruskal-Wallis tests with Bonferroni correction

## Notes

- All tables maintain the original thesis formatting and precision
- Statistical significance levels: *** p < 0.001; ** p < 0.01; * p < 0.05
- Effect sizes reported as η² (eta-squared) for Kruskal-Wallis tests
- Random baseline for classification: ~12% (genus-level), ~33% (family-level)

Last Updated: August 2024