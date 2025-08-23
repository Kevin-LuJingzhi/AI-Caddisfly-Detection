# Datasets Directory

This directory contains all data used in the Caddisfly Larvae Detection System, including raw microscope images, annotations, calibration data, and processed results.

## 📁 Directory Structure

```
03_Datasets/
├── Annotations/                    # Annotation files in various formats
├── Calibration_Data/               # Measurement calibration datasets
├── Processed_Data/                 # Statistical analysis results
├── Raw_Images/                     # Original microscope images (267 files)
├── output_masks/                   # Generated segmentation masks (267 files)
└── README.md                      # This file
```

## 📊 Dataset Overview

- **Total Images**: 267 high-resolution microscope images
- **Image Sources**: Natural History Museum's Greenwood Collection
- **Specimens**: 129 caddisfly larvae from 16 genera
- **Magnifications**: 4×, 5×, 6.4×, 10×, 12.5×, 16×, 20×
- **Resolution**: ~5184×3456 pixels (~18MP)
- **Quality Control**: 4-stage filtering (343 → 267 images retained)
- **Train/Val Split**: 213 training, 54 validation images

## 🔬 Data Contents

### Annotations/

#### **antenna_annotations.json**
- **Format**: JSON annotation file
- **Purpose**: Anterior margin (AM) specific annotations
- **Content**: Polygon coordinates for AM structures
- **Usage**: Training the second stage AM segmenter
- **Annotation Tool**: LabelMe with custom polygons

#### **coco_instances_results.json**
- **Format**: COCO format dataset
- **Purpose**: Instance segmentation training data
- **Content**: 
  - Image metadata
  - Polygon annotations for FCA and AM
  - Category definitions
  - Bounding box coordinates
- **Processing**: Douglas-Peucker simplified (ε = 0.01 × perimeter)

#### **metrics.json**
- **Format**: JSON metrics file
- **Purpose**: Annotation quality metrics
- **Content**:
  - Annotation statistics
  - Quality control results
  - Distribution analysis
  - Validation metrics

### Calibration_Data/

#### **The_Greenwood_Collection.Inventory.xlsx**
- **Format**: Excel spreadsheet
- **Purpose**: Complete specimen inventory
- **Content**:
  - Taxonomic identifications
  - Slide references
  - Geographic origins
  - Collection metadata
  - Expert annotations
- **Size**: Complete museum collection data
- **Usage**: Cross-validation with automated identifications

#### **fc_width_matches_malcolm_new.csv**
- **Format**: CSV data file
- **Purpose**: Manual vs automated measurement comparison
- **Content**:
  - FCA width measurements (manual)
  - Automated measurement results
  - Calibration coefficients
  - Accuracy assessment data
- **Statistics**: MAE = 0.068mm, RMSE = 0.101mm, R² = 0.724

#### **shape_analysis_phase1_malcolm_calibrated_fixed.csv**
- **Format**: CSV data file
- **Purpose**: Calibrated morphometric measurements
- **Content**:
  - 6 morphometric features per specimen
  - Calibrated measurements in mm
  - Quality control flags
  - Taxonomic assignments

### Processed_Data/

#### **complete_multi_level_statistics.csv**
- **Format**: CSV statistical data
- **Purpose**: Multi-taxonomic level statistical analysis
- **Content**:
  - Family-level statistics
  - Genus-level comparisons
  - Species-level assessments
  - Effect sizes and p-values
- **Analysis**: Kruskal-Wallis tests with Bonferroni correction

#### **statistical_analysis_report.txt**
- **Format**: Text report
- **Purpose**: Comprehensive statistical analysis summary
- **Content**:
  - Descriptive statistics
  - Significance test results
  - Effect size interpretations
  - Confidence intervals

### Raw_Images/ (267 files)

#### Image Naming Convention
- **Format**: Various naming schemes
- **Examples**: 
  - `(1)4X1X.jpg` - Numbered series with magnification
  - `Limnephilus_affinis_x10_x1.0 ver 3.jpg` - Species with magnification
  - `2025-06-04 13-53-40 (A,R8,S4)10X1X_1.jpg` - Timestamped captures

#### Image Specifications
- **Resolution**: 5184×3456 pixels (some minor variations)
- **Format**: JPEG (24-bit RGB)
- **Size Range**: 2-8 MB per image
- **Quality**: High quality with Köhler illumination
- **Microscope**: Carl Zeiss trinocular compound microscope
- **Camera**: Canon EOS with adapter

#### Magnification Distribution
| Magnification | Count | Pixel Size (μm/px) | Primary Use |
|---------------|-------|-------------------|-------------|
| 4× | ~45 images | 1.625 | Overview images |
| 10× | ~180 images | 0.65 | Standard analysis |
| 12.5× | ~25 images | 0.52 | Detailed features |
| 16× | ~10 images | 0.40625 | High resolution |
| 20× | ~5 images | 0.325 | Ultra-fine details |
| Other | ~2 images | Variable | Special cases |

### output_masks/ (267 files)

#### **Mask Files**
- **Format**: PNG binary masks
- **Naming**: `{original_filename}_mask.png`
- **Purpose**: Segmentation results from detection pipeline
- **Content**:
  - FCA segmentation masks
  - AM segmentation masks (where detected)
  - Binary pixel values (0/255)
- **Usage**: Morphometric feature extraction

## 🎯 Data Quality

### Quality Control Pipeline
1. **Initial Collection**: 343 images collected
2. **Visibility Filter**: Remove poor target visibility
3. **Fragmentation Filter**: Exclude heavily fragmented specimens
4. **Structure Filter**: Require identifiable plate structures
5. **Blur Filter**: Remove edge blur or target blur
6. **Final Dataset**: 267 high-quality images (77.8% retention)

### Annotation Standards
- **Tool**: LabelMe with adjustable-vertex polygons
- **Method**: Tight boundary tracing
- **Verification**: Multi-round quality control
- **Minimum Area**: 100 pixel threshold
- **Consistency**: Cross-annotator harmonization
- **Documentation**: Adjudication notes maintained

## 📐 Measurement Calibration

### Calibration Method
- **Standard**: 1mm/100-division stage micrometer
- **Approach**: Linear fit for 4× and 10×, direct reading for others
- **Validation**: Cross-validation against expert measurements
- **Accuracy**: Strong correlation with manual measurements
- **Application**: All morphometric measurements calibrated to mm

### Pixel-to-Physical Conversion
```
Physical_size (mm) = Pixel_measurement × Calibration_factor (μm/px) / 1000
```

## 🧬 Taxonomic Coverage

### Genera Represented (16 genera, n≥3)
| Genus | Sample Size | Species Count | Habitat Preference |
|-------|-------------|---------------|-------------------|
| Limnephilus | 75 | 41 | Generalist |
| Anabolia | 10 | 7 | Lentic |
| Potamophylax | 10 | 4 | Variable |
| Stenophylax | 7 | 4 | Lentic |
| Athripsodes | 6 | 3 | Rheophilic |
| Others | 21 | Various | Mixed |

### Family Distribution
- **Limnephilidae**: 95+ specimens (majority)
- **Leptoceridae**: 6 specimens
- **Lepidostomatidae**: 1 specimen
- **Total Coverage**: 32.7% of 49 identified genera

## 💾 Storage Information

### File Sizes
- **Raw Images**: ~1.2 GB (267 files)
- **Output Masks**: ~100 MB (267 files)
- **Annotations**: ~5 MB (JSON files)
- **Calibration Data**: ~2 MB (CSV/Excel files)
- **Total Dataset**: ~1.3 GB

### Data Integrity
- ✅ All original images preserved
- ✅ Annotations validated
- ✅ Calibration verified
- ✅ Quality control documented
- ✅ Backup copies maintained

## 🔄 Data Processing Pipeline

1. **Image Acquisition** → Carl Zeiss microscope + Canon EOS
2. **Quality Filtering** → 4-stage pipeline (343→267 images)
3. **Annotation** → LabelMe polygon tracing
4. **Format Conversion** → COCO JSON generation
5. **Calibration** → Stage micrometer measurements
6. **Validation** → Expert comparison
7. **Processing** → Model training and inference

## 📚 Usage Guidelines

### For Model Training
1. Use `coco_instances_results.json` for Detectron2
2. Apply stratified 80/20 split
3. Implement conservative augmentation
4. Validate with expert measurements

### For Analysis
1. Load calibration data for measurements
2. Use `output_masks/` for morphometric analysis
3. Cross-reference with Greenwood Collection inventory
4. Apply quality filters as documented

### For Validation
1. Compare with `fc_width_matches_malcolm_new.csv`
2. Use multi-level statistics for context
3. Verify against expert identifications
4. Apply appropriate statistical tests

---

**Dataset Status**: Complete and validated  
**Quality**: Museum-grade scientific data  
**Usage**: Academic research and AI model training  
**Maintenance**: Regularly verified and updated