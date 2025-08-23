# Caddisfly Larvae Detection System - Source Code

## 📋 Overview

This repository contains the complete source code implementation for the **Automated Two-Stage Deep Learning Pipeline for Detecting and Measuring Fossil Caddisfly Larvae (Trichoptera) in Quaternary Sediments**. The system achieves 97.6% precision, 96.5% recall, and 100% anterior margin (AM) detection rate through an innovative two-stage architecture.

**Author**: Lu Jingzhi  
**Institution**: Natural History Museum & Imperial College London  
**Year**: 2024  
**MSc Programme**: Taxonomy, Biodiversity and Evolution

## 🎯 Key Achievements

- **Performance**: 10.2s → 0.8s inference speed (12.7× acceleration)
- **Accuracy**: 94.4% mean IoU, 100% AM instance detection
- **Dataset**: 267 high-resolution microscope images
- **Innovation**: Two-stage detection resolving 20× scale disparity

## 📁 Directory Structure

```
02_Source_Code/
├── Data_Preprocessing/          # Data preparation and annotation tools
├── Detectron2_Implementation/   # Mask R-CNN and two-stage system
├── Statistical_Analysis/        # Morphometric and ecological analysis
├── Utility_Scripts/            # Visualization and tracking tools
└── YOLO_Experiments/           # YOLOv8 baseline experiments
```

## 🔧 Module Descriptions

### 1. Data_Preprocessing/
**Purpose**: Data preparation, annotation processing, and quality control

| File | Description | Key Features |
|------|-------------|--------------|
| `labelme_annotation_processor.py` | Labelme annotation handler | Multi-round polygon processing, quality control |
| `coco_format_converter.py` | COCO JSON converter | Detectron2 compatibility, polygon simplification |
| `stratified_data_splitter.py` | Dataset stratification | 80/20 split with distribution preservation |
| `adaptive_roi_extraction.py` | ROI extraction strategy | 10-15% margin adaptive extraction |
| `douglas_peucker_simplification.py` | Polygon simplification | ε = 0.01 × perimeter optimization |
| `morphological_mask_enhancement.py` | Mask enhancement | Multi-directional structural elements |
| `pixel_length_calibration.py` | Microscope calibration | Objective-specific pixel-to-mm conversion |
| `data_quality_filter.py` | Quality filtering | 4-stage filtering pipeline |

### 2. Detectron2_Implementation/
**Purpose**: Core detection system with Mask R-CNN and two-stage architecture

| File | Description | Key Features |
|------|-------------|--------------|
| `two_stage_quantitative_evaluator.py` | Two-stage system evaluator | Comprehensive performance metrics |
| `fca_detector.py` | Stage 1: FCA detector | 320px resolution, anchor ratios [0.5, 1.0, 2.0] |
| `am_segmenter.py` | Stage 2: AM segmenter | 720px ROI, specialized loss weighting |
| `train_mask_rcnn.py` | Main training pipeline | 5-fold cross-validation |
| `dual_evaluation_metrics.py` | Evaluation system | Pixel and instance-level metrics |
| `inference_speed_optimizer.py` | Speed optimization | Mixed precision, tensor parallelization |
| `gpu_memory_manager.py` | Memory management | Dynamic batch sizing, overflow protection |
| `detection_result_visualizer.py` | Result visualization | Confidence scoring, batch visualization |
| `training_dynamics_monitor.py` | Training monitor | Real-time loss tracking, checkpoint management |
| `unified_detector.py` | Unified detection pipeline | End-to-end detection system |
| `train_antenna_detector.py` | AM-specific trainer | Specialized anterior margin detection |
| `train_main_specimen_detector.py` | FCA trainer | Main specimen detection |
| `config.yaml` | Detectron2 configuration | Model hyperparameters |

### 3. Statistical_Analysis/
**Purpose**: Morphometric analysis and ecological pattern recognition

| File | Description | Key Features |
|------|-------------|--------------|
| `morphometric_analysis.py` | Core morphometric analysis | PCA (91.2% variance), shape metrics |
| `morphometric_feature_extractor.py` | Feature extraction | 6 shape descriptors, calibration integration |
| `ecological_syndrome_clustering.py` | Ecological clustering | 3 syndromes: rheophilic, lentic, generalist |
| `ecological_syndrome_identifier.py` | Syndrome identification | Unsupervised pattern recognition |
| `multi_level_morphological_assessment.py` | Hierarchical analysis | Family, genus, species level assessment |
| `pca_morphospace_analysis.py` | PCA morphospace | 91.2% variance explained |
| `classification_analysis.py` | ML classification | Random Forest, LDA performance |
| `calibration_analysis.py` | Calibration validation | Linear calibration (R² = 0.724) |
| `malcolm_comparison_new.py` | Reference comparison | Validation against manual measurements |
| `advanced_statistical_analysis.py` | Advanced statistics | Effect sizes, Kruskal-Wallis tests |
| `basic_statistical_analysis.py` | Basic statistics | Descriptive statistics, distributions |

### 4. Utility_Scripts/
**Purpose**: Visualization and performance tracking utilities

| File | Description | Key Features |
|------|-------------|--------------|
| `model_evolution_tracker.py` | Model version tracking | V1-V5 evolution visualization |
| `performance_radar_charts.py` | Performance visualization | 6-dimensional radar charts |
| `half_mask_visualization.py` | Mask visualization | Semi-transparent overlay strategy |

### 5. YOLO_Experiments/
**Purpose**: YOLOv8 baseline experiments and optimization

| File | Description | Key Features |
|------|-------------|--------------|
| `yolo_train.py` | YOLOv8 training | Baseline model implementation |
| `yolo_hyperparameter_search.py` | Grid search | 96 configuration optimization |
| `config_B71.yaml` | Optimal configuration | Best performing YOLOv8s setup |
| `yolo_sam_inference.py` | YOLO+SAM hybrid | Segment Anything integration |
| `yolo_data_preprocessing.py` | Data preprocessing | Image resizing, augmentation |
| `dataset_preparation.py` | Dataset setup | YOLO format preparation |
| `visualization.py` | Result visualization | Detection overlay rendering |

## 🚀 Quick Start

### Prerequisites

```bash
# Core dependencies
pip install torch torchvision detectron2
pip install ultralytics  # For YOLO
pip install opencv-python pandas numpy matplotlib seaborn
pip install scikit-learn scipy
```

### Basic Usage

#### 1. Data Preparation
```python
from Data_Preprocessing.labelme_annotation_processor import LabelmeAnnotationProcessor
from Data_Preprocessing.coco_format_converter import COCOFormatConverter
from Data_Preprocessing.stratified_data_splitter import StratifiedDataSplitter

# Process annotations
processor = LabelmeAnnotationProcessor(minimum_area_threshold=100)
results = processor.process_annotation_file("path/to/annotation.json")

# Convert to COCO format
converter = COCOFormatConverter()
coco_dataset = converter.convert_labelme_dataset("path/to/labelme_dir")

# Create train/val split
splitter = StratifiedDataSplitter(train_ratio=0.8)
train_data, val_data = splitter.perform_stratified_split(coco_dataset)
```

#### 2. Two-Stage Detection
```python
from Detectron2_Implementation.fca_detector import FCADetector
from Detectron2_Implementation.am_segmenter import AMSegmenter

# Stage 1: Detect FCA
fca_detector = FCADetector(config_path="config.yaml")
fca_results = fca_detector.detect(image)

# Stage 2: Segment AM within ROI
am_segmenter = AMSegmenter()
am_results = am_segmenter.segment_within_roi(image, fca_results)
```

#### 3. Morphometric Analysis
```python
from Statistical_Analysis.morphometric_feature_extractor import MorphometricFeatureExtractor
from Statistical_Analysis.ecological_syndrome_identifier import EcologicalSyndromeIdentifier

# Extract features
extractor = MorphometricFeatureExtractor(calibration_width_mm=10.0)
features = extractor.extract_features(binary_mask)

# Identify ecological syndromes
identifier = EcologicalSyndromeIdentifier()
syndromes = identifier.identify_syndromes_unsupervised(features_df)
```

## 📊 Performance Metrics

### Model Evolution (V1 → V5)

| Version | F1 Score | IoU | AM Detection | Speed (s) | Key Innovation |
|---------|----------|-----|--------------|-----------|----------------|
| V1 | 0.470 | 0.612 | 22.7% | 10.2 | Baseline YOLO |
| V2 | 0.632 | 0.651 | 53.0% | 8.5 | Grid Search (B71) |
| V3 | 0.754 | 0.723 | 45.5% | 6.3 | YOLO+SAM |
| V4 | 0.862 | 0.824 | 50.0% | 3.2 | Mask R-CNN |
| **V5** | **0.970** | **0.944** | **100%** | **0.8** | **Two-Stage System** |

### Morphometric Results

- **PCA Variance Explained**: 91.2% (PC1: 56.4%, PC2: 34.8%)
- **Genus-level Discrimination**: p < 0.001, ε² = 0.391
- **Ecological Syndromes**: 3 distinct morphotypes identified
- **Classification Accuracy**: 97.2% (family), 62.9% (genus)

## 🔬 Dataset Information

- **Total Images**: 267 (after quality filtering from 343)
- **Training Set**: 213 images
- **Validation Set**: 54 images
- **Specimens Analyzed**: 129 from 16 genera
- **Taxonomic Coverage**: 32.7% of identified genera

## 📈 Key Innovations

1. **Two-Stage Architecture**: Resolves 20× scale disparity between FCA and AM
2. **Adaptive ROI Strategy**: 10-15% margin for optimal AM capture
3. **Hierarchical Loss Functions**: 3× weight for AM regions
4. **Mixed Precision Inference**: FP16/FP32 optimization
5. **Ecological Pattern Recognition**: Unsupervised syndrome identification

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{lu2024caddisfly,
  title={The use of Artificial Intelligence for Identifying Caddisfly Larvae 
         from ancient river sediments},
  author={Lu, Jingzhi},
  year={2024},
  school={Imperial College London},
  type={MSc Thesis}
}
```

## 📄 License

This code is provided for academic use only. For commercial use, please contact the author.

## 🤝 Acknowledgments

- Dr. Ben Price & Jack Hollister (Supervisors)
- Natural History Museum, London (Greenwood Collection)
- Imperial College London

## 📧 Contact

**Author**: Lu Jingzhi  
**Email**: [Your Email]  
**Institution**: Natural History Museum & Imperial College London

---

*Last Updated: August 2024*