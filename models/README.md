# Model Weights Directory

This directory contains all trained model weights and configuration files for the Caddisfly Larvae Detection System, including both YOLO and Detectron2 implementations.

## 📁 Directory Structure

```
05_Model_Weights/
├── Detectron2_Models/              # Two-stage detection system models
│   ├── antenna_train.json          # AM detector training configuration
│   ├── model_final_antenna.pth     # AM segmenter weights (351MB)
│   └── model_final_main.pth        # FCA detector weights (351MB)
├── YOLO_Models/                    # YOLOv8 baseline and optimized models
│   ├── args.yaml                   # Training arguments configuration
│   └── best.pt                     # Best YOLOv8s model weights (22MB)
└── README.md                       # This file
```

## 🎯 Model Performance Summary

| Model Type | Architecture | Performance | Speed | Primary Use |
|------------|-------------|-------------|--------|-------------|
| YOLO Best (V2) | YOLOv8s B71 | F1=0.632 | 8.5s | Baseline comparison |
| Detectron2 FCA | Mask R-CNN | 97.6% precision | 1.2s | Stage 1: FCA detection |
| Detectron2 AM | Mask R-CNN | 100% detection | 0.6s | Stage 2: AM segmentation |
| **Two-Stage System** | **Combined** | **F1=0.970** | **0.8s** | **Production use** |

## 🚀 Detectron2_Models/

### **model_final_main.pth** (FCA Detector - Stage 1)
- **Architecture**: Mask R-CNN with ResNet-50-FPN backbone
- **Purpose**: Frontoclypeal Apotome (FCA) detection and segmentation
- **File Size**: 351MB
- **Training Data**: 267 images, 5-fold cross-validation
- **Performance Metrics**:
  - **Precision**: 97.6%
  - **Recall**: 96.5%
  - **Mean IoU**: 94.4%
  - **Processing Resolution**: 320px
  - **Inference Speed**: ~1.2s per image

#### Technical Specifications:
- **Anchor Aspect Ratios**: [0.5, 1.0, 2.0] (optimized for plate-like structures)
- **NMS Threshold**: 0.5
- **RoI Align**: Standard configuration
- **Loss Weights**: Classification=1.0, BBox=2.0, Mask=1.5
- **Training Schedule**: 5-epoch warmup, cosine annealing

#### Usage:
```python
from detectron2.model_zoo import model_zoo
from detectron2.config import get_cfg

cfg = get_cfg()
cfg.MODEL.WEIGHTS = "path/to/model_final_main.pth"
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
```

### **model_final_antenna.pth** (AM Segmenter - Stage 2)
- **Architecture**: Specialized Mask R-CNN for anterior margin segmentation
- **Purpose**: High-precision anterior margin (AM) detection within FCA ROI
- **File Size**: 351MB
- **Training Data**: 720px ROI patches from FCA detections
- **Performance Metrics**:
  - **Detection Rate**: 100% (all AM instances detected)
  - **Pixel Precision**: 71.4%
  - **Pixel Recall**: 97.5%
  - **Mean IoU**: 71.5%
  - **Processing Resolution**: 720px ROI
  - **Inference Speed**: ~0.6s per ROI

#### Technical Specifications:
- **Anchor Aspect Ratios**: [0.125, 0.25, 0.5, 1, 2, 4, 8] (full morphological spectrum)
- **Detection Threshold**: 0.3 (maximized sensitivity)
- **RoI Align Resolution**: 56×56 (enhanced for fine features)
- **Loss Weights**: AM regions=3×, tip regions=additional 2× boost
- **ROI Strategy**: 10-15% margin above FCA detection

#### Usage:
```python
# Used in conjunction with FCA detector
# ROI extracted from Stage 1 results
roi_image = extract_roi_from_fca(image, fca_result)
am_results = am_detector(roi_image)
```

### **antenna_train.json**
- **Format**: JSON configuration file
- **Purpose**: Training configuration for AM detector
- **Content**:
  - Dataset paths and splits
  - Model hyperparameters
  - Training schedule details
  - Evaluation metrics configuration
  - Data augmentation settings
- **File Size**: 201KB

#### Configuration Highlights:
```json
{
  "model": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
  "num_classes": 1,
  "roi_batch_size_per_image": 512,
  "roi_positive_fraction": 0.25,
  "anchor_generator": {
    "aspect_ratios": [[0.125, 0.25, 0.5, 1, 2, 4, 8]]
  }
}
```

## 🎯 YOLO_Models/

### **best.pt** (YOLOv8s B71 Configuration)
- **Architecture**: YOLOv8s with optimized hyperparameters
- **Purpose**: Baseline detection model and performance comparison
- **File Size**: 22MB (lightweight)
- **Training**: Grid search optimized (B71 configuration)
- **Performance Metrics**:
  - **F1 Score**: 0.632
  - **Precision**: 53.5%
  - **Recall**: 77.1%
  - **AM Detection**: 53.0%
  - **Processing Speed**: 8.5s per image

#### B71 Optimization Details:
- **Model**: YOLOv8s (11.2M parameters vs 3.2M in YOLOv8n)
- **Learning Rate**: 0.005 (optimized from grid search)
- **Optimizer**: AdamW (adaptive learning rate benefits)
- **Momentum**: 0.95
- **Input Size**: 320px
- **Training Epochs**: 150
- **Grid Search**: Tested 96 configurations

#### Technical Advantages:
- Larger model capacity for fine-grained features
- AdamW optimizer handles heterogeneous scale distribution
- Conservative augmentation preserves minute structures
- Optimized for speed vs accuracy trade-off

#### Usage:
```python
from ultralytics import YOLO
model = YOLO('path/to/best.pt')
results = model('path/to/image.jpg')
```

### **args.yaml**
- **Format**: YAML configuration file
- **Purpose**: Training arguments and hyperparameter documentation
- **Content**:
  - Command-line arguments used
  - Hyperparameter values
  - Dataset configuration
  - Training settings
- **File Size**: 1.6KB

#### Key Configuration:
```yaml
model: yolov8s.pt
data: caddisfly_dataset.yaml
epochs: 150
batch: 8
lr0: 0.005
optimizer: AdamW
momentum: 0.95
```

## ⚙️ Model Integration (Two-Stage Pipeline)

### System Architecture
```
Input Image (5184×3456)
    ↓
Stage 1: FCA Detection (320px)
    ├── model_final_main.pth
    ├── Output: FCA masks + bounding boxes
    └── ROI extraction (10-15% margin)
    ↓
Stage 2: AM Segmentation (720px ROI)
    ├── model_final_antenna.pth  
    ├── Output: AM masks within ROI
    └── Final: FCA + AM combined results
    ↓
Output: Complete segmentation (0.8s total)
```

### Performance Optimization
1. **Mixed Precision**: FP16/FP32 for 2× speed improvement
2. **Tensor Parallelization**: Multi-GPU inference support
3. **Memory Management**: Dynamic batch sizing
4. **ROI Caching**: Efficient memory usage

## 📊 Training Details

### Dataset Statistics
- **Total Images**: 267 microscope images
- **Training Split**: 213 images (80%)
- **Validation Split**: 54 images (20%)
- **Stratification**: Balanced by instances per image and AM presence
- **Quality Control**: 4-stage filtering pipeline

### Training Hardware
- **GPU**: Tesla V100 (32GB VRAM)
- **Training Time**: 
  - YOLO: 6-7 hours (grid search)
  - Detectron2: 2-3 hours per model
- **Memory Usage**: 16GB peak during training
- **Batch Sizes**: 8 (YOLO), 2×4 accumulation (Detectron2)

### Validation Strategy
- **Cross-Validation**: 5-fold CV for all statistical analyses
- **External Validation**: Expert measurement comparison
- **Performance Metrics**: Comprehensive pixel and instance-level evaluation
- **Statistical Testing**: Significance tests with effect sizes

## 💾 File Management

### Storage Requirements
| Model | File Size | Storage Type | Load Time |
|-------|-----------|--------------|-----------|
| YOLO best.pt | 22MB | Lightweight | ~1s |
| FCA detector | 351MB | Standard | ~5s |
| AM segmenter | 351MB | Standard | ~5s |
| **Total** | **724MB** | - | **<15s** |

### Backup and Versioning
- ✅ Primary weights stored in this directory
- ✅ Backup copies maintained separately
- ✅ Version history documented
- ✅ Training logs preserved
- ✅ Configuration files included

### Model Deployment
```python
# Load two-stage system
from detectron2.engine import DefaultPredictor

# Stage 1: FCA Detection
fca_predictor = DefaultPredictor(fca_cfg)
fca_predictor.model.load_state_dict(torch.load("model_final_main.pth"))

# Stage 2: AM Segmentation  
am_predictor = DefaultPredictor(am_cfg)
am_predictor.model.load_state_dict(torch.load("model_final_antenna.pth"))
```

## 🔬 Model Validation

### Performance Verification
- ✅ **Reproducibility**: All results reproducible with provided weights
- ✅ **Generalization**: Tested on hold-out validation set
- ✅ **Expert Validation**: 91% family-level agreement
- ✅ **Statistical Significance**: p<0.001 for key performance metrics

### Quality Assurance
- Model weights verified for integrity
- Configuration files validated
- Performance benchmarks confirmed
- Documentation completeness checked

## 🎯 Usage Recommendations

### For Research
1. Use two-stage system for highest accuracy
2. Apply YOLO model for speed comparisons
3. Validate results with expert measurements
4. Report performance with confidence intervals

### For Production
1. Deploy two-stage pipeline for operational use
2. Monitor performance on new data
3. Retrain if domain shift detected
4. Maintain backup models

### For Development
1. Start with provided configurations
2. Fine-tune on domain-specific data
3. Validate improvements rigorously
4. Document all modifications

---

**Model Status**: Production-ready, validated  
**Performance**: State-of-the-art for caddisfly detection  
**Maintenance**: Stable, documented, backed up  
**Usage**: Research and operational deployment ready