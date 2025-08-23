# AI-Powered Caddisfly Detection System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)

> **A Novel Two-Stage Deep Learning Approach for Automated Detection and Morphometric Analysis of Fossil Caddisfly Larvae**

## 🎯 Project Overview

This repository contains the complete implementation of an AI-powered system for detecting, segmenting, and morphometrically analyzing caddisfly larvae (Order Trichoptera) from microscope images. The project employs a novel **two-stage architecture** combining YOLOv8 and Mask R-CNN to achieve state-of-the-art performance in paleoenvironmental research.

### 🏆 Key Achievements

| Metric | Performance | Improvement |
|--------|-------------|-------------|
| **Precision** | **97.6%** | SOTA for biological specimens |
| **Recall** | **96.5%** | Near-perfect detection |  
| **mIoU** | **94.4%** | Exceptional segmentation quality |
| **AM Detection Rate** | **100%** | Perfect antenna margin detection |
| **Processing Speed** | **12.7× faster** | 3.5 min vs 45 min manual |

## 🏗️ Novel Two-Stage Architecture

```mermaid
flowchart TD
    A[Input Image<br/>~3450×5178px] --> B[Stage 1: YOLOv8<br/>320px Resolution]
    B --> C[FCA Detection<br/>Bounding Box]
    C --> D[ROI Extraction<br/>720px Region]
    D --> E[Stage 2: Mask R-CNN<br/>720px ROI Processing]
    E --> F[AM Segmentation<br/>Instance Masks]
    F --> G[Morphometric Analysis<br/>6 Shape Features]
    G --> H[Classification Results<br/>Species/Genus ID]
```

### 🔬 Technical Innovation

- **Multi-Scale Processing**: 320px detection → 720px segmentation
- **Resolution Optimization**: Balances speed and accuracy
- **Custom Loss Weighting**: 1.5× emphasis on antenna margins
- **Adaptive ROI Extraction**: Handles 10:1 size variations

## 📊 Dataset & Performance

### Dataset Statistics
- **267 high-resolution images** (~3450×5178 pixels)
- **124 species** across **49 genera** and **12 families**
- **Multiple magnifications**: 4×, 10×, 12.5×, 20×
- **Expert validation** by museum taxonomists

### Model Evolution
| Version | Architecture | Precision | Recall | AM Detection |
|---------|-------------|-----------|--------|--------------|
| V1 | Single-stage baseline | 58.9% | 47.0% | 22.7% |
| V2 | Optimized YOLO | 72.6% | 55.3% | 54.5% |
| V3 | Mask R-CNN only | 89.3% | 83.2% | 72.7% |
| V4 | Enhanced training | 91.7% | 88.8% | 86.4% |
| **V5** | **Two-stage system** | **97.6%** | **96.5%** | **100%** |

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Kevin-LuJingzhi/AI-Caddisfly-Detection.git
cd AI-Caddisfly-Detection

# Install dependencies
pip install -r requirements.txt

# Install Detectron2
python -m pip install detectron2 -f \
  https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
```

### Quick Demo

```bash
# Download sample data and models
python scripts/download_samples.py

# Run detection on sample image
python src/detectron2_implementation/unified_detector.py \
  --input data/sample_images/specimen_001.jpg \
  --output results/demo/

# View results
python src/utility_scripts/visualize_results.py results/demo/
```

### Training Your Own Models

```bash
# Train YOLOv8 FCA detector
cd src/yolo_experiments
python yolo_train.py --config config_B71.yaml

# Train Mask R-CNN AM segmenter  
cd ../detectron2_implementation
python train_mask_rcnn.py --config config.yaml

# Evaluate two-stage system
python two_stage_quantitative_evaluator.py \
  --yolo_model ../../models/yolo_best.pt \
  --maskrcnn_model ../../models/maskrcnn_final.pth
```

## 📁 Repository Structure

```
AI-Caddisfly-Detection/
├── 📄 README.md                     # This file
├── 📄 LICENSE                       # MIT license
├── 📄 requirements.txt              # Python dependencies
├── 📊 PERFORMANCE.md                # Detailed benchmarks
├── 🛠️ INSTALLATION.md               # Installation guide
├── 🎬 DEMO.md                       # Demo instructions
├── 📚 CITATION.md                   # How to cite this work
│
├── 📂 src/                          # Source code
│   ├── detectron2_implementation/   # Mask R-CNN implementation
│   ├── yolo_experiments/           # YOLOv8 experiments
│   ├── statistical_analysis/       # Morphometric analysis
│   ├── data_preprocessing/         # Data processing
│   └── utility_scripts/            # Helper tools
│
├── 📂 data/                         # Datasets
│   ├── sample_images/              # Demo images (10 samples)
│   ├── annotations/                # COCO format annotations
│   ├── processed_data/             # Analysis results
│   └── README.md                   # Data access instructions
│
├── 📂 models/                       # Model weights
│   └── README.md                   # Model download links
│
├── 📂 results/                      # Experimental results
├── 📂 docs/                         # Documentation
├── 📂 thesis/                       # Academic papers
└── 📂 assets/                       # Images for README
```

## 🔬 Scientific Applications

### Paleoenvironmental Research
- **Automated fossil analysis** for climate reconstruction
- **High-throughput processing** of sediment cores
- **Quantitative morphometrics** for ecological studies
- **Species identification** across geological time

### Morphometric Analysis
- **6 shape descriptors**: Circularity, Eccentricity, Solidity, etc.
- **PCA analysis**: 91.2% variance explained in first 3 components
- **Statistical significance**: p < 0.001 for taxonomic discrimination
- **Machine learning classification**: Random Forest, LDA integration

### Research Impact
- **12.7× speed improvement** enables large-scale studies
- **Perfect AM detection** allows automated morphometry
- **Cross-magnification calibration** ensures measurement consistency
- **Expert validation** confirms biological accuracy

## 📈 Performance Benchmarks

### Detection Metrics
```
Average Precision (AP):
├── AP@IoU=0.50: 98.2%
├── AP@IoU=0.75: 96.8%
├── AP (small): 94.3%
├── AP (medium): 97.8%
└── AP (large): 98.1%

Processing Speed:
├── YOLOv8 Stage: 0.15 seconds
├── Mask R-CNN Stage: 3.35 seconds  
├── Total Pipeline: 3.5 seconds
└── Manual Analysis: ~45 minutes
```

### Hardware Requirements
- **GPU**: NVIDIA GTX 1080 Ti (11GB) or better
- **RAM**: 16GB minimum, 32GB recommended
- **Storage**: 50GB for full dataset
- **OS**: Linux (Ubuntu 18.04+), Windows 10+, macOS 10.14+

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/

# Check code style
black src/ --check
flake8 src/
```

## 📚 Documentation

- **[Installation Guide](INSTALLATION.md)**: Detailed setup instructions
- **[Performance Benchmarks](PERFORMANCE.md)**: Complete metrics and comparisons
- **[Demo Tutorial](DEMO.md)**: Step-by-step examples
- **[API Documentation](docs/api_reference.md)**: Code reference
- **[Research Paper](thesis/)**: Academic publication details

## 🏛️ Academic Context

### Institution Affiliations
- **Imperial College London** - Department of Life Sciences
- **Natural History Museum, London** - Life Sciences Department, Insects Division
- **University of Southampton** - PhD research collaboration

### Research Applications
- Automated morphometric analysis for taxonomic research
- Computer vision applications in biodiversity studies
- Museum specimen digitization and analysis
- Taxonomic classification using AI-powered morphometrics

## 📖 Citation

If you use this work in your research, please cite:

```bibtex
@mastersthesis{lu2024caddisfly,
  title={AI-Powered Detection and Morphometric Analysis of Caddisfly Larvae: 
         A Novel Two-Stage Deep Learning Approach for Taxonomy and Biodiversity Research},
  author={Lu, Jingzhi},
  year={2024},
  school={Imperial College London},
  department={Department of Life Sciences},
  program={Taxonomy, Biodiversity and Evolution},
  type={MSc Thesis},
  url={https://github.com/Kevin-LuJingzhi/AI-Caddisfly-Detection}
}
```

## 🙏 Acknowledgments

Special thanks to:
- **Natural History Museum, London** for specimen access and collaboration
- **Ben Price** (Senior Curator of Small Orders, NHM Insects Division) for taxonomic expertise and supervision
- **Jack Hollister** (PhD student, University of Southampton) for computer vision guidance and supervision
- **Malcolm Greenwood** for manual validation data
- **Imperial College London** for computational resources and academic support

## 📞 Contact

- **Author**: Jingzhi Lu
- **Institution**: Imperial College London - Department of Life Sciences
- **Program**: MSc Taxonomy, Biodiversity and Evolution
- **Email**: lujingzhi1027@gmail.com
- **GitHub**: [@Kevin-LuJingzhi](https://github.com/Kevin-LuJingzhi)
- **Supervisors**: Ben Price (NHM) & Jack Hollister (University of Southampton)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>🔬 Advancing taxonomic research through AI • 🌿 Open science for biodiversity studies • 🤖 Automated morphometrics for museum collections</i>
</p>

---

**Last Updated**: August 2024 • **Version**: 1.0.0