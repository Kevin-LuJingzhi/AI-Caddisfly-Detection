# Installation Guide - Caddisfly Larvae Detection System

**MSc Thesis Project by Lu Jingzhi**  
**Institution**: Natural History Museum & Imperial College London  
**Year**: 2024

## 🎯 System Overview

This system implements an automated two-stage deep learning pipeline for detecting and measuring fossil caddisfly larvae (Trichoptera) in Quaternary sediments, achieving 97.6% precision, 96.5% recall, and 100% anterior margin (AM) detection rate.

## 📋 Prerequisites

### Hardware Requirements
- **GPU**: CUDA-capable GPU with 8GB+ VRAM (Tesla V100, RTX 3080+, or similar)
- **RAM**: 16GB+ system memory
- **Storage**: 50GB+ free disk space
- **CPU**: Multi-core processor (Intel i7+/AMD Ryzen 7+)

### Software Requirements
- **OS**: Windows 10/11, Ubuntu 18.04+, or macOS 10.15+
- **Python**: 3.8, 3.9, or 3.10 (3.11 not fully supported by all dependencies)
- **CUDA**: Version 11.3+ (for GPU acceleration)
- **Git**: For cloning repositories

## 🚀 Installation Steps

### Step 1: Environment Setup

#### Option A: Conda (Recommended)
```bash
# Create new conda environment
conda create -n caddisfly python=3.9
conda activate caddisfly

# Install CUDA toolkit (if not already installed)
conda install cudatoolkit=11.3 -c pytorch
```

#### Option B: Virtual Environment
```bash
# Create virtual environment
python -m venv caddisfly_env

# Activate environment
# Windows:
caddisfly_env\Scripts\activate
# Linux/Mac:
source caddisfly_env/bin/activate
```

### Step 2: Install PyTorch with CUDA Support
```bash
# For CUDA 11.3
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# Verify installation
python -c "import torch; print(torch.cuda.is_available())"
```

### Step 3: Install Detectron2
```bash
# Install Detectron2 from source (required for latest features)
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Verify installation
python -c "import detectron2; print(detectron2.__version__)"
```

### Step 4: Install Core Dependencies
```bash
# Install main requirements
pip install -r requirements.txt

# Install additional packages for specific components
pip install ultralytics segment-anything labelme pycocotools
```

### Step 5: Download Pre-trained Models

#### SAM Model (for YOLO+SAM experiments)
```bash
# Create models directory
mkdir -p models/sam

# Download SAM ViT-H model
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O models/sam/sam_vit_h.pth
```

#### COCO Pre-trained Models (automatically downloaded by Detectron2)
```bash
# Verify model access
python -c "from detectron2.model_zoo import model_zoo; print('COCO models accessible')"
```

### Step 6: Verify Installation
```bash
# Run verification script
python -c "
import torch
import torchvision
import detectron2
import cv2
import numpy as np
print('✅ PyTorch:', torch.__version__)
print('✅ TorchVision:', torchvision.__version__)
print('✅ Detectron2:', detectron2.__version__)
print('✅ OpenCV:', cv2.__version__)
print('✅ NumPy:', np.__version__)
print('✅ CUDA Available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('✅ GPU:', torch.cuda.get_device_name(0))
    print('✅ VRAM:', f'{torch.cuda.get_device_properties(0).total_memory // 1024**3}GB')
"
```

## 📁 Project Structure Setup

### Clone/Download Project
```bash
# Navigate to your desired directory
cd /path/to/your/projects

# If using git (recommended)
git clone <repository-url> Caddisfly_Larvae_Detection_Thesis_2024
cd Caddisfly_Larvae_Detection_Thesis_2024

# Set up data directories
mkdir -p data/raw data/processed data/results
```

### Directory Structure
```
Caddisfly_Larvae_Detection_Thesis_2024/
├── 01_Thesis_Documents/          # Thesis and presentation files
├── 02_Source_Code/               # All implementation code
├── 03_Datasets/                  # Image data and annotations
├── 04_Experimental_Results/      # Results, figures, tables
├── 05_Model_Weights/             # Trained model files
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview
└── INSTALLATION_GUIDE.md         # This file
```

## 🧪 Testing Installation

### Quick Test - YOLO
```bash
cd 02_Source_Code/YOLO_Experiments
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
print('✅ YOLO installation successful')
"
```

### Quick Test - Detectron2
```bash
cd 02_Source_Code/Detectron2_Implementation
python -c "
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
print('✅ Detectron2 installation successful')
"
```

### Quick Test - Data Processing
```bash
cd 02_Source_Code/Data_Preprocessing
python -c "
import cv2
import numpy as np
from labelme import utils
print('✅ Data processing tools ready')
"
```

## 🔧 Configuration

### GPU Configuration
```python
# Check available GPUs
import torch
print(f"Available GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
```

### Memory Settings
```python
# For large datasets, configure memory settings
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first GPU only
```

## 📊 Data Setup

### Download Sample Data (Optional)
```bash
# Create sample data directory
mkdir -p 03_Datasets/Sample_Images

# Note: Full Greenwood Collection dataset requires museum access
# Sample images provided for testing in Raw_Images/ directory
```

### Annotation Setup
```bash
# Install LabelMe for annotation (if needed)
pip install labelme

# Test annotation tools
labelme --help
```

## 🏃‍♂️ Quick Start

### 1. Run Basic Detection
```bash
# Navigate to YOLO experiments
cd 02_Source_Code/YOLO_Experiments

# Run inference on sample image
python yolo_train.py --data config_B71.yaml --mode inference
```

### 2. Two-Stage Detection
```bash
# Navigate to Detectron2 implementation
cd 02_Source_Code/Detectron2_Implementation

# Run two-stage detection pipeline
python unified_detector.py --input_dir ../../03_Datasets/Raw_Images --output_dir results
```

### 3. Morphometric Analysis
```bash
# Navigate to statistical analysis
cd 02_Source_Code/Statistical_Analysis

# Run morphometric feature extraction
python morphometric_feature_extractor.py --input_masks ../../03_Datasets/output_masks
```

## 🐛 Troubleshooting

### Common Issues

#### CUDA Out of Memory
```python
# Reduce batch size in configuration files
# config.yaml: batch_size: 2 (instead of 8)
# Or use gradient accumulation
```

#### Detectron2 Installation Fails
```bash
# Try pre-built wheel (if available)
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu113/torch1.12/index.html
```

#### Missing CUDA Libraries
```bash
# Install CUDA development tools
# Ubuntu:
sudo apt install nvidia-cuda-dev nvidia-cuda-toolkit

# Windows: Install CUDA Toolkit from NVIDIA website
```

#### OpenCV Issues
```bash
# Reinstall OpenCV
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python==4.6.0.66 opencv-contrib-python==4.6.0.66
```

### Performance Optimization

#### Memory Optimization
```python
# In Python scripts, add:
import torch
torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
torch.backends.cuda.matmul.allow_tf32 = True  # Allow TF32 for faster training
```

#### Speed Optimization
```python
# Enable mixed precision training
# Add to training scripts:
from torch.cuda.amp import GradScaler, autocast
scaler = GradScaler()
```

## 📞 Support

### Getting Help
1. **Check Documentation**: Refer to `02_Source_Code/README.md`
2. **Check Issues**: Common problems listed above
3. **Hardware Requirements**: Ensure minimum specs are met
4. **Version Compatibility**: Use specified versions in requirements.txt

### System Requirements Check
```bash
# Run comprehensive system check
python -c "
import sys
print('Python Version:', sys.version)
import torch
print('PyTorch:', torch.__version__)
print('CUDA Available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA Version:', torch.version.cuda)
    print('cuDNN Version:', torch.backends.cudnn.version())
    print('GPU Memory:', f'{torch.cuda.get_device_properties(0).total_memory // 1024**3}GB')
"
```

## 📈 Next Steps

After successful installation:
1. **Read Project README**: `README.md` for project overview
2. **Review Code Structure**: `02_Source_Code/README.md` for implementation details  
3. **Check Experimental Results**: `04_Experimental_Results/` for baseline results
4. **Run Tests**: Execute sample scripts to verify functionality
5. **Explore Data**: Examine `03_Datasets/` structure and annotation format

---

**Installation Complete!** 🎉

You're now ready to run the caddisfly larvae detection system. For detailed usage instructions, see the main `README.md` and individual module documentation.