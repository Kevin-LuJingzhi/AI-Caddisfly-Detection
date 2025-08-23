# Installation Guide

## 🚀 Quick Start

Get the AI-powered caddisfly detection system running in minutes with our streamlined installation process.

## 📋 System Requirements

### Minimum Requirements
```
OS: Ubuntu 18.04+ / Windows 10+ / macOS 10.14+
Python: 3.8 - 3.10
GPU: NVIDIA GTX 1060 (6GB VRAM) or better
CPU: Intel i5-8400 / AMD Ryzen 5 2600
RAM: 16GB DDR4
Storage: 50GB available space
```

### Recommended Configuration
```
OS: Ubuntu 20.04 LTS (best performance)
Python: 3.9
GPU: NVIDIA RTX 3080 (10GB VRAM) or better  
CPU: Intel i7-10700K / AMD Ryzen 7 3700X
RAM: 32GB DDR4
Storage: 100GB SSD space
```

## 🔧 Prerequisites

### 1. NVIDIA GPU Setup
```bash
# Install NVIDIA drivers (Ubuntu)
sudo apt update
sudo apt install nvidia-driver-470
sudo reboot

# Verify installation
nvidia-smi
```

### 2. CUDA Toolkit Installation
```bash
# CUDA 11.6 (recommended)
wget https://developer.download.nvidia.com/compute/cuda/11.6.2/local_installers/cuda_11.6.2_510.47.03_linux.run
sudo sh cuda_11.6.2_510.47.03_linux.run

# Add to PATH (add to ~/.bashrc)
export PATH=/usr/local/cuda-11.6/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-11.6/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

### 3. Anaconda/Miniconda
```bash
# Download and install Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
chmod +x Miniconda3-latest-Linux-x86_64.sh
./Miniconda3-latest-Linux-x86_64.sh
```

## 🏗️ Core Installation

### Method 1: Conda Environment (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-repo/ai-caddisfly-detection.git
cd ai-caddisfly-detection

# Create conda environment
conda create -n caddisfly python=3.9
conda activate caddisfly

# Install PyTorch with CUDA support
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.6 -c pytorch -c conda-forge

# Install core dependencies
pip install -r requirements.txt

# Install Detectron2 (for Mask R-CNN)
python -m pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu116/torch1.12/index.html
```

### Method 2: Docker Installation

```bash
# Pull the pre-built image
docker pull caddisfly/detection:latest

# Or build from source
git clone https://github.com/your-repo/ai-caddisfly-detection.git
cd ai-caddisfly-detection
docker build -t caddisfly/detection .

# Run container with GPU support
docker run --gpus all -it --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/results:/workspace/results \
  caddisfly/detection:latest
```

## 📦 Dependency Installation

### Core Dependencies
```bash
# Essential packages
pip install opencv-python==4.7.1.72
pip install ultralytics==8.0.100  # YOLOv8
pip install numpy==1.24.3
pip install pandas==2.0.2
pip install matplotlib==3.7.1
pip install seaborn==0.12.2
pip install scikit-learn==1.3.0

# Image processing
pip install Pillow==9.5.0
pip install imageio==2.31.1
pip install albumentations==1.3.1

# Deep learning utilities
pip install tqdm==4.65.0
pip install tensorboard==2.13.0
pip install wandb==0.15.5  # Optional: experiment tracking
```

### Scientific Computing
```bash
# Statistical analysis
pip install scipy==1.11.1
pip install statsmodels==0.14.0

# Morphometric analysis
pip install shapely==2.0.1
pip install scikit-image==0.21.0

# Data visualization
pip install plotly==5.15.0
pip install ipywidgets==8.0.7  # For Jupyter notebooks
```

## 🎯 Model Downloads

### Pre-trained Models
```bash
# Create models directory
mkdir -p models/weights

# Download YOLOv8 FCA detection model
wget -O models/weights/yolov8_fca_detection.pt \
  https://github.com/your-repo/ai-caddisfly-detection/releases/download/v1.0/yolov8_fca_detection.pt

# Download Mask R-CNN AM segmentation model  
wget -O models/weights/maskrcnn_am_segmentation.pth \
  https://github.com/your-repo/ai-caddisfly-detection/releases/download/v1.0/maskrcnn_am_segmentation.pth

# Verify downloads
python scripts/verify_models.py
```

### Model Configuration
```bash
# Copy configuration files
cp configs/yolov8_config.yaml configs/yolov8_config_local.yaml
cp configs/detectron2_config.yaml configs/detectron2_config_local.yaml

# Edit local configs for your system
nano configs/yolov8_config_local.yaml
nano configs/detectron2_config_local.yaml
```

## ✅ Installation Verification

### Quick Test
```bash
# Activate environment
conda activate caddisfly

# Run system check
python scripts/system_check.py

# Test with sample data
python scripts/test_installation.py \
  --input data/sample_images/test_specimen.jpg \
  --output results/test_output/
```

### Expected Output
```
✅ CUDA available: True
✅ GPU count: 1
✅ PyTorch version: 1.12.1
✅ Detectron2 version: 0.6.0
✅ YOLOv8 model loaded successfully
✅ Mask R-CNN model loaded successfully
✅ Sample detection completed: 97.6% confidence
✅ Installation verified successfully!
```

## 🐛 Troubleshooting

### Common Issues

#### CUDA Out of Memory
```bash
# Reduce batch size in config
nano configs/detectron2_config_local.yaml
# Set: SOLVER.IMS_PER_BATCH = 2

# Or use CPU-only mode
export CUDA_VISIBLE_DEVICES=""
```

#### Detectron2 Installation Failed
```bash
# Install dependencies first
pip install fvcore iopath
pip install cython

# Install from source
git clone https://github.com/facebookresearch/detectron2.git
cd detectron2
pip install -e .
```

#### YOLOv8 Import Error
```bash
# Reinstall ultralytics
pip uninstall ultralytics
pip install ultralytics==8.0.100

# Verify installation
python -c "from ultralytics import YOLO; print('Success')"
```

#### OpenCV Issues
```bash
# Fix OpenCV conflicts
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python==4.7.1.72
```

### Performance Optimization

#### GPU Memory Optimization
```bash
# Set environment variables
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_LAUNCH_BLOCKING=1  # For debugging only

# Use mixed precision training
# Add to config: SOLVER.AMP.ENABLED = True
```

#### CPU Performance
```bash
# Set optimal thread count
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

## 🐳 Docker Setup (Alternative)

### Build Custom Image
```dockerfile
# Dockerfile
FROM nvidia/cuda:11.6-devel-ubuntu20.04

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.9 python3-pip git wget \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1

# Install Python packages
COPY requirements.txt .
RUN pip3 install -r requirements.txt

# Install Detectron2
RUN pip3 install detectron2 -f \
    https://dl.fbaipublicfiles.com/detectron2/wheels/cu116/torch1.12/index.html

WORKDIR /workspace
COPY . .

CMD ["python3", "scripts/run_detection.py"]
```

### Run Container
```bash
# Build image
docker build -t caddisfly-detection .

# Run with data mounting
docker run --gpus all -v /path/to/data:/workspace/data \
  caddisfly-detection python scripts/run_detection.py \
  --input /workspace/data --output /workspace/results
```

## 🔧 Development Installation

### Additional Dev Dependencies
```bash
# Code quality tools
pip install black==23.7.0
pip install flake8==6.0.0
pip install mypy==1.5.1
pip install pre-commit==3.3.3

# Testing framework
pip install pytest==7.4.0
pip install pytest-cov==4.1.0

# Documentation
pip install sphinx==7.1.2
pip install sphinx-rtd-theme==1.3.0

# Setup pre-commit hooks
pre-commit install
```

### IDE Configuration

#### VS Code Settings
```json
{
    "python.defaultInterpreterPath": "~/miniconda3/envs/caddisfly/bin/python",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black"
}
```

#### PyCharm Setup
1. Open project in PyCharm
2. Configure interpreter: `~/miniconda3/envs/caddisfly/bin/python`
3. Enable GPU debugging: Run → Edit Configurations → Environment Variables
   - Add: `CUDA_LAUNCH_BLOCKING=1`

## 📚 Next Steps

After successful installation:

1. **📖 Read the [DEMO.md](DEMO.md)** - Try sample detection workflows
2. **🔬 Review [PERFORMANCE.md](PERFORMANCE.md)** - Understand system capabilities  
3. **🤝 Check [CONTRIBUTING.md](CONTRIBUTING.md)** - Learn how to contribute
4. **🛡️ Read [SECURITY.md](SECURITY.md)** - Understand data protection

## 💬 Getting Help

**Installation Issues:**
- Check [GitHub Issues](https://github.com/your-repo/ai-caddisfly-detection/issues)
- Join our [Discord Community](https://discord.gg/caddisfly-detection)
- Email: support@caddisfly-detection.org

**Hardware Questions:**
- GPU compatibility guide: [GPU_COMPATIBILITY.md](docs/GPU_COMPATIBILITY.md)
- Cloud deployment options: [CLOUD_DEPLOYMENT.md](docs/CLOUD_DEPLOYMENT.md)

---

*Installation guide last updated: August 2024*

**Need help?** Our community is here to support you through any installation challenges!