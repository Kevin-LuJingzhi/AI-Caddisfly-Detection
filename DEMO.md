# Demo Guide

## 🎬 Quick Demo

Experience the power of AI-driven caddisfly detection with our interactive examples and step-by-step demonstrations.

## 🚀 5-Minute Quick Start

### Single Image Detection
```bash
# Activate environment
conda activate caddisfly

# Run detection on sample image
python demo/quick_detection.py \
  --input data/samples/specimen_001.jpg \
  --output results/demo/ \
  --visualize
```

**Expected Output:**
```
🔍 Processing specimen_001.jpg...
✅ FCA Detection: 97.8% confidence
✅ AM Segmentation: 94 regions detected
📊 Morphometric Analysis: 23 features extracted
⏱️  Processing time: 3.2 seconds
💾 Results saved to results/demo/
```

## 📸 Sample Data

### Download Demo Dataset
```bash
# Download sample images (50MB)
python scripts/download_samples.py
# Creates: data/samples/ with 20 specimen images

# Verify download
ls data/samples/
```

### Sample Images Included
- `specimen_001.jpg` - Perfect detection example (97.8% confidence)
- `specimen_challenge.jpg` - Challenging morphology demonstration  
- `specimen_multi.jpg` - Multiple larvae in single image
- `geological_sample.jpg` - Sediment core context
- `museum_tray.jpg` - Museum collection scanning

## 🎯 Demo Workflows

### 1. Basic Detection Pipeline

```python
from caddisfly_detection import CaddisflyDetector

# Initialize detector
detector = CaddisflyDetector(
    yolo_model="models/weights/yolov8_fca_detection.pt",
    maskrcnn_model="models/weights/maskrcnn_am_segmentation.pth"
)

# Process single image
results = detector.detect("data/samples/specimen_001.jpg")

# Display results
detector.visualize_results(results, save_path="demo_output.jpg")
print(f"Confidence: {results['confidence']:.1%}")
print(f"Features extracted: {len(results['morphometrics'])}")
```

### 2. Batch Processing Demo

```bash
# Process entire sample directory
python demo/batch_processing.py \
  --input_dir data/samples/ \
  --output_dir results/batch_demo/ \
  --batch_size 4 \
  --save_visualizations

# Results summary
python demo/analyze_batch_results.py results/batch_demo/
```

**Sample Output:**
```
📊 Batch Processing Results
==========================
Total specimens: 20
Successfully detected: 19 (95%)
Average confidence: 96.3%
Processing speed: 12.7× faster than manual
Features extracted: 460 total measurements
```

### 3. Interactive Jupyter Demo

```bash
# Launch interactive demo notebook
jupyter notebook demo/Interactive_Demo.ipynb
```

**Notebook Contents:**
- 🔍 Real-time detection visualization
- 📊 Morphometric analysis exploration  
- 🎛️ Parameter tuning interface
- 📈 Performance benchmarking tools

## 📊 Morphometric Analysis Demo

### Feature Extraction Visualization
```python
# Load demo with morphometric focus
python demo/morphometric_demo.py \
  --specimen data/samples/specimen_001.jpg \
  --analysis_type full \
  --plot_features

# Generates:
# - Feature measurement overlay
# - Statistical distribution plots  
# - PCA visualization
# - Taxonomic prediction confidence
```

### Expected Morphometric Output
```
🔬 Morphometric Analysis Results
===============================
FCA Width: 2.34 ± 0.05 mm
Circularity: 0.687
Eccentricity: 0.543  
Solidity: 0.891
Normalized Minor Axis: 0.445

📈 Taxonomic Predictions:
Family: Leptoceridae (94.2% confidence)
Genus: Oecetis (87.6% confidence)  
Species: O. avara (73.4% confidence)
```

## 🎮 Interactive Web Demo

### Launch Local Web Interface
```bash
# Start demo web server
python demo/web_interface.py --port 8080

# Open browser: http://localhost:8080
```

**Web Interface Features:**
- 📁 Drag-and-drop image upload
- ⚡ Real-time detection results
- 🎛️ Adjustable detection parameters
- 📊 Interactive morphometric plots
- 💾 Download results in multiple formats

### API Demo
```bash
# Start REST API demo
python demo/api_demo.py --host 0.0.0.0 --port 5000

# Test API endpoint
curl -X POST -F "image=@data/samples/specimen_001.jpg" \
  http://localhost:5000/detect
```

## 🔬 Advanced Demos

### 1. Multi-Scale Detection Demo
```python
# Demonstrate resolution optimization
python demo/multiscale_demo.py \
  --input data/samples/specimen_001.jpg \
  --resolutions 320,640,1280 \
  --compare_performance
```

### 2. Model Comparison Demo
```bash
# Compare different model versions
python demo/model_comparison.py \
  --models v3,v4,v5 \
  --test_set data/samples/ \
  --metrics precision,recall,speed
```

### 3. Uncertainty Quantification Demo
```python
# Visualize prediction uncertainty
python demo/uncertainty_demo.py \
  --input data/samples/specimen_challenge.jpg \
  --monte_carlo_samples 100 \
  --visualize_uncertainty
```

## 📈 Performance Demonstration

### Speed Benchmark Demo
```bash
# Benchmark processing speed
python demo/speed_benchmark.py \
  --test_images 50 \
  --iterations 5 \
  --gpu_memory_tracking

# Compare with manual timing
python demo/manual_vs_ai_timing.py
```

**Benchmark Results:**
```
⚡ Speed Comparison
==================
Manual analysis: 45.2 ± 8.1 minutes/specimen
AI processing: 3.5 ± 0.3 minutes/specimen  
Speed improvement: 12.9× faster

🔥 GPU Performance:
Memory usage: 4.2/11.0 GB
Batch processing: 8 specimens simultaneously
Throughput: 17.1 specimens/hour
```

### Accuracy Demonstration
```bash
# Validate against expert annotations
python demo/accuracy_validation.py \
  --ground_truth data/expert_annotations.json \
  --test_predictions results/batch_demo/ \
  --detailed_metrics
```

## 🎨 Visualization Gallery

### Generate Visualization Gallery
```bash
# Create comprehensive visualization set
python demo/create_gallery.py \
  --input data/samples/ \
  --output demo/gallery/ \
  --include detection,segmentation,morphometrics,uncertainty

# Launch gallery viewer
python demo/gallery_viewer.py demo/gallery/
```

**Gallery Includes:**
- 🎯 Detection bounding boxes and confidence scores
- 🎨 Instance segmentation masks with color coding
- 📏 Morphometric measurements overlay
- 📊 Feature distribution histograms  
- 🌈 Uncertainty heatmaps
- 📈 Temporal processing progression

## 🔄 Reproducibility Demo

### Exact Results Reproduction
```bash
# Set deterministic mode
export PYTHONHASHSEED=42
python demo/reproducibility_demo.py \
  --seed 42 \
  --input data/samples/specimen_001.jpg \
  --iterations 10 \
  --verify_identical
```

**Expected Output:**
```
🔬 Reproducibility Test
======================
Iteration 1: Confidence = 97.823%
Iteration 2: Confidence = 97.823%
...
Iteration 10: Confidence = 97.823%

✅ Perfect reproducibility achieved!
🎯 Standard deviation: 0.000%
```

## 🏛️ Museum Collection Demo

### Realistic Museum Workflow
```bash
# Simulate museum digitization workflow
python demo/museum_workflow.py \
  --collection_tray data/samples/museum_tray.jpg \
  --output_format csv,json \
  --generate_catalog_entries

# Preview catalog integration
python demo/catalog_preview.py results/museum_demo/
```

### Museum-Style Outputs
- 📋 Digital catalog entries
- 🏷️ Specimen labels with QR codes
- 📊 Collection statistics dashboard
- 🗃️ Searchable metadata database

## 📱 Mobile Demo (Coming Soon)

### Planned Mobile Features
- 📱 iOS/Android app for field collection
- 📷 Real-time camera detection
- 🌐 Offline processing capability
- ☁️ Cloud sync for research teams

## 🎓 Educational Demos

### For Students and Researchers
```bash
# Educational workflow demonstration
python demo/educational_demo.py \
  --level undergraduate \
  --include_explanations \
  --interactive_quiz

# Generate teaching materials
python demo/create_teaching_materials.py \
  --format slides,handout,exercises
```

## 🤝 Custom Demo Creation

### Build Your Own Demo
```python
from caddisfly_detection.demo import DemoBuilder

# Create custom demonstration
demo = DemoBuilder()
demo.add_detection_step("Your specimen image")
demo.add_morphometric_analysis()
demo.add_visualization()
demo.run_demo()
```

## 🐛 Demo Troubleshooting

### Common Demo Issues

#### GPU Memory Error
```bash
# Reduce batch size for demos
export CUDA_VISIBLE_DEVICES=0
python demo/quick_detection.py --batch_size 1
```

#### Missing Sample Data
```bash
# Re-download samples
rm -rf data/samples/
python scripts/download_samples.py --force
```

#### Visualization Not Displaying
```bash
# Install visualization dependencies
pip install matplotlib seaborn plotly
# Set backend for headless systems
export MPLBACKEND=Agg
```

## 📊 Demo Results Interpretation

### Understanding Output Files
- `detection_results.json` - Raw detection coordinates and confidence
- `morphometric_features.csv` - Extracted measurements in tabular format  
- `visualization.jpg` - Annotated image with detections highlighted
- `analysis_report.html` - Comprehensive results dashboard

### Quality Indicators
- **High Quality**: Confidence > 95%, clean segmentation masks
- **Good Quality**: Confidence > 85%, minor mask irregularities  
- **Review Needed**: Confidence < 85%, requires manual verification

## 📚 Next Steps After Demo

1. **🏗️ Install Full System**: Follow [INSTALLATION.md](INSTALLATION.md)
2. **📈 Review Performance**: Check [PERFORMANCE.md](PERFORMANCE.md)  
3. **🤝 Contribute**: Read [CONTRIBUTING.md](CONTRIBUTING.md)
4. **📖 Cite Work**: Use [CITATION.md](CITATION.md)

## 💬 Demo Support

**Questions about demos?**
- 🐛 Report issues: [GitHub Issues](https://github.com/your-repo/ai-caddisfly-detection/issues)
- 💬 Ask questions: [GitHub Discussions](https://github.com/your-repo/ai-caddisfly-detection/discussions)
- 📧 Direct contact: demo-support@caddisfly-detection.org

**Demo video tutorials:**
- 🎥 YouTube Channel: [Caddisfly Detection Demos](https://youtube.com/channel/caddisfly-detection)
- 📺 Interactive tutorials: [https://demo.caddisfly-detection.org](https://demo.caddisfly-detection.org)

---

## 🎉 Demo Summary

Our demos showcase:
- ⚡ **Speed**: 12.7× faster than manual analysis
- 🎯 **Accuracy**: 97.6% precision with 100% AM detection  
- 🔬 **Scientific Rigor**: Morphometric analysis with statistical validation
- 🛠️ **Practical Tools**: Ready-to-use research workflows
- 🎨 **Rich Visualizations**: Publication-quality outputs

*Demo guide last updated: August 2024*

**Ready to revolutionize your paleontological research?** Start with our 5-minute quick demo!