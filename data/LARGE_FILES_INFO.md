# Large Files Information

## ⚠️ Files Removed for GitHub Compatibility

The following directories contained large files that were removed to keep the repository within GitHub's size limits:

### Raw_Images/ (462MB, 267 files)
- **Original location**: `data/Raw_Images/`
- **Content**: High-resolution microscope images
- **File count**: 267 JPG/jpg files
- **Size**: 462MB total
- **Access**: See `sample_images/` for representative examples
- **Full dataset**: Available through external links (see README)

### output_masks/ (67MB, 267 files)  
- **Original location**: `data/output_masks/`
- **Content**: Generated segmentation masks
- **File count**: 267 PNG files  
- **Size**: 67MB total
- **Purpose**: Training/validation outputs
- **Regeneration**: Can be recreated by running the detection pipeline

### output_overlays/ (639MB, 267 files)
- **Original location**: `data/output_overlays/`
- **Content**: Visualization overlays (original + masks)
- **File count**: 267 JPG files
- **Size**: 639MB total  
- **Purpose**: Visual validation of results
- **Regeneration**: Can be recreated by running visualization scripts

## 📊 Summary
- **Total removed**: ~1.17GB of data
- **Files removed**: 801 image files
- **Replacement**: 12 curated sample images (see `sample_images/`)
- **Impact**: Repository now suitable for GitHub hosting

## 🔗 Access Full Data
- **Sample images**: Available in `sample_images/` directory
- **Complete dataset**: Contact repository maintainer
- **External storage**: Links provided in main README

---
*Large files removed on 2024-08-23 for GitHub optimization*