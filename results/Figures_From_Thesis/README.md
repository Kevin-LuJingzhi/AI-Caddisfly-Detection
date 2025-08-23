# Thesis Figures Organization

This directory contains the main figures extracted from the final thesis (Thesis_LUJINGZHI_8.21.docx), organized by chapter and content type.

## Directory Structure

### Appendix_Figures/
Contains supplementary figures referenced in the appendix:

- **Appendix_Figure_A1a_FCA_Lateral_View.jpg**
  - Original filename: "Historical identification of the frontoclypeal apotome (FCA) in Drusus monticola larvae(A).jpg"
  - Description: Lateral view of caddisfly larva showing paired anterior margins (AM) at the FCA apex
  - Reference: Appendix Figure A1 (A) in thesis
  - Source: Adapted from Vitecek et al. (2020)

- **Appendix_Figure_A1b_FCA_Frontal_View.jpg**
  - Original filename: "Historical identification of the frontoclypeal apotome (FCA) in Drusus monticola larvae(B).jpg"
  - Description: Frontal view showing FCA width (fc_width) measurement between symmetric points on the AM
  - Reference: Appendix Figure A1 (B) in thesis
  - Source: Adapted from Vitecek et al. (2020)

### Chapter_2_Methods/
Contains methodology and system architecture figures:

- **Figure_2.3_Two_Stage_Architecture.png**
  - Original filename: "Figure 2.3. Two-stage system architecture and processing workflow.png"
  - Description: Complete two-stage detection system workflow showing:
    - Stage 1: FCA Detection (Mask R-CNN, 320px resolution)
    - Stage 2: AM Segmentation (specialized Mask R-CNN, 720px ROI)
    - Performance metrics: F1=97.0%, IoU=94.4%, Speed=0.8s/img
  - Reference: Figure 2.3 in thesis (Data & Methods section)

### Chapter_3_Results/
Contains performance evaluation and results figures:

- **Figure_3.2_Model_Evolution_Performance.png**
  - Original filename: "Figure 3.2. Six-dimensional performance comparison of three representative models.png"
  - Description: Evolution progression showing mask quality improvements from V1 (YOLO baseline) through V5 (Two-Stage Detection)
  - Shows specimen 67 progression with mask overlays and detection improvements
  - Reference: Figure 3.2 in thesis (Results section)

### Chapter_5_Morphometric_Analysis/
Contains morphometric feature definition and analysis figures:

- **Figure_5.1a_Morphometric_Features_Definition.png**
  - Original filename: "Morphometric feature definitions. Frontoclypeal apotome (FCA) of a caddisfly larva with annotated measurements(A).png"
  - Description: Primary morphometric features with mathematical definitions:
    - FC Width: calibrated width of head capsule between anterior margins
    - Circularity: 4π × Area / Perimeter²
    - Eccentricity: distance between foci / major axis length
    - Normalized Minor Axis: b/a ratio
  - Reference: Figure 5.1 (A) in thesis

- **Figure_5.1b_Morphometric_Features_Extent_Solidity.png**
  - Original filename: "Morphometric feature definitions. Frontoclypeal apotome (FCA) of a caddisfly larva with annotated measurements(B).png"
  - Description: Secondary morphometric features:
    - Solidity: area / convex hull area
    - Extent: area / bounding box area
  - Reference: Figure 5.1 (B) in thesis

## Figure Mapping to Thesis Sections

| Thesis Reference | File Location | Content Type |
|-----------------|---------------|--------------|
| Appendix Figure A1 (A) | Appendix_Figures/Appendix_Figure_A1a_FCA_Lateral_View.jpg | Anatomical reference |
| Appendix Figure A1 (B) | Appendix_Figures/Appendix_Figure_A1b_FCA_Frontal_View.jpg | Measurement schematic |
| Figure 2.3 | Chapter_2_Methods/Figure_2.3_Two_Stage_Architecture.png | System architecture |
| Figure 3.2 | Chapter_3_Results/Figure_3.2_Model_Evolution_Performance.png | Performance evolution |
| Figure 5.1 (A) | Chapter_5_Morphometric_Analysis/Figure_5.1a_Morphometric_Features_Definition.png | Feature definitions |
| Figure 5.1 (B) | Chapter_5_Morphometric_Analysis/Figure_5.1b_Morphometric_Features_Extent_Solidity.png | Additional features |

## Notes

- All images have been renamed with descriptive filenames following the pattern: `[Chapter]_[FigureNumber]_[Description].ext`
- Original filenames are preserved in this documentation for reference
- Scale bars and annotations are preserved from the original thesis
- Images support the key technical contributions: two-stage architecture, morphometric analysis, and performance evaluation

## Missing Figures Still Needed

Based on the thesis content, additional figures that should be added when available:
- Figure 1.1: Caddisfly larval head-capsule landmarks and imaging challenges
- Figure 2.1: Data processing workflow (4-stage filtering)
- Figure 2.2: Anatomical landmarks and FCA-width schematic  
- Figure 4.1: Two-Stage Detection Model Performance Evaluation Report
- Figure 4.3: Six-dimensional performance radar chart
- All remaining Appendix figures (2-9)

Last Updated: August 2024