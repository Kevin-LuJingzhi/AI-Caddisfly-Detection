# File name: yolo_data_preprocessing.py
# Location: YOLO_Experiments/yolo_data_preprocessing.py
# Description: Complete YOLO data preprocessing pipeline including image resizing, label conversion, dataset splitting and config file generation

#!/usr/bin/env python3
"""
YOLOv8 Data Preprocessing Pipeline for Caddisfly Larvae Detection
Author: [Your Name]
Date: 2024
Description: Complete data preprocessing including image resizing, label conversion, and dataset preparation
"""

import os
import cv2
import shutil
import random
import yaml
from pathlib import Path
from datetime import datetime

class YOLODataPreprocessor:
    def __init__(self, raw_image_dir, output_base_dir="/content"):
        self.raw_image_dir = Path(raw_image_dir)
        self.output_base_dir = Path(output_base_dir)
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
    def resize_images(self, input_dir, output_dir, min_side_target=320):
        """Step 1: Resize images to standard size"""
        print("📏 Step 1: Resizing images...")
        
        # Insert image resizing code here
        import os
        import cv2

        os.makedirs(output_dir, exist_ok=True)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(input_dir, filename)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Failed to read image: {filename}")
                    continue

                h, w = img.shape[:2]
                scale = min_side_target / min(h, w)

                if scale >= 1.0:
                    resized_img = img
                    print(f"{filename}: No resizing needed (size already smaller than or equal to target)")
                else:
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    print(f"{filename}: {w}x{h} -> {new_w}x{new_h}")

                save_path = os.path.join(output_dir, filename)
                cv2.imwrite(save_path, resized_img)

        print("✅ All images have been resized successfully")
        
    def convert_labels(self, label_dir, original_class_id="15", target_class_id="0"):
        """Step 2: Convert label class IDs"""
        print("🏷️ Step 2: Converting label classes...")
        
        # Insert label conversion code
        for filename in os.listdir(label_dir):
            if filename.endswith('.txt'):
                txt_path = os.path.join(label_dir, filename)
                with open(txt_path, 'r') as file:
                    lines = file.readlines()

                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        if parts[0] == original_class_id:
                            parts[0] = target_class_id
                        new_line = ' '.join(parts)
                        new_lines.append(new_line + '\n')

                with open(txt_path, 'w') as file:
                    file.writelines(new_lines)

        print("✅ All class IDs have been converted successfully!")
        
    def split_dataset(self, source_dir, output_dir, train_ratio=0.8, seed=42):
        """Step 3: Split dataset into train/val"""
        print("📊 Step 3: Splitting dataset...")
        
        # Insert dataset splitting code
        random.seed(seed)
        
        base_output_dir = Path(output_dir) / f"yolo_{self.timestamp}"
        
        train_img_dir = base_output_dir / "train/images"
        train_lbl_dir = base_output_dir / "train/labels"
        val_img_dir   = base_output_dir / "val/images"
        val_lbl_dir   = base_output_dir / "val/labels"

        for folder in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
            folder.mkdir(parents=True, exist_ok=True)

        source_dir = Path(source_dir)
        image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.JPG'))
        random.shuffle(image_files)

        split_idx = int(train_ratio * len(image_files))
        train_files, val_files = image_files[:split_idx], image_files[split_idx:]

        def move_pair(files, img_dest, lbl_dest):
            for img_path in files:
                label_path = img_path.with_suffix('.txt')
                if label_path.exists():
                    shutil.copy(str(img_path), img_dest / img_path.name)
                    shutil.copy(str(label_path), lbl_dest / label_path.name)

        move_pair(train_files, train_img_dir, train_lbl_dir)
        move_pair(val_files, val_img_dir, val_lbl_dir)

        print(f"✅ Split {len(train_files)} training and {len(val_files)} validation samples")
        
        return base_output_dir
        
    def create_yaml_config(self, data_dir, save_path):
        """Step 4: Create YAML configuration file"""
        print("📝 Step 4: Creating YAML configuration...")
        
        yaml_content = f"""
train: {data_dir}/train
val: {data_dir}/val

nc: 1
names: ['caddisfly']  # or ['plate'] depending on your needs
"""
        
        with open(save_path, 'w') as f:
            f.write(yaml_content.strip())
            
        print(f"✅ YAML config written to: {save_path}")
        
    def run_full_pipeline(self):
        """Run complete preprocessing pipeline"""
        print("🚀 Starting full preprocessing pipeline...")
        
        # Step 1: Resize images
        resized_dir = self.output_base_dir / "resized_images_standardized_final"
        self.resize_images(self.raw_image_dir, resized_dir)
        
        # Step 2: Convert labels
        self.convert_labels(resized_dir)
        
        # Step 3: Split dataset
        dataset_dir = self.split_dataset(resized_dir, self.output_base_dir)
        
        # Step 4: Create YAML config
        yaml_path = Path("/content/drive/MyDrive/custom_data.yaml")
        self.create_yaml_config(dataset_dir, yaml_path)
        
        print("\n✅ Preprocessing pipeline completed!")
        print(f"📁 Dataset location: {dataset_dir}")
        print(f"📄 Config file: {yaml_path}")
        
        return dataset_dir, yaml_path

if __name__ == "__main__":
    # Usage example
    preprocessor = YOLODataPreprocessor(
        raw_image_dir="/content/all_images",
        output_base_dir="/content"
    )
    preprocessor.run_full_pipeline()
