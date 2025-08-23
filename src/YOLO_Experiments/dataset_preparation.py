import shutil, random
from pathlib import Path
from datetime import datetime

# Set random seed for reproducibility
random.seed(42)

# Base output directory with timestamp
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
base_output_dir = Path(f"/content/yolo_{timestamp}")

# Define train/val structure under timestamped base
train_img_dir = base_output_dir / "train/images"
train_lbl_dir = base_output_dir / "train/labels"
val_img_dir   = base_output_dir / "val/images"
val_lbl_dir   = base_output_dir / "val/labels"

# Make all necessary folders
for folder in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
    folder.mkdir(parents=True, exist_ok=True)

# Source of all labeled images
source_dir = Path('/content/resized_images_standardized_final')

# Gather all image files
image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.JPG'))
random.shuffle(image_files)

# Split 80/20
split_idx = int(0.8 * len(image_files))
train_files, val_files = image_files[:split_idx], image_files[split_idx:]

# Function to move image/label pairs
def move_pair(files, img_dest, lbl_dest):
    for img_path in files:
        label_path = img_path.with_suffix('.txt')
        if label_path.exists():
            shutil.move(str(img_path), img_dest / img_path.name)
            shutil.move(str(label_path), lbl_dest / label_path.name)

# Move the data
move_pair(train_files, train_img_dir, train_lbl_dir)
move_pair(val_files, val_img_dir, val_lbl_dir)

print(f"✅ Moved {len(train_files)} training and {len(val_files)} validation samples to {base_output_dir}")
