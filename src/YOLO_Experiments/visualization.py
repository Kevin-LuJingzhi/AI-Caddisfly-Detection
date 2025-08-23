# --- Parameters (modify as needed) ---
YOLO_MODEL_PATH   = "/content/drive/MyDrive/best_B71.pt"
SAM_CHECKPOINT    = "./sam_vit_h.pth"
SAM_CHECKPOINT_URL= "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_TYPE          = "default"
IMAGES_DIR        = "/content/drive/MyDrive/resized_images_standardized_final"
IMGSZ             = 640
OVERLAY_COLOUR    = (255, 0, 0)
ALPHA             = 0.5

# --- Imports ---
import os
from pathlib import Path
import urllib.request
import cv2
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

# --- Mount Google Drive ---
from google.colab import drive
drive.mount('/content/drive')

# --- Generate timestamped output directories (on Google Drive) ---
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OUT_MASK_DIR = Path(f"/content/drive/MyDrive/masks_{timestamp}")
OUT_OVERLAY_DIR = Path(f"/content/drive/MyDrive/overlays_{timestamp}")

# --- Download SAM checkpoint if missing ---
if not os.path.exists(SAM_CHECKPOINT):
    print(f"Downloading SAM checkpoint from {SAM_CHECKPOINT_URL}...")
    urllib.request.urlretrieve(SAM_CHECKPOINT_URL, SAM_CHECKPOINT)

# --- Load SAM ---
def load_sam(model_type: str, checkpoint: str) -> SamPredictor:
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    predictor = SamPredictor(sam)
    return predictor

# --- Process a single image ---
def process_image(
    image_path: Path,
    yolo_model: YOLO,
    predictor: SamPredictor,
    mask_dir: Path,
    overlay_dir: Path
) -> None:
    """
    Run YOLO detection and SAM segmentation on one image.
    Save only the mask with the highest-confidence bounding box.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"Failed to load {image_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    results = yolo_model(str(image_path), imgsz=IMGSZ)
    if not results or not results[0].boxes:
        print(f"No detections in {image_path.name}")
        return

    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

    # Choose the highest confidence detection
    max_idx = np.argmax(confs)
    best_box = boxes[max_idx]

    predictor.set_image(img_rgb)
    mask, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=np.array(best_box)[None, :],
        multimask_output=False
    )
    m = mask[0].astype(bool)

    # Apply overlay
    overlay = img_rgb.astype(np.float32).copy()
    overlay[m] = (ALPHA * np.array(OVERLAY_COLOUR) + (1 - ALPHA) * overlay[m]).astype(np.uint8)

    # Save results
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / f"{image_path.stem}_mask.png"
    overlay_path = overlay_dir / f"{image_path.stem}_overlay.png"
    cv2.imwrite(str(mask_path), (m.astype(np.uint8) * 255))
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

# --- Run batch processing ---
print("🚀 Loading YOLO model...")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("✅ YOLO model loaded.")

print("🚀 Loading SAM predictor...")
predictor = load_sam(SAM_TYPE, SAM_CHECKPOINT)
print("✅ SAM predictor loaded.")

valid_exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
image_dir = Path(IMAGES_DIR)
image_files = sorted([f for f in image_dir.iterdir() if f.suffix.lower() in valid_exts])

if not image_files:
    print("❌ No valid image files found.")
else:
    for img_file in image_files:
        print(f"🔍 Processing {img_file.name}...")
        process_image(
            image_path=img_file,
            yolo_model=yolo_model,
            predictor=predictor,
            mask_dir=OUT_MASK_DIR,
            overlay_dir=OUT_OVERLAY_DIR
        )
    print(f"\n✅ Batch processing complete.")
    print(f"🗂️ Masks saved to: {OUT_MASK_DIR}")
    print(f"🖼️ Overlays saved to: {OUT_OVERLAY_DIR}")
