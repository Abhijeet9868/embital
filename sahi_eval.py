import os
from pathlib import Path
import torch
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# Configuration (Match notebook paths)
# Configuration (Match notebook paths)
WORKING_DIR = Path(".")
OUTPUT_DATASET_DIR = WORKING_DIR / "datasets/bdd100k_yolo"
BEST_MODEL_PATH = WORKING_DIR / 'runs/detect/bdd_baseline_clear/weights/best.pt'

def run_sahi_eval():
    print("=" * 60)
    print("SAHI INFERENCE EVALUATION")
    print("=" * 60)

    if not BEST_MODEL_PATH.exists():
        print(f"Error: Model not found at {BEST_MODEL_PATH}")
        print("Please ensure you have trained the model using the notebook first.")
        return

    # Initialize SAHI model
    print("Initializing SAHI model...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_path=str(BEST_MODEL_PATH),
        model_type='yolov8',
        device='cuda' if torch.cuda.is_available() else 'cpu',
        confidence_threshold=0.25,
        image_size=640
    )

    # Test Images
    test_images_dir = OUTPUT_DATASET_DIR / 'images/test'
    if not test_images_dir.exists():
         print(f"Test images directory not found: {test_images_dir}")
         return
         
    test_images = list(test_images_dir.glob('*.jpg'))[:3]
    
    if not test_images:
        print("No test images found to evaluate.")
        return

    print(f"\nRunning SAHI comparison on {len(test_images)} test images...")

    # Load standard model for comparison
    model = YOLO(BEST_MODEL_PATH)

    for img_path in test_images:
        # Standard Inference
        standard_results = model(img_path, verbose=False)
        
        # SAHI Inference
        sahi_result = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2
        )
        
        print(f"\nImage: {img_path.name}")
        print(f"Standard Detections: {len(standard_results[0].boxes)}")
        print(f"SAHI Detections:     {len(sahi_result.object_prediction_list)}")

if __name__ == "__main__":
    # Ensure SAHI is installed
    try:
        import sahi
    except ImportError:
        print("Installing SAHI...")
        os.system("pip install -q sahi")
        
    run_sahi_eval()
