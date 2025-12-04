from ultralytics import YOLO
from pathlib import Path
import torch

def train_smoke_test():
    print("=" * 60)
    print("SMOKE TEST: ENHANCED TRAINING")
    print("=" * 60)
    
    model = YOLO('yolov8n.pt') # Use Nano for speed in smoke test
    data_path = Path("datasets/bdd100k_yolo_enhanced/data.yaml").absolute()
    
    print(f"Data Path: {data_path}")
    
    results = model.train(
        data=str(data_path),
        epochs=1,           # ONLY 1 EPOCH
        imgsz=320,          # SMALLER SIZE
        batch=4,            # SMALL BATCH
        project='runs/detect',
        name='smoke_test_enhanced',
        exist_ok=True,
        verbose=True
    )
    print("Smoke test complete.")

if __name__ == "__main__":
    train_smoke_test()
