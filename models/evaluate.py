from ultralytics import YOLO
from pathlib import Path

def evaluate_model():
    # Load the trained model
    # Adjust path if training run name changed
    model_path = Path('runs/detect/bdd_synthetic_weather/weights/best.pt')
    
    if not model_path.exists():
        print(f"Warning: Trained model not found at {model_path}. Using pretrained yolov8n.pt for demo.")
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO(model_path)

    # Evaluate on the test set (which we populated with adverse weather in data_prep.py)
    data_path = Path("datasets/bdd100k_yolo/data.yaml").absolute()
    
    if not data_path.exists():
        print(f"Error: {data_path} not found.")
        return

    print("Starting evaluation on Test set (Adverse Weather)...")
    metrics = model.val(
        data=str(data_path),
        split='test',
        project='runs/detect',
        name='bdd_eval_adverse',
        augment=True # Enable Test Time Augmentation (TTA)
    )
    
    print(f"mAP50-95: {metrics.box.map}")
    print(f"mAP50: {metrics.box.map50}")
    print("Evaluation complete.")

if __name__ == "__main__":
    evaluate_model()
