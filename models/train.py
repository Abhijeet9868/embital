from ultralytics import YOLO
from pathlib import Path

def train_model():
    # Load a model
    model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

    # Train the model
    # Assuming data.yaml is created by data_prep.py in datasets/bdd100k_yolo/data.yaml
    data_path = Path("datasets/bdd100k_yolo/data.yaml").absolute()
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run data_prep.py first.")
        return

    import torch
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    print(f"Starting training with data from {data_path}...")
    results = model.train(
        data=str(data_path),
        epochs=100,  # Increased to 100 for better accuracy
        imgsz=640,
        batch=16,
        project='runs/detect',
        name='bdd_synthetic_weather',
        exist_ok=True,
        device=device,
        patience=10,  # Early stopping patience
        cos_lr=True, # Cosine learning rate scheduler
        mosaic=1.0   # Ensure Mosaic augmentation is enabled
    )
    print("Training complete.")

if __name__ == "__main__":
    train_model()
