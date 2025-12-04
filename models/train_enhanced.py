from ultralytics import YOLO
from pathlib import Path
import torch

def train_model_enhanced():
    print("=" * 60)
    print("ENHANCED TRAINING CONFIGURATION")
    print("=" * 60)
    
    # Load YOLOv8m (Medium) - Better than YOLOv8n
    print("Loading YOLOv8m (Medium) model...")
    model = YOLO('yolov8m.pt')  # Upgraded from yolov8n
    
    # Data path
    data_path = Path("datasets/bdd100k_yolo_enhanced/data.yaml").absolute()
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run data_prep_enhanced.py first.")
        return

    # Device selection
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("WARNING: Training on CPU will be VERY slow (days).")
        print("Consider using Kaggle/Colab with GPU for faster training.")
    
    print("\nTraining Configuration:")
    print(f"  Model: YOLOv8m")
    print(f"  Epochs: 100")
    print(f"  Batch: 16")
    print(f"  Image Size: 640")
    print(f"  Data Augmentation: ENABLED")
    print(f"  Mixed Precision: AUTO")
    print("=" * 60)
    
    # Enhanced training with data augmentation
    results = model.train(
        data=str(data_path),
        epochs=100,
        imgsz=640,
        batch=16,
        
        # Data Augmentation (AGGRESSIVE)
        hsv_h=0.015,      # Hue augmentation (color variation)
        hsv_s=0.7,        # Saturation augmentation
        hsv_v=0.4,        # Value (brightness) augmentation
        degrees=10.0,     # Rotation augmentation
        translate=0.1,    # Translation augmentation
        scale=0.5,        # Scale augmentation
        shear=0.0,        # Shear augmentation
        perspective=0.0,  # Perspective augmentation
        flipud=0.0,       # Vertical flip probability
        fliplr=0.5,       # Horizontal flip probability (50%)
        mosaic=1.0,       # Mosaic augmentation probability
        mixup=0.1,        # Mixup augmentation probability
        copy_paste=0.0,   # Copy-paste augmentation
        
        # Training hyperparameters
        optimizer='AdamW',  # AdamW optimizer
        lr0=0.001,         # Initial learning rate
        lrf=0.01,          # Final learning rate (lr0 * lrf)
        momentum=0.937,    # Momentum
        weight_decay=0.0005,  # Weight decay
        warmup_epochs=3.0,    # Warmup epochs
        warmup_momentum=0.8,  # Warmup momentum
        warmup_bias_lr=0.1,   # Warmup bias learning rate
        
        # Loss weights (adjust for class imbalance)
        box=7.5,           # Box loss weight
        cls=0.5,           # Class loss weight
        dfl=1.5,           # DFL loss weight
        
        # Other settings
        patience=20,       # Early stopping patience (increased)
        save=True,         # Save checkpoints
        save_period=10,    # Save every 10 epochs
        cache=False,       # Don't cache images (memory intensive)
        device=device,
        workers=8,         # Data loader workers
        project='runs/detect',
        name='bdd_enhanced_yolov8m',
        exist_ok=True,
        pretrained=True,
        verbose=True,
        seed=42,
        deterministic=False,
        single_cls=False,
        rect=False,
        cos_lr=True,       # Cosine LR scheduler
        close_mosaic=10,   # Disable mosaic in last 10 epochs
        amp=True,          # Automatic Mixed Precision
        fraction=1.0,      # Use 100% of dataset
        profile=False,
        freeze=None,       # Don't freeze layers
        multi_scale=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best model saved to: runs/detect/bdd_enhanced_yolov8m/weights/best.pt")
    print(f"Results saved to: runs/detect/bdd_enhanced_yolov8m/")
    print("\nNext step: Run models/evaluate_enhanced.py")

if __name__ == "__main__":
    train_model_enhanced()
