from ultralytics import YOLO
from pathlib import Path
import torch

def evaluate_model_enhanced():
    print("=" * 60)
    print("ENHANCED MODEL EVALUATION")
    print("=" * 60)
    
    # Load the trained model
    model_path = Path('runs/detect/bdd_enhanced_yolov8m/weights/best.pt')
    
    if not model_path.exists():
        print(f"Warning: Enhanced model not found at {model_path}.")
        print("Using pretrained yolov8m.pt for demo.")
        model = YOLO('yolov8m.pt')
    else:
        print(f"Loading enhanced model from {model_path}")
        model = YOLO(model_path)

    # Data path
    data_path = Path("datasets/bdd100k_yolo_enhanced/data.yaml").absolute()
    
    if not data_path.exists():
        print(f"Error: {data_path} not found.")
        return

    # Device selection
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("\nEvaluating on Adverse Weather Test Set...")
    print("=" * 60)
    
    # Evaluate
    metrics = model.val(
        data=str(data_path),
        split='test',
        batch=16,
        imgsz=640,
        device=device,
        project='runs/detect',
        name='bdd_enhanced_eval',
        save_json=True,
        save_hybrid=False,
        conf=0.001,
        iou=0.6,
        max_det=300,
        half=False,
        plots=True,
        verbose=True,
    )
    
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"mAP50-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    print(f"mAP50:    {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"mAP75:    {metrics.box.map75:.4f} ({metrics.box.map75*100:.2f}%)")
    
    print("\nPer-Class mAP50:")
    print("-" * 60)
    class_names = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
    for i, name in enumerate(class_names):
        if i < len(metrics.box.maps):
            print(f"  {name:12s}: {metrics.box.maps[i]:.4f} ({metrics.box.maps[i]*100:.2f}%)")
    
    print("\n" + "=" * 60)
    print(f"Results saved to: runs/detect/bdd_enhanced_eval/")
    print("=" * 60)

if __name__ == "__main__":
    evaluate_model_enhanced()
