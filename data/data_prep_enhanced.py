import json
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import yaml
from collections import Counter

# Configuration
BDD_ROOT = Path(".")  # Current workspace root
OUTPUT_DIR = Path("datasets/bdd100k_yolo_enhanced")
TRAIN_SIZE = 30000  # Increased from 2000
VAL_SIZE = 6000     # Increased from 500
TEST_SIZE = 500     # Keep test small for adverse weather evaluation
SEED = 42

# BDD100K Classes to YOLO Classes Mapping
CLASS_MAP = {
    "pedestrian": 0,
    "rider": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "train": 5,
    "motorcycle": 6,
    "bicycle": 7,
}

# Rare classes that need oversampling
RARE_CLASSES = {"rider", "train", "motorcycle", "bicycle"}

def setup_directories():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    
    for split in ['train', 'val', 'test']:
        (OUTPUT_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box['x1'] + box['x2']) / 2.0
    y = (box['y1'] + box['y2']) / 2.0
    w = box['x2'] - box['x1']
    h = box['y2'] - box['y1']
    return (x * dw, y * dh, w * dw, h * dh)

def has_rare_class(img_data):
    """Check if image contains any rare classes"""
    frames = img_data.get('frames', [])
    for frame in frames:
        for obj in frame.get('objects', []):
            if obj['category'] in RARE_CLASSES:
                return True
    return False

def process_dataset_enhanced(label_dir, split_name, image_source_dir, weather_filter=None, 
                             sample_limit=None, oversample_rare=False):
    print(f"\nProcessing {split_name} from {label_dir}...")
    
    if not label_dir.exists():
        print(f"Warning: {label_dir} not found. Skipping.")
        return

    json_files = list(label_dir.glob("*.json"))
    if not json_files:
        print(f"Warning: No JSON files found in {label_dir}.")
        return

    # Shuffle
    random.seed(SEED)
    random.shuffle(json_files)
    
    valid_files = []
    rare_class_files = []
    count = 0
    
    print(f"Scanning {len(json_files)} files...")
    for jf in tqdm(json_files):
        if sample_limit and count >= sample_limit and not oversample_rare:
            break
            
        try:
            with open(jf) as f:
                data = json.load(f)
                
            # Filter by weather
            if weather_filter:
                if 'attributes' in data and 'weather' in data['attributes']:
                    if data['attributes']['weather'] not in weather_filter:
                        continue
                else:
                    continue
            
            # Separate rare class images for oversampling
            if oversample_rare and has_rare_class(data):
                rare_class_files.append(data)
            
            valid_files.append(data)
            count += 1
            
        except Exception as e:
            continue

    # Oversample rare classes (add them again to balance dataset)
    if oversample_rare and rare_class_files:
        oversample_count = min(len(rare_class_files) * 2, sample_limit // 10)  # Add up to 10% more
        print(f"Oversampling {oversample_count} images with rare classes...")
        valid_files.extend(random.sample(rare_class_files, min(oversample_count, len(rare_class_files))))

    print(f"Selected {len(valid_files)} images for {split_name}")

    for img_data in tqdm(valid_files):
        filename = img_data['name']
        image_filename = filename + ".jpg"
        
        img_w = 1280
        img_h = 720
        
        # Copy Image
        src_img = image_source_dir / image_filename
        dst_img = OUTPUT_DIR / 'images' / split_name / image_filename
        
        if not src_img.exists():
            continue

        shutil.copy(src_img, dst_img)

        # Process Labels
        label_file = OUTPUT_DIR / 'labels' / split_name / (filename + ".txt")
        with open(label_file, 'w') as out_f:
            frames = img_data.get('frames', [])
            for frame in frames:
                for label in frame.get('objects', []):
                    if label['category'] in CLASS_MAP:
                        cls_id = CLASS_MAP[label['category']]
                        if 'box2d' not in label:
                            continue
                        box = label['box2d']
                        bb = convert_box((img_w, img_h), box)
                        out_f.write(f"{cls_id} {bb[0]} {bb[1]} {bb[2]} {bb[3]}\n")

def create_yaml():
    yaml_content = {
        'path': str(OUTPUT_DIR.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {v: k for k, v in CLASS_MAP.items()}
    }
    
    with open(OUTPUT_DIR / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f)
    print(f"\nCreated {OUTPUT_DIR / 'data.yaml'}")

def main():
    print("=" * 60)
    print("ENHANCED DATA PREPARATION")
    print("=" * 60)
    print(f"Training samples: {TRAIN_SIZE}")
    print(f"Validation samples: {VAL_SIZE}")
    print(f"Test samples: {TEST_SIZE}")
    print(f"Mixed weather training: 70% clear + 30% adverse")
    print(f"Class balancing: Oversampling rare classes")
    print("=" * 60)
    
    setup_directories()
    
    # Define paths
    labels_root = BDD_ROOT / "bdd100k_labels" / "100k"
    images_root = BDD_ROOT / "bdd100k_images_100k" / "100k"
    
    train_labels_dir = labels_root / "train"
    val_labels_dir = labels_root / "val"
    
    train_images_dir = images_root / "train"
    val_images_dir = images_root / "val"

    # 1. Train Set: Mixed Weather (70% clear + 30% adverse) with class balancing
    print("\n[1/3] Processing TRAINING set...")
    clear_count = int(TRAIN_SIZE * 0.7)
    adverse_count = int(TRAIN_SIZE * 0.3)
    
    # Get clear weather samples
    process_dataset_enhanced(
        train_labels_dir, 'train', train_images_dir, 
        weather_filter=['clear'], 
        sample_limit=clear_count,
        oversample_rare=True
    )
    
    # Add adverse weather samples to training
    adverse_weather = ['rainy', 'snowy', 'foggy']
    process_dataset_enhanced(
        train_labels_dir, 'train', train_images_dir, 
        weather_filter=adverse_weather, 
        sample_limit=adverse_count,
        oversample_rare=True
    )

    # 2. Validation Set: Mixed Weather
    print("\n[2/3] Processing VALIDATION set...")
    process_dataset_enhanced(
        val_labels_dir, 'val', val_images_dir, 
        weather_filter=None,  # All weather conditions
        sample_limit=VAL_SIZE,
        oversample_rare=False
    )
    
    # 3. Test Set: Adverse Weather Only (for evaluation)
    print("\n[3/3] Processing TEST set...")
    process_dataset_enhanced(
        val_labels_dir, 'test', val_images_dir, 
        weather_filter=adverse_weather, 
        sample_limit=TEST_SIZE,
        oversample_rare=False
    )

    create_yaml()
    
    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Next step: Run models/train_enhanced.py")

if __name__ == "__main__":
    main()
