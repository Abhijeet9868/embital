import json
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import yaml

# Configuration
BDD_ROOT = Path(".")  # Current workspace root
OUTPUT_DIR = Path("datasets/bdd100k_yolo")
SAMPLE_SIZE = 2000  # Number of images to use for training (downsampling)
SEED = 42

# BDD100K Classes to YOLO Classes Mapping
# We will focus on 'car', 'bus', 'truck', 'motorcycle', 'bicycle', 'rider', 'person', 'train'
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

import cv2
import numpy as np

# ... (existing imports)

def add_rain(image):
    image = image.copy()
    h, w, _ = image.shape
    # Generate random slanted lines
    num_drops = 500
    for _ in range(num_drops):
        x = random.randint(0, w)
        y = random.randint(0, h)
        length = random.randint(10, 20)
        cv2.line(image, (x, y), (x + 2, y + length), (200, 200, 200), 1)
    # Darken slightly
    image = cv2.addWeighted(image, 0.8, np.zeros(image.shape, image.dtype), 0, 0)
    return image

def add_fog(image):
    image = image.copy()
    h, w, _ = image.shape
    overlay = image.copy()
    output = image.copy()
    alpha = 0.4  # Transparency factor
    cv2.rectangle(overlay, (0, 0), (w, h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    return output

def add_snow(image):
    image = image.copy()
    h, w, _ = image.shape
    num_flakes = 500
    for _ in range(num_flakes):
        x = random.randint(0, w)
        y = random.randint(0, h)
        r = random.randint(1, 3)
        cv2.circle(image, (x, y), r, (255, 255, 255), -1)
    return image

def process_dataset(label_dir, split_name, image_source_dir, weather_filter=None, sample_limit=None):
    print(f"Processing {split_name} from {label_dir}...")
    
    # Get all JSON files
    json_files = list(label_dir.glob("*.json"))
    
    if not json_files:
        print(f"Warning: No JSON files found in {label_dir}. Skipping.")
        return

    # Shuffle to get random sample
    random.seed(SEED)
    random.shuffle(json_files)
    
    valid_files = []
    print(f"Scanning files for filtering (Total: {len(json_files)})...")
    
    count = 0
    # We scan until we fill the sample limit to avoid reading all 70k files if possible
    # But we need to maintain randomness. Since we shuffled, taking the first N that match filter is random.
    
    for jf in tqdm(json_files):
        if sample_limit and count >= sample_limit:
            break
            
        try:
            with open(jf) as f:
                data = json.load(f)
                
            # Filter by weather if specified
            if weather_filter:
                # Attributes are at top level in these individual JSONs
                if 'attributes' in data and 'weather' in data['attributes']:
                    if data['attributes']['weather'] not in weather_filter:
                        continue
                else:
                    # Fallback or skip if attributes missing
                    continue
            
            valid_files.append(data)
            count += 1
        except Exception as e:
            print(f"Error reading {jf}: {e}")
            continue

    print(f"Selected {len(valid_files)} images for {split_name}")

    for img_data in tqdm(valid_files):
        filename = img_data['name']
        # Append .jpg as the images are jpgs
        image_filename = filename + ".jpg"
        
        img_w = 1280 # BDD100K image width
        img_h = 720  # BDD100K image height
        
        # Copy Image
        src_img = image_source_dir / image_filename
        dst_img = OUTPUT_DIR / 'images' / split_name / image_filename
        
        if not src_img.exists():
            # print(f"Image not found: {src_img}")
            continue

        # Apply synthetic weather augmentation for training set only
        if split_name == 'train' and random.random() < 0.5:
            # Read image using cv2
            img = cv2.imread(str(src_img))
            if img is not None:
                effect = random.choice(['rain', 'fog', 'snow'])
                if effect == 'rain':
                    img = add_rain(img)
                elif effect == 'fog':
                    img = add_fog(img)
                elif effect == 'snow':
                    img = add_snow(img)
                
                cv2.imwrite(str(dst_img), img)
            else:
                # Fallback if read fails
                shutil.copy(src_img, dst_img)
        else:
            shutil.copy(src_img, dst_img)

        # Process Labels
        label_file = OUTPUT_DIR / 'labels' / split_name / (filename + ".txt")
        with open(label_file, 'w') as out_f:
            # Structure: data['frames'][0]['objects']
            frames = img_data.get('frames', [])
            for frame in frames:
                for label in frame.get('objects', []):
                    if label['category'] in CLASS_MAP:
                        cls_id = CLASS_MAP[label['category']]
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
    print(f"Created {OUTPUT_DIR / 'data.yaml'}")

def main():
    setup_directories()
    
    # Define paths based on actual structure found
    # Images: bdd100k_images_100k/100k/{train,val,test}
    # Labels: bdd100k_labels/100k/{train,val}
    
    labels_root = BDD_ROOT / "bdd100k_labels" / "100k"
    images_root = BDD_ROOT / "bdd100k_images_100k" / "100k"
    
    train_labels_dir = labels_root / "train"
    val_labels_dir = labels_root / "val"
    
    train_images_dir = images_root / "train"
    val_images_dir = images_root / "val"

    # 1. Train Set: Clear Weather Only
    process_dataset(train_labels_dir, 'train', train_images_dir, weather_filter=['clear'], sample_limit=SAMPLE_SIZE)

    # 2. Val Set: Adverse Weather (from val set)
    adverse_weather = ['rainy', 'snowy', 'foggy']
    process_dataset(val_labels_dir, 'val', val_images_dir, weather_filter=adverse_weather, sample_limit=500)
    
    # 3. Test Set: Also Adverse Weather (using val set again for this exercise)
    process_dataset(val_labels_dir, 'test', val_images_dir, weather_filter=adverse_weather, sample_limit=500)

    create_yaml()
    print("Data preparation complete.")

if __name__ == "__main__":
    main()
