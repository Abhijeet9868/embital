import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import random

# Configuration
BDD_ROOT = Path(".")  # Current workspace root
# Labels: bdd100k_labels/100k/train
LABELS_DIR = BDD_ROOT / 'bdd100k_labels' / '100k' / 'train'
OUTPUT_DIR = Path("eda/plots")

def load_data(sample_size=2000):
    print(f"Loading data from {LABELS_DIR}...")
    if not LABELS_DIR.exists():
        print(f"Error: {LABELS_DIR} not found.")
        return []

    json_files = list(LABELS_DIR.glob("*.json"))
    if not json_files:
        print("No JSON files found.")
        return []

    # Sample to avoid reading all 70k files for EDA
    random.seed(42)
    if len(json_files) > sample_size:
        json_files = random.sample(json_files, sample_size)
    
    data = []
    print(f"Reading {len(json_files)} files...")
    for jf in tqdm(json_files):
        try:
            with open(jf) as f:
                d = json.load(f)
                data.append(d)
        except Exception as e:
            print(f"Error reading {jf}: {e}")
            
    return data

def plot_object_distribution(data):
    print("Generating object distribution plot...")
    objects = []
    for img in data:
        # Structure: img['frames'][0]['objects']
        frames = img.get('frames', [])
        for frame in frames:
            for obj in frame.get('objects', []):
                objects.append(obj['category'])
    
    if not objects:
        print("No objects found to plot.")
        return

    df = pd.DataFrame(objects, columns=['Category'])
    
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='Category', order=df['Category'].value_counts().index)
    plt.title('Object Category Distribution')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'object_distribution.png')
    print(f"Saved {OUTPUT_DIR / 'object_distribution.png'}")
    plt.close()

def plot_weather_distribution(data):
    print("Generating weather distribution plot...")
    weather = []
    for img in data:
        if 'attributes' in img and 'weather' in img['attributes']:
            weather.append(img['attributes']['weather'])
            
    if not weather:
        print("No weather attributes found.")
        return

    df = pd.DataFrame(weather, columns=['Weather'])
    
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Weather', order=df['Weather'].value_counts().index)
    plt.title('Weather Condition Distribution')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'weather_distribution.png')
    print(f"Saved {OUTPUT_DIR / 'weather_distribution.png'}")
    plt.close()

def plot_object_size_distribution(data):
    print("Generating object size distribution histogram...")
    sizes = []
    
    for img in data:
        frames = img.get('frames', [])
        for frame in frames:
            for obj in frame.get('objects', []):
                bbox = obj.get('box2d', {})
                if bbox:
                    x1, y1 = bbox.get('x1', 0), bbox.get('y1', 0)
                    x2, y2 = bbox.get('x2', 0), bbox.get('y2', 0)
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    sizes.append(area)
    
    if not sizes:
        print("No object sizes found to plot.")
        return
    
    # Categorize by size (small, medium, large)
    df = pd.DataFrame(sizes, columns=['Area'])
    
    plt.figure(figsize=(12, 6))
    plt.hist(df['Area'], bins=50, edgecolor='black', alpha=0.7)
    plt.title('Object Size Distribution (Bounding Box Area)')
    plt.xlabel('Area (pixels²)')
    plt.ylabel('Frequency')
    plt.yscale('log')  # Log scale for better visualization
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'object_size_distribution.png')
    print(f"Saved {OUTPUT_DIR / 'object_size_distribution.png'}")
    plt.close()

def plot_timeofday_weather_crosstab(data):
    print("Generating time of day vs weather crosstab...")
    records = []
    
    for img in data:
        if 'attributes' in img:
            attrs = img['attributes']
            timeofday = attrs.get('timeofday', 'unknown')
            weather = attrs.get('weather', 'unknown')
            records.append({'TimeOfDay': timeofday, 'Weather': weather})
    
    if not records:
        print("No time of day or weather attributes found.")
        return
    
    df = pd.DataFrame(records)
    
    # Create crosstab
    crosstab = pd.crosstab(df['TimeOfDay'], df['Weather'])
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlOrRd', cbar_kws={'label': 'Count'})
    plt.title('Time of Day vs Weather Condition')
    plt.xlabel('Weather')
    plt.ylabel('Time of Day')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'timeofday_weather_crosstab.png')
    print(f"Saved {OUTPUT_DIR / 'timeofday_weather_crosstab.png'}")
    plt.close()

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    data = load_data()
    if not data:
        return

    plot_object_distribution(data)
    plot_weather_distribution(data)
    plot_object_size_distribution(data)
    plot_timeofday_weather_crosstab(data)
    print("EDA Analysis Complete.")

if __name__ == "__main__":
    main()
