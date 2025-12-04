# BDD100K Robust Object Detection

This project implements a robust object detection pipeline for the BDD100K dataset, focusing on analyzing performance under adverse weather conditions. It uses YOLOv8 as the baseline detector and includes an enhanced pipeline with synthetic weather augmentation and SAHI.

## 1. Installation and Usage Setup

### Prerequisites
- Python 3.8+
- CUDA-enabled GPU (recommended for training)

### Setup
1. Clone this repository (or unzip the project).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 2. Data Loading
The project requires the BDD100K dataset.

1. **Download**: Visit the [BDD100K Download Page](http://bdd-data.berkeley.edu/download.html) and download:
   - `100k Images`
   - `Labels`
2. **Structure**: Extract the data into a `bdd100k` folder in the project root (or update paths in scripts accordingly):
   ```
   bdd100k/
   ├── images/
   │   ├── 100k/
   │   │   ├── train/
   │   │   ├── val/
   │   │   └── test/
   └── labels/
       └── bdd100k_labels_images_train.json
       └── bdd100k_labels_images_val.json
   ```
   ```
3. **Preprocessing**:
   
   **Option A: Baseline (Clear Weather Only)**
   ```bash
   python data/data_prep.py
   ```

   **Option B: Enhanced Pipeline (Mixed Weather + Augmentation)**
   This generates the 30k dataset with synthetic rain/fog/snow and class balancing.
   ```bash
   python data/data_prep_enhanced.py
   ```

## 3. Training and Evaluation

### Training

**Baseline (YOLOv8n)**:
```bash
python models/train.py
```

**Enhanced (YOLOv8m + Augmentation)**:
```bash
python models/train_enhanced.py
```

### Evaluation

**Standard Evaluation**:
```bash
python models/evaluate.py
```

**SAHI Evaluation (Small Object Detection)**:
```bash
python sahi_eval.py
```

## 4. Exploratory Data Analysis (EDA)
To generate analysis reports and visualizations:
```bash
python eda/eda_analysis.py
```

## 6. GitHub Setup
To push this project to GitHub:

1.  **Initialize Git**:
    ```bash
    git init
    ```
2.  **Create .gitignore**:
    Create a `.gitignore` file to exclude large datasets and model weights:
    ```text
    __pycache__/
    *.pt
    datasets/
    bdd100k/
    runs/
    .ipynb_checkpoints/
    ```
3.  **Add Files**:
    ```bash
    git add .
    git commit -m "Initial commit: Robust BDD100K Object Detection Pipeline"
    ```
4.  **Push to GitHub**:
    -   Create a new repository on GitHub.
    -   Run the commands provided by GitHub (replace `URL` with your repo URL):
    ```bash
    git remote add origin <YOUR_GITHUB_REPO_URL>
    git branch -M main
    git push -u origin main
    ```
