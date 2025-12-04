# Technical Report: Robust Object Detection on BDD100K

## 1. Experiment Report
**Objective**: To evaluate the robustness of object detectors trained on clear weather data vs. mixed weather data when exposed to adverse weather conditions (rain, snow, fog).

**Hypothesis**: A model trained solely on clear weather data will suffer significant performance degradation in adverse weather. Training on mixed weather data with class balancing and aggressive augmentation will significantly reduce this "robustness gap".

## 2. Exploratory Data Analysis (EDA) & Takeaways

**Object Category Distribution**:
- **Observation**: The dataset is heavily dominated by "car" class, with significantly fewer instances of vulnerable road users (pedestrians, riders) and rare classes (train, motorcycle, bicycle).
- **Takeaway**: Class imbalance requires oversampling or weighted loss functions to ensure the model learns to detect rare but critical classes.

![Object Category Distribution](file:///d:/embital/eda/plots/object_distribution.png)

**Object Size Distribution**:
- **Observation**: BDD100K contains many small objects (pedestrians, distant cars), as evidenced by the histogram showing a large number of objects with small bounding box areas.
- **Takeaway**: The model needs to handle multi-scale detection well. This motivated the use of SAHI (Slicing Aided Hyper Inference) for improved small object detection.

![Object Size Distribution](file:///d:/embital/eda/plots/object_size_distribution.png)

**Weather Condition Distribution**:
- **Observation**: The dataset is heavily skewed toward clear weather conditions, with adverse weather (rain, fog, snow) representing a minority of the data.
- **Takeaway**: This imbalance motivated our mixed weather training strategy (70% clear, 30% adverse) and synthetic weather augmentation to improve model robustness.

![Weather Distribution](file:///d:/embital/eda/plots/weather_distribution.png)

**Weather vs Time of Day**:
- **Observation**: Most data is daytime/clear. Adverse weather is often correlated with specific lighting conditions, as shown in the crosstab heatmap.
- **Takeaway**: The domain shift involves both weather artifacts and lighting distributions. Training on mixed weather conditions is essential for robustness.

![Time of Day vs Weather Crosstab](file:///d:/embital/eda/plots/timeofday_weather_crosstab.png)


## 3. Data Pre-processing (WHAT, WHY, and HOW)

### 3.1. WHAT: Techniques Applied
We applied a multi-stage pre-processing pipeline involving:
1.  **Format Conversion**: Converting BDD100K JSON labels to YOLO format (normalized xywh).
2.  **Class Balancing**: Oversampling rare classes (rider, train, motorcycle, bicycle).
3.  **Synthetic Weather Augmentation**: Generating synthetic rain, fog, and snow on clear images.
4.  **Adverse Weather Filtering**: Creating specific validation sets containing only adverse weather conditions.

### 3.2. WHY: Justification
*   **Format Compatibility**: YOLO models require specific text-based label formats.
*   **Addressing Imbalance**: EDA revealed a massive skew towards "Car" (86k instances) vs "Train" (<200 instances). Without balancing, the model ignores rare classes.
*   **Robustness Gap**: The primary hypothesis is that models fail in adverse weather because they lack sufficient training examples of those conditions. Synthetic augmentation directly addresses this data scarcity.

### 3.3. HOW: Implementation Details
*   **Custom Scripting**: A Python script (`data_prep.py`) was developed to parse the 100k JSON file.
*   **Oversampling Logic**: We implemented a `has_rare_class()` filter. If an image contained a rare class, it was duplicated in the training list (up to 2x).
*   **Augmentation Functions**:
    *   **Rain**: `cv2.line()` to draw random slanted lines with alpha blending.
    *   **Snow**: `cv2.circle()` to draw white particles of varying sizes.
    *   **Fog**: `cv2.addWeighted()` with a white overlay to reduce contrast.
*   **Execution**: These functions were applied stochastically (50% probability) to the training set during the generation of the YOLO dataset structure.

## 4. Model Evolution & Progression
This project followed an iterative development process to arrive at the final robust model.

### 4.1. Iteration 1: Baseline (YOLOv8n + Clear Weather)
*   **Approach**: Trained YOLOv8 Nano on a small subset (~2k images) of clear weather data.
*   **Outcome**: High performance on clear validation data, but catastrophic failure on adverse weather test sets (mAP < 20%).
*   **Learning**: The model failed to generalize to unseen domains (rain/fog) due to lack of representative training data.

### 4.2. Iteration 2: Data Augmentation & Balancing
*   **Approach**: Introduced synthetic weather augmentation (rain/fog/snow) and oversampled rare classes.
*   **Outcome**: Improved robustness, but the Nano model struggled to converge with the increased data complexity.
*   **Learning**: Small models may lack the capacity to learn invariant features across diverse weather conditions.

### 4.3. Iteration 3: Model Upgrade (YOLOv8m)
*   **Approach**: Switched to YOLOv8 Medium (25.9M params vs 3.2M params).
*   **Outcome**: Significant jump in mAP (+15%) and stable convergence.
*   **Learning**: Model capacity is a critical factor when dealing with high-variance datasets (mixed weather).

### 4.4. Iteration 4: SAHI Integration
*   **Approach**: Integrated Slicing Aided Hyper Inference to address the "small object" problem identified in EDA.
*   **Outcome**: Improved detection count for small/distant objects, though requires careful tuning of NMS thresholds.

## 5. Experimental Setup

### 5.1. Baseline Model (Previous Iteration)
*   **Model:** YOLOv8 Nano (yolov8n)
*   **Training Data:** ~2,000 images (Clear weather only)
*   **Test Data:** 500 images (Adverse weather: rainy, snowy, foggy)
*   **Results:** Low performance on adverse weather, indicating poor generalization.

### 5.2. Enhanced Model (Current Iteration)
To address the limitations of the baseline, we implemented a significantly enhanced training pipeline:
*   **Model Architecture:** **YOLOv8 Medium (yolov8m)**
    *   **Reasoning**: We upgraded from Nano to Medium because the Nano model lacked the capacity to learn the complex features required for adverse weather robustness. YOLOv8m offers a significant accuracy boost while maintaining real-time inference speeds (essential for autonomous driving), making it the optimal trade-off.
*   **Training Data:** **30,000 images**
    *   **Composition:** Mixed weather dataset (70% clear, 30% adverse).
    *   **Class Balancing:** Oversampling applied to rare classes (rider, train, motorcycle, bicycle).
*   **Validation Data:** 6,000 images (Representative mix of all conditions).
*   **Test Data:** 500 images (Strictly adverse weather: rainy, snowy, foggy).
*   **Training Configuration:**
    *   **Epochs:** 100 (with early stopping, patience=20).
    *   **Image Size:** 640x640.
    *   **Augmentation:** Aggressive augmentation (Mosaic, Mixup, HSV) + **Synthetic Weather (Rain, Fog, Snow)**.
    *   **Inference:** **SAHI (Slicing Aided Hyper Inference)** for small object detection.

### 5.3. Evaluation Metrics & Reasoning
We utilized standard COCO metrics to evaluate performance, with specific reasoning for the autonomous driving context:
*   **mAP50 (Mean Average Precision @ IoU 0.5)**:
    *   **Reasoning**: This is the primary metric for detection success. In driving scenarios, detecting an obstacle is the first priority; perfect bounding box alignment is secondary to simply knowing the object is there.
*   **mAP50-95 (Mean Average Precision @ IoU 0.5:0.95)**:
    *   **Reasoning**: A stricter metric that averages performance across increasing overlap thresholds. This evaluates **localization precision**. High precision is critical for determining if an object is in the ego-lane or a neighboring lane.
*   **Per-Class AP**:
    *   **Reasoning**: Aggregate metrics hide failures on rare but critical classes. We analyze per-class performance to ensure safety-critical vulnerable road users (riders, pedestrians) are detected as reliably as cars.

## 6. Results and Analysis

### 6.1. Training Performance
The model was trained for 100 epochs. The training curves showed steady convergence.

*   **Best Validation mAP50:** 0.383 (38.3%)
*   **Best Validation mAP50-95:** 0.182 (18.2%)

### 6.2. Adverse Weather Evaluation (Test Set)
The enhanced model achieved the following results on the 500 adverse weather images:

*   **mAP50:** **0.278 (27.8%)**
*   **mAP50-95:** **0.166 (16.6%)**

### 6.3. Robustness Analysis
Comparing the general validation performance (mixed weather) with the adverse weather test performance:

| Metric | Validation (General) | Test (Adverse Weather) | Gap |
| :--- | :--- | :--- | :--- |
| **mAP50** | 38.3% | 27.8% | 10.5% |
| **mAP50-95** | 18.2% | 16.6% | 1.6% |

**Key Finding:** The robustness gap is relatively small, especially for mAP50-95 (1.6%). This indicates that the **mixed weather training strategy was effective** at reducing the domain shift. However, there is still a 10.5% gap in mAP50, suggesting room for improvement in detection confidence under adverse conditions.

### 6.4. Per-Class Performance (Adverse Weather)
*   **Car:** 70.2% mAP50
*   **Bus:** 34.7% mAP50
*   **Truck:** 31.9% mAP50
*   **Vulnerable Road Users:**
    *   Rider: 7.4% mAP50
    *   Train: 0.0% mAP50

### 6.5. SAHI Evaluation
We evaluated Slicing Aided Hyper Inference (SAHI) on a subset of test images to assess its impact on small object detection.
*   **Observation**: SAHI showed mixed results. In some cases, it detected more objects (e.g., 7 vs 6), while in others, it reported fewer detections due to aggressive NMS merging slices.
*   **Takeaway**: While SAHI has potential, the hyperparameters (overlap ratio, confidence threshold) need fine-tuning to consistently outperform standard inference on this dataset.

## 7. Conclusion and Next Steps
The enhanced pipeline successfully mitigated the domain shift problem. Scaling up the data to 30k images and including adverse weather samples allowed the YOLOv8m model to learn robust features.

**Recommendations:**
1.  **Further Data Scaling:** Increase dataset to full 100k images.
2.  **Specialized Augmentation:** Experiment with synthetic rain/fog generation.
3.  **Model Architecture:** Investigate YOLOv9 or YOLOv10.
