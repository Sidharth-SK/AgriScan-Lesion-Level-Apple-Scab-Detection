# 🍎 AgriScan — Lesion-Level Apple Scab Detection

> Automated detection and severity estimation of Apple Scab (*Venturia inaequalis*) at the individual lesion level using YOLOv8 object detection.

---

## Overview

Apple Scab is one of the most economically damaging fungal diseases affecting apple crops worldwide, causing significant yield loss when left unmanaged. Traditional diagnosis relies on manual scouting by agronomists — a process that is time-consuming, inconsistent, and not scalable.

**AgriScan** addresses this by applying deep learning-based object detection to localize individual scab lesions on apple leaves and quantify disease severity — going beyond simple leaf-level classification to provide actionable, lesion-level insight.

---

## Key Features

- 🔍 **Lesion-level detection** — YOLOv8 identifies and draws bounding boxes around individual scab lesions on apple leaf images
- 📊 **Severity scoring** — Estimates disease severity based on lesion count and spatial distribution across the leaf
- 🧪 **End-to-end notebook pipeline** — From raw image preprocessing to model training, inference, and evaluation, all in Jupyter
- 🌿 **Domain-specific dataset** — Trained on the ICAR-CITH Apple Leaf Disease Dataset from Mendeley Data, comprising real field-collected images

---

## Dataset

| Property | Details |
|---|---|
| **Source** | [Mendeley Data — Apple Leaf Disease Dataset](https://data.mendeley.com) |
| **Maintained by** | ICAR-CITH (Indian Council of Agricultural Research – Central Institute of Temperate Horticulture) |
| **Format** | Raw image files (.jpg / .png) |
| **Disease focus** | Apple Scab (*Venturia inaequalis*) |
| **Annotation** | Bounding box annotations for scab lesion regions |

> The dataset contains real-world apple leaf images collected under field conditions, making it significantly more challenging and representative than controlled lab datasets like PlantVillage.

---

## Model Architecture

This project uses **YOLOv8** (You Only Look Once, version 8) by Ultralytics — a state-of-the-art single-stage object detector well-suited for real-time lesion localization tasks.

**Why YOLOv8?**
- Single-pass inference makes it fast enough for potential field deployment
- Strong performance on small object detection (individual lesions can be small relative to the full leaf)
- Native support for custom training on domain-specific datasets
- Compact model size relative to two-stage detectors like Faster R-CNN

---

## Project Structure

```
AgriScan-Lesion-Level-Apple-Scab-Detection/
│
├── data/
│   ├── images/              # Raw apple leaf images
│   └── labels/              # YOLO-format bounding box annotations (.txt)
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb   # Dataset prep, augmentation, train/val split
│   ├── 02_model_training.ipynb       # YOLOv8 fine-tuning on scab dataset
│   ├── 03_inference_severity.ipynb   # Detection + severity score computation
│   └── 04_evaluation.ipynb           # mAP, precision, recall, confusion matrix
│
├── runs/                    # YOLOv8 training outputs (weights, plots)
│   └── detect/
│       └── train/
│           ├── weights/
│           │   ├── best.pt
│           │   └── last.pt
│           └── results.png
│
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- CUDA-enabled GPU (recommended for training; CPU works for inference)

### Installation

```bash
# Clone the repository
git clone https://github.com/Sidharth-SK/AgriScan-Lesion-Level-Apple-Scab-Detection.git
cd AgriScan-Lesion-Level-Apple-Scab-Detection

# Install dependencies
pip install -r requirements.txt
```

**Core dependencies:**
```
ultralytics      # YOLOv8
opencv-python
torch
torchvision
matplotlib
numpy
jupyter
```

### Dataset Setup

1. Download the Apple Leaf Disease Dataset from [Mendeley Data](https://data.mendeley.com) (ICAR-CITH)
2. Place raw images under `data/images/`
3. Run `notebooks/01_data_preprocessing.ipynb` to generate YOLO-format annotations and perform the train/val split

---

## Usage

### Training

Open and run `notebooks/02_model_training.ipynb`. Key configurable parameters:

```python
model = YOLO("yolov8n.pt")   # Start from pretrained YOLOv8 nano weights

model.train(
    data="data/dataset.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    project="runs/detect",
    name="train"
)
```

### Inference & Severity Estimation

Run `notebooks/03_inference_severity.ipynb` on any apple leaf image:

```python
model = YOLO("runs/detect/train/weights/best.pt")
results = model.predict(source="path/to/leaf_image.jpg", conf=0.25)

# Severity score = f(lesion_count, total_lesion_area / leaf_area)
```

The notebook will output:
- Annotated image with bounding boxes drawn around each detected lesion
- A severity score (e.g., Low / Moderate / Severe) based on lesion density

---

## Results

| Metric | Value |
|---|---|
| mAP@0.5 | — |
| Precision | — |
| Recall | — |
| Inference speed | — |

> *Fill in metrics from your `runs/detect/train/results.png` after training.*

---

## Severity Scoring Logic

Severity is computed in the inference notebook as a function of:

1. **Lesion count** — total number of bounding boxes detected on the leaf
2. **Lesion coverage** — estimated ratio of lesion area to total leaf area

| Severity Level | Criteria |
|---|---|
| Healthy | 0 lesions detected |
| Low | 1–3 lesions, coverage < 10% |
| Moderate | 4–10 lesions, coverage 10–30% |
| Severe | > 10 lesions or coverage > 30% |

---

## Limitations

- Model performance is tied to the quality and diversity of the ICAR-CITH dataset; generalization to other regions/cultivars may require fine-tuning
- Severity scoring thresholds are heuristic and should be validated against agronomist assessments
- No real-time mobile or web interface in the current version — inference runs through Jupyter notebooks

---

## Future Work

- [ ] Build a lightweight web interface (Streamlit / Flask) for farmer-facing deployment
- [ ] Extend detection to other apple diseases (Black Rot, Cedar Apple Rust)
- [ ] Mobile-optimized model export (YOLOv8 → ONNX / TFLite)
- [ ] Validate severity thresholds with domain experts from ICAR-CITH

---

## References

- Redmon et al., *YOLOv8 by Ultralytics* — [ultralytics.com](https://ultralytics.com)
- ICAR-CITH Apple Leaf Disease Dataset — [Mendeley Data](https://data.mendeley.com)
- Venturia inaequalis disease biology — FAO Agricultural Guidelines

---

## Author

**Sidharth S K**
B.Tech Final Year | Data & AI Track
[GitHub](https://github.com/Sidharth-SK)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
