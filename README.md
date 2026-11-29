# E-METRIX

Computer vision pipeline for automated detection and classification of electronic waste (e-waste) printed circuit board (PCB) components using **YOLO26 Nano**.

---

## 1. Project Objective

E-METRIX aims to automate the identification and localization of electronic components on discarded PCBs to support e-waste sorting, recycling, and component recovery workflows. The V1 milestone establishes an end-to-end, reproducible object detection baseline across **45 PCB component classes** using a lightweight YOLO26 Nano model.

---

## 2. Current Computer Vision Pipeline

The V1 pipeline consists of four stages:

1. **Dataset Audit (`audit_dataset.ps1`, `audit_overlap.py`, `render_overlap.ps1`)**
   - Read-only inspection of the source Roboflow export (`resources/eWaste PCBs Classification.v1i.yolo26.zip`).
   - Verified image readability (275/275 JPGs at `512x512`), class coverage, split integrity, and mixed-annotation overlaps (boxes vs. polygons).
2. **Dataset Conversion & Validation (`src/convert_yolo_detection.py`)**
   - Converts mixed box + polygon segmentation annotations into a unified, axis-aligned YOLO detection dataset under `data/derived/detection_v1/` without modifying the source archive.
   - Validates bounding box bounds, class IDs (`0..44`), split counts, and byte-for-byte image integrity (`conversion_report.json`).
3. **Environment & Dataset Verification (`src/check-gpu.py`, `src/check_dataset.py`, `yolo_check.py`)**
   - Confirms PyTorch/CUDA GPU availability, Ultralytics installation, and `data.yaml` path/class consistency.
4. **Model Training & Inference (`src/train_yolo26n_v1.py`, `models/yolo26n_v1/best.pt`)**
   - Trains `yolo26n.pt` on `detection_v1` (`imgsz=512`, `epochs=100`, `batch=1`, `patience=25`, `amp=False`).
   - Exports evaluation plots, metrics (`reports/v1/`), experiment configs (`experiments/`), and the best checkpoint (`models/yolo26n_v1/best.pt`).

---

## 3. Dataset V1 Details

- **Source**: Roboflow e-Waste PCBs Classification (`eWaste PCBs Classification.v1i.yolo26.zip`)
- **Derived Dataset**: `data/derived/detection_v1/` (excluded from Git; see `reports/v1/audit/conversion_report.json` and `experiments/yolo26n_detection_v1/data.yaml`)
- **Total Images**: 275 (`512x512` JPG)
  - `train`: 243 images (7,842 existing boxes + 2,388 converted polygons = 10,230 annotations)
  - `valid`: 22 images (619 existing boxes + 239 converted polygons = 858 annotations; 1 empty label file preserved)
  - `test`: 10 images (446 existing boxes + 48 converted polygons = 494 annotations)
- **Total Annotations**: 11,582 bounding boxes across **45 classes** (`0..44`)
- **Classes (45)**:
  `ATX Port`, `Air Core Inductor`, `Aluminium Capacitor`, `Bobbin inductor`, `Buzzer`, `CMOS Battery`, `CPU Slot`, `Ceramic capacitor`, `Chip Inductor`, `Clock Oscillator`, `Connector`, `Contact Pads`, `DIP Switch`, `Diode`, `Electrolytic Capacitor`, `Expansion Port`, `Fan`, `Ferrite Core Inductor`, `Fuse`, `Heat Sink`, `High frequency transformer`, `High power transformers`, `IC`, `ISA Slot`, `LAN Port`, `LED`, `MELF Resistors`, `MOSFET`, `Pin Header`, `Polymer Capacitor`, `Potentiometer`, `RAM Slot`, `RCA Connector`, `RCA port`, `Relay`, `Resistor`, `SIMM Slot`, `Tantalum Capacitor`, `Toroidal inductor`, `Transformer`, `Transistor`, `USB port`, `VGA Port`, `VGA connector`, `Zener Diode`

---

## 4. YOLO26 Nano Architecture & V1 Results

- **Base Model**: `yolo26n.pt` (Ultralytics YOLO26 Nano — compact single-stage object detector optimized for fast inference and low-VRAM environments)
- **Training Configuration** (`experiments/yolo26n_detection_v1/args.yaml`):
  - `imgsz`: 512
  - `epochs`: 100 (`patience`: 25)
  - `batch`: 1
  - `amp`: False
  - `optimizer`: auto (`lr0`: 0.01, `lrf`: 0.01, `momentum`: 0.937, `weight_decay`: 0.0005)
- **Preserved Checkpoint**: `models/yolo26n_v1/best.pt` (~5.24 MB / 5,489,477 bytes)
- **Validation Metrics** (`reports/v1/results.csv`):
  - **Best Epoch (Epoch 79 by mAP@50)**:
    - Precision: `0.61421`
    - Recall: `0.15749`
    - mAP@50: `0.16704`
    - mAP@50-95: `0.09811`
  - **Final Epoch (Epoch 100)**:
    - Precision: `0.56535`
    - Recall: `0.16234`
    - mAP@50: `0.14152`
    - mAP@50-95: `0.08839`

---

## 5. Repository Structure

```text
cv-ml/
├── experiments/                  # Saved training & dataset configurations (args.yaml, data.yaml)
├── models/
│   └── yolo26n_v1/
│       └── best.pt               # Preserved E-METRIX V1 YOLO26 Nano checkpoint (~5.24 MB)
├── reports/
│   └── v1/
│       ├── audit/                # Dataset audit, overlap analysis, and conversion reports
│       ├── plots/                # PR/F1/P/R curves, confusion matrices, validation batches
│       └── results.csv           # Epoch-by-epoch training and validation metrics
├── src/                          # Dataset conversion, verification, and training scripts
├── audit/                        # Audit CSVs and reports (visual samples excluded via .gitignore)
├── audit_dataset.ps1             # PowerShell dataset audit runner
├── audit_overlap.py              # Mixed box/polygon overlap analyzer
├── render_overlap.ps1            # Overlap visualization helper
├── yolo_check.py                 # Ultralytics & YOLO26 Nano sanity check
├── .gitignore
└── README.md
```

---

## 6. Training and Inference Instructions

### Prerequisites
- Python 3.10+ with PyTorch (CUDA-enabled GPU recommended) and `ultralytics` installed.
- Place the source dataset ZIP at `resources/eWaste PCBs Classification.v1i.yolo26.zip`.

### Step 1: Verify Environment
```bash
python src/check-gpu.py
python yolo_check.py
```

### Step 2: Prepare Derived Detection Dataset
```bash
python src/convert_yolo_detection.py
python src/check_dataset.py
```

### Step 3: Train Model
```bash
python src/train_yolo26n_v1.py
```

### Step 4: Run Inference with Preserved V1 Weights
```python
from ultralytics import YOLO

model = YOLO("models/yolo26n_v1/best.pt")
results = model.predict(
    source="data/derived/detection_v1/test/images",
    conf=0.25,
    save=True,
    save_txt=True,
    save_conf=True,
)
```

---

## 7. Current Limitations

- **Small Dataset & Splits**: Only 275 total images (22 validation, 10 test), which limits generalization and makes validation/test metrics noisy.
- **Severe Class Imbalance**: Several classes have minimal representation (e.g., `Fan`: 3 images / 3 annotations; `High power transformers`: 3 images / 6 annotations; `Contact Pads`: 3 images / 6 annotations; `LED`: 6 images / 6 annotations; `MELF Resistors`: 6 images / 372 annotations; `Relay`: 8 images / 74 annotations).
- **Low Recall & Moderate mAP**: Best validation mAP@50 is `0.16704` with recall `0.15749`, indicating many missed detections in dense PCB scenes.
- **Polygon-to-Box Conversion Noise**: 2,675 polygon annotations were converted to axis-aligned enclosing rectangles, which can include background or overlap adjacent components.
- **Unresolved Duplicate Candidates**: Three high-IoU `MOSFET` box/polygon pairs in `train/` were preserved for manual review (`reports/v1/audit/conversion_report.json`).
- **Batch Size 1 & No AMP**: Trained with `batch=1` and `amp=False` for conservative VRAM usage, which can affect batch normalization stability and training speed.
