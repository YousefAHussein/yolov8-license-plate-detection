# Real-Time License Plate Detection with YOLOv8n

Fine-tuned **YOLOv8n** object detection pipeline for single-class license plate localization, evaluated on a 1,020-image held-out test set with full precision/recall, mAP, and latency benchmarks on an NVIDIA Tesla T4.

## Benchmark Results (Tesla T4, `imgsz=640`)

| Metric | Validation | Test (1,020 images / 1,085 instances) |
| :--- | :---: | :---: |
| **Precision** | 0.9862 | **0.9913** |
| **Recall** | 0.9444 | **0.9432** |
| **F1 Score** | 0.9649 | **0.9666** |
| **mAP@50** | 0.9693 | **0.9723** |
| **mAP@50-95** | 0.6923 | **0.6954** |

### Inference Latency (Test Split, Tesla T4)
* **Preprocess:** `1.1 ms` / image
* **Inference:** `2.6 ms` / image
* **Postprocess:** `1.4 ms` / image
* **End-to-End:** **`5.1 ms` / image (~196 FPS)**

## Engineering Takeaway
While `mAP@50` reaches **97.23%** with **99.13% precision**, the gap to `mAP@50-95` (**69.54%**) highlights the real bottleneck in ANPR pipelines: finding the plate is easy, but tight bounding-box alignment at high IoU thresholds (`0.75–0.95`) matters directly for downstream OCR accuracy—especially on angled or distant plates.

## Training Configuration
* **Base Weights:** `yolov8n.pt` (COCO pretrained)
* **Dataset:** [Roboflow Universe — License Plate Recognition v11](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/11) (CC BY 4.0)
* **Hyperparameters:** `imgsz=640`, `batch=16`, `epochs=50`, `patience=10` (early stopping)
* **Environment:** PyTorch `2.11.0+cu128`, Ultralytics YOLOv8, NVIDIA Tesla T4

## Quick Start
1. Export your Roboflow API key and download the v11 dataset in YOLOv8 format into `/content/license_plate_dataset` (see Cell 3 of `YOLOV8DET.ipynb`).
2. Run `YOLOV8DET.ipynb` top-to-bottom to reproduce training, validation/test metrics, PR/F1 curves, and sample predictions.
