# Helmet Detection using YOLOv8

An end-to-end computer vision pipeline developed using **YOLOv8** and **OpenCV** to detect motorcyclists and classify helmet compliance (with helmet vs. without helmet) in images and video streams.

---

## 📌 Features

- **Data Annotation Conversion**: Converts raw PASCAL VOC annotations into normalized YOLO format.
- **Automated Dataset Splitting**: Splits dataset into stratified train, validation, and test sets.
- **Model Fine-Tuning**: Fine-tunes a pretrained `YOLOv8n` lightweight architecture on custom motorcycle helmet imagery.
- **Inference & Visualization**: Full inference script generating bounding boxes, class labels, and confidence metrics.
- **Performance Evaluation**: Evaluates precision, recall, mAP@0.5, and mAP@0.5:0.95 with false positive/negative analysis.

---

## 🛠️ Project Structure

```text
├── dataset/             # Organized YOLO dataset (train/val/test) [Ignored in Git]
├── raw_dataset/         # Raw images and PASCAL VOC XML annotations [Ignored in Git]
├── runs/                # Local training runs, plots, and weights [Ignored in Git]
├── prepare_dataset.py   # VOC-to-YOLO converter and dataset splitter
├── train_yolo.py        # Model training and fine-tuning script
├── predict_yolo.py      # Inference and visualization script
├── yolov8n.pt           # Pretrained base weights
├── .gitignore           # Excludes large files and training runs
└── README.md            # Project documentation
```

---

## 🚀 Setup & Usage

### 1. Prerequisites

Install the required dependencies:

```bash
pip install ultralytics opencv-python numpy
```

### 2. Prepare the Dataset

Place your raw images and annotations inside `raw_dataset/`, then convert and split them:

```bash
python prepare_dataset.py
```

### 3. Train the Model

Fine-tune the YOLOv8 model on the prepared dataset:

```bash
python train_yolo.py
```

### 4. Run Inference

Run predictions on test images or video frames:

```bash
python predict_yolo.py
```
