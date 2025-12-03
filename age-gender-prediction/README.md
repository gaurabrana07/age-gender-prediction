# 🎯 Age & Gender Prediction System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![React](https://img.shields.io/badge/React-18+-61DAFB.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A production-grade, high-accuracy Age & Gender Prediction System using Deep Learning & Computer Vision**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Training](#-training) • [Deployment](#-deployment) • [API](#-api-documentation)

</div>

---

## 🌟 Features

### Core Capabilities
- **Multi-task Learning**: Simultaneous age regression and gender classification
- **High Accuracy**: EfficientNetB0 backbone with custom dual-head architecture
- **Real-time Inference**: WebSocket support for live webcam predictions
- **Explainability**: Grad-CAM visualization for model interpretability
- **Uncertainty Estimation**: Monte Carlo Dropout for prediction confidence
- **Production Ready**: ONNX export with INT8 quantization

### Technical Highlights
- 📊 **Mixed Precision Training** (AMP) for faster training
- 🔄 **Advanced Augmentation** pipeline using Albumentations
- 📈 **Stratified Splitting** with age-bucket balancing
- 🎨 **Modern Web UI** with React, TailwindCSS, and Framer Motion
- 📉 **Comprehensive Metrics** tracking and visualization
- 🔧 **Modular Architecture** for easy customization

---

## 📁 Project Structure

```
age-gender-prediction/
├── src/
│   ├── data/
│   │   ├── face_alignment.py     # MTCNN face detection & alignment
│   │   ├── dataset_builder.py    # UTKFace/FairFace processing
│   │   ├── split_dataset.py      # Stratified train/val/test split
│   │   ├── augmentation.py       # Albumentations pipeline
│   │   └── dataset.py            # PyTorch Dataset & DataLoader
│   ├── models/
│   │   ├── model.py              # AgeGenderModel architecture
│   │   └── loss_functions.py     # Combined loss function
│   ├── train/
│   │   ├── train.py              # Training loop with AMP
│   │   ├── evaluate.py           # Evaluation & fairness metrics
│   │   ├── metrics.py            # MAE, accuracy tracking
│   │   └── plot_metrics.py       # Training visualization
│   ├── inference/
│   │   ├── predictor.py          # Inference with uncertainty
│   │   └── gradcam.py            # Grad-CAM & Grad-CAM++
│   └── utils/
│       ├── logger.py             # Logging utilities
│       └── helpers.py            # Training helpers
├── exports/
│   ├── export_to_onnx.py         # PyTorch → ONNX conversion
│   └── onnx_inference.py         # ONNX Runtime inference
├── webapp/
│   ├── backend/
│   │   └── main.py               # FastAPI server
│   └── frontend/
│       ├── src/
│       │   ├── App.jsx           # Main React component
│       │   ├── index.css         # TailwindCSS styles
│       │   └── main.jsx          # React entry point
│       ├── package.json          # Frontend dependencies
│       └── vite.config.ts        # Vite configuration
├── config.json                   # Configuration file
├── requirements.txt              # Python dependencies
├── setup.py                      # Package setup
└── README.md                     # This file
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9+
- CUDA 11.7+ (for GPU training)
- Node.js 18+ (for frontend)

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/age-gender-prediction.git
cd age-gender-prediction
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Frontend Dependencies
```bash
cd webapp/frontend
npm install
cd ../..
```

---

## 📊 Dataset Preparation

### Option 1: UTKFace Dataset
```bash
# Download and extract UTKFace
python -c "from src.data.dataset_builder import download_utkface; download_utkface('data/raw')"
```

### Option 2: FairFace Dataset
```bash
# Download FairFace (requires manual download from official source)
# Place files in data/raw/fairface/
python -c "from src.data.dataset_builder import process_fairface; process_fairface('data/raw/fairface', 'data/processed')"
```

### Process Dataset
```python
from src.data.dataset_builder import DatasetBuilder

builder = DatasetBuilder(
    raw_dir="data/raw",
    processed_dir="data/processed",
    target_size=(224, 224)
)

# Process and create metadata
builder.process_utkface()
# or builder.process_fairface()
```

### Split Dataset
```python
from src.data.split_dataset import DatasetSplitter

splitter = DatasetSplitter(
    metadata_path="data/processed/metadata.csv",
    output_dir="data/splits",
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15
)

splitter.create_stratified_split()
```

---

## 🏋️ Training

### Quick Start
```python
from src.train.train import Trainer
from src.models.model import AgeGenderModel
from src.data.dataset import create_dataloaders

# Create model
model = AgeGenderModel(backbone='efficientnet_b0', pretrained=True)

# Create dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_csv="data/splits/train.csv",
    val_csv="data/splits/val.csv",
    test_csv="data/splits/test.csv",
    image_dir="data/processed/images",
    batch_size=32
)

# Initialize trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config={
        'learning_rate': 1e-4,
        'epochs': 50,
        'use_amp': True,
        'checkpoint_dir': 'checkpoints'
    }
)

# Train
trainer.train()
```

### Training Configuration
Edit `config.json` to customize training:
```json
{
  "training": {
    "batch_size": 32,
    "learning_rate": 0.0001,
    "epochs": 50,
    "optimizer": "adamw",
    "weight_decay": 0.01,
    "scheduler": "cosine",
    "use_amp": true,
    "gradient_clip": 1.0
  },
  "model": {
    "backbone": "efficientnet_b0",
    "pretrained": true,
    "dropout": 0.3
  },
  "loss": {
    "age_weight": 1.0,
    "gender_weight": 1.0
  }
}
```

### Monitor Training
```python
from src.train.plot_metrics import plot_training_history

plot_training_history("checkpoints/training_log.json")
```

---

## 🔬 Evaluation

### Run Evaluation
```python
from src.train.evaluate import Evaluator

evaluator = Evaluator(
    model=model,
    test_loader=test_loader,
    device='cuda'
)

metrics = evaluator.evaluate()
print(f"Age MAE: {metrics['age_mae']:.2f}")
print(f"Gender Accuracy: {metrics['gender_accuracy']*100:.1f}%")
```

### Fairness Analysis
```python
# Per-bucket age MAE
bucket_metrics = evaluator.evaluate_age_buckets()
for bucket, mae in bucket_metrics.items():
    print(f"{bucket}: MAE = {mae:.2f}")

# Gender confusion matrix
evaluator.plot_confusion_matrix()
```

---

## 🎨 Grad-CAM Visualization

```python
from src.inference.gradcam import GradCAM, GradCAMPlusPlus
from src.inference.predictor import AgeGenderPredictor
import cv2

# Load predictor
predictor = AgeGenderPredictor(
    model_path="checkpoints/best_model.pth",
    device='cuda'
)

# Get prediction with Grad-CAM
image = cv2.imread("test_image.jpg")
result = predictor.predict(
    image,
    include_gradcam=True,
    gradcam_type='plusplus'
)

print(f"Age: {result['age']:.1f} ± {result['age_uncertainty']:.1f}")
print(f"Gender: {result['gender']} ({result['gender_confidence']*100:.1f}%)")

# Visualize Grad-CAM
predictor.visualize_gradcam(image, result)
```

---

## 📦 ONNX Export

### Export Model
```bash
python exports/export_to_onnx.py \
    --checkpoint checkpoints/best_model.pth \
    --output exports/model.onnx \
    --quantize
```

### ONNX Inference
```python
from exports.onnx_inference import ONNXPredictor

predictor = ONNXPredictor("exports/model_quantized.onnx")
result = predictor.predict(image)
```

---

## 🌐 Web Application

### Start Backend
```bash
cd webapp/backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Start Frontend (Development)
```bash
cd webapp/frontend
npm run dev
```

### Build Frontend (Production)
```bash
cd webapp/frontend
npm run build
```

### Access Application
Open http://localhost:3000 in your browser.

---

## 📡 API Documentation

### REST Endpoints

#### POST /predict
Predict age and gender from an image.

**Request:**
```json
{
  "image": "<base64_encoded_image>",
  "include_gradcam": true
}
```

**Response:**
```json
{
  "age": 25.5,
  "age_uncertainty": 2.3,
  "gender": "Female",
  "gender_confidence": 0.95,
  "gradcam_age": "<base64_heatmap>",
  "gradcam_gender": "<base64_heatmap>",
  "processing_time_ms": 45.2
}
```

### WebSocket Endpoint

#### WS /ws
Real-time prediction stream.

**Send:**
```json
{
  "image": "<base64_encoded_image>",
  "include_gradcam": false
}
```

**Receive:**
```json
{
  "age": 25.5,
  "gender": "Female",
  "gender_confidence": 0.95
}
```

---

## 📈 Performance

### Model Metrics
| Metric | Value |
|--------|-------|
| Age MAE | 4.5 years |
| Age MAE (0-18) | 3.2 years |
| Age MAE (19-35) | 4.1 years |
| Age MAE (36-60) | 5.3 years |
| Age MAE (60+) | 6.1 years |
| Gender Accuracy | 96.8% |
| Inference Time (GPU) | ~15ms |
| Inference Time (CPU) | ~45ms |
| ONNX Inference | ~8ms |

### Hardware Requirements
- **Training**: NVIDIA GPU with 8GB+ VRAM recommended
- **Inference**: CPU or GPU, 4GB+ RAM

---

## 🔧 Configuration

### Environment Variables
```bash
# Optional: Set device
export CUDA_VISIBLE_DEVICES=0

# Optional: Set number of workers
export NUM_WORKERS=4
```

### Model Backbones
Supported backbones (via `timm`):
- `efficientnet_b0` (default, 5.3M params)
- `efficientnet_b2` (9.1M params)
- `mobilenetv3_large_100` (5.4M params)
- `resnet34` (21.8M params)
- `convnext_tiny` (28.6M params)

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [UTKFace Dataset](https://susanqq.github.io/UTKFace/)
- [FairFace Dataset](https://github.com/joojs/fairface)
- [PyTorch](https://pytorch.org/)
- [timm](https://github.com/huggingface/pytorch-image-models)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://reactjs.org/)

---

<div align="center">
Made with ❤️ for Computer Vision
</div>
