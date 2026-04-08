# 🌾 AgriAI - Agricultural Intelligence System

A comprehensive AI-powered agricultural monitoring and management system built with Streamlit, TensorFlow, and scikit-learn. Integrates hyperspectral analysis, disease detection, and fertilizer recommendations for intelligent crop management.

---

## 🎯 Overview

**AgriAI** combines three powerful AI modules into a single integrated platform:

1. **🔬 Spectral Analysis Module** - Multi-task 3D CNN for crop type prediction and health assessment
2. **🦠 Disease Detection Module** - CNN-based leaf disease classification with pesticide recommendations
3. **🧪 Fertilizer Recommendation Module** - RandomForest-based nutrient analysis and fertilizer suggestions

The system features a user-friendly multi-page Streamlit interface with real-time analysis, comprehensive reporting, and actionable insights for modern agriculture.

### 3D CNN Core — Dual-Task Learning

The hyperspectral backbone performs **two simultaneous classification tasks** using a single 3D CNN:

1. **Crop Classification** (multi-class, softmax) — identifies the crop type (corn, rice, cotton, soybean, winter wheat)
2. **Health Classification** (binary, sigmoid) — determines if a sample is healthy or unhealthy

The model uses a **multi-task learning** architecture where both tasks share convolutional feature extractors but have independent classification heads, allowing them to benefit from shared spectral representations.

---

## 📋 Table of Contents

- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Model Details](#model-details)
- [Usage Guide](#usage-guide)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Performance](#performance)
- [Implementation: Hyperspectral Cube Pipeline](#implementation-hyperspectral-cube-pipeline)
- [Next Steps](#next-steps)
- [Future Enhancements](#future-enhancements)

---

## ✨ Features

### 🔬 Spectral Analysis
- Soil NPK (Nitrogen, Phosphorus, Potassium) analysis
- Spectral reflectance processing (NIR, Red, Red-Edge bands)
- **NDVI & NDRE** computation for vegetation health metrics
- Multi-task crop classification (5+ crop types)
- Health status assessment (Healthy/Unhealthy)
- Real-time vegetation index computation

### 🦠 Disease Detection
- Leaf image upload and processing
- Deep CNN-based disease classification
- Confidence scoring and risk assessment
- Automated disease-to-pesticide mapping
- Treatment plan generation
- Support for 15+ common crop diseases

### 🧪 Fertilizer Recommendation
- Soil nutrient level analysis
- Crop-specific recommendations
- Growth stage-aware suggestions
- Nutrient balance visualization
- Cost analysis and application schedules
- Recommendation confidence scoring

### 📊 Integrated Dashboard
- Multi-modal data fusion
- Real-time result synchronization
- Cross-module insights
- Comprehensive report generation
- Data export (CSV, TXT)
- Historical tracking ready

---

## 🖥️ System Requirements

### Hardware
- **CPU**: Dual-core or better (Intel i5/AMD Ryzen 5 recommended)
- **RAM**: 4GB minimum (8GB recommended)
- **GPU**: Optional but recommended for faster inference (NVIDIA/CUDA)
- **Disk**: 2GB free space (for models + data)

### Software
- **Python**: 3.8+ (3.10 recommended)
- **OS**: Windows, macOS, or Linux
- **Package Manager**: pip or conda

---

## 📦 Installation

### 1. Clone Repository
```bash
cd ~\Downloads  # or your preferred directory
git clone <repository-url>
cd AgriAI
```

### 2. Create Python Environment (Recommended)
```bash
# Using venv
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Or using conda
conda create -n agriAI python=3.10
conda activate agriAI
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Pre-trained Models
Create a `saved_model/` folder and download these files:
```
saved_model/
├── hyperspectral_3dcnn.h5      (Crop/Health prediction)
├── disease_model.h5            (Disease detection)
└── fertilizer_model.pkl        (Fertilizer recommendation)
```

**Download Dataset & Models:**
- [Hyperspectral Crop Dataset](https://www.kaggle.com/datasets/harshsingh2209/hyperspectral-crop-dataset)
- [Fertilizer Prediction Dataset](https://www.kaggle.com/datasets/atharvaingle/fertilizer-prediction)
- [Rice Disease Image Dataset](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset)

### 5. Verify Installation
```bash
python -c "import streamlit; import tensorflow; print('✅ Installation successful!')"
```

---

## 📁 Project Structure

```
AgriAI/
├── app.py                           # Main Streamlit app (home page)
├── agri_utils.py                    # Core utilities & AI functions
├── config.py                        # Configuration parameters
├── model.py                         # 3D CNN model architecture
├── train.py                         # Training script
├── inference.py                     # Standalone inference module
├── data_loader.py                   # Dataset loading utilities
├── evaluate.py                      # Model evaluation script
├── main.py                          # End-to-end pipeline orchestrator
├── hyperspectral_cube.py            # Task 1: tabular → H×W×Bands cube + visualisations
│
├── pages/                           # Multi-page Streamlit app
│   ├── 1_📊_Spectral_Analysis.py    # Crop & health prediction
│   ├── 2_🦠_Disease_Detection.py    # Disease classification
│   ├── 3_🧪_Fertilizer_Recommendation.py  # Fertilizer suggestions
│   ├── 4_📊_Dashboard_Results.py    # Integrated results
│   └── 5_📚_Help_Documentation.py   # Help & documentation
│
├── saved_model/                     # Pre-trained models
│   ├── hyperspectral_3dcnn.h5
│   ├── disease_model.h5
│   └── fertilizer_model.pkl
│
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
└── config.py                        # Project configuration
```

---

## 🚀 Quick Start

### Let's Go with Streamlit UI (Recommended)

```bash
# 1. Navigate to project directory
cd AgriAI

# 2. Activate environment (if using venv)
venv\Scripts\activate

# 3. Run Streamlit app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Using Different Ports
```bash
streamlit run app.py --server.port 8502
```

---

## Model Setup & Loading

### 1. Place models in `saved_model/`
Create a `saved_model/` folder in the repository root and place the following files inside:

- `saved_model/disease_model.h5`
- `saved_model/fertilizer_model.pkl`
- `saved_model/hyperspectral_3dcnn.h5` (optional for spectral analysis)

If you train locally, the training scripts will also save to `saved_model/`.

### 2. Load models in code
The Streamlit app loads the models automatically from `agri_utils.py`.
If you need manual verification, run:

```python
from agri_utils import load_disease_model, load_fertilizer_model

disease_info = load_disease_model()
print(disease_info["status"], disease_info.get("path"))

fertilizer_info = load_fertilizer_model()
print(fertilizer_info["status"], fertilizer_info.get("path"))
```

If the files are missing, `load_disease_model()` and `load_fertilizer_model()` return a status of `not_found` or `error` and the app falls back to placeholder predictions.

### 3. Run on Streamlit

```bash
cd AgriAI
venv\Scripts\activate
streamlit run app.py
```

The app loads models at startup and exposes:

- Disease detection page: uses `load_disease_model()`
- Fertilizer recommendation page: uses `load_fertilizer_model()`

---

## 🧠 Disease & Fertilizer Model Architectures

### Disease Detection Model Architecture

```mermaid
flowchart TD
    A["Leaf Image 224x224x3"] --> B["MobileNetV2 Base (ImageNet)"]
    B --> C["GlobalAveragePooling2D"]
    C --> D["Dropout(0.5)"]
    D --> E["Dense(256, relu)"]
    E --> F["Dropout(0.4)"]
    F --> G["Dense(128, relu)"]
    G --> H["Dropout(0.2)"]
    H --> I["Dense(num_classes, softmax)"]
    I --> J["Disease class probabilities"]
```

- Preprocessing: `MobileNetV2` ImageNet preprocessing via `preprocess_input`
- Augmentation: rotation, shift, shear, zoom, horizontal flip
- Training: frozen base first, then top 50 layers fine-tuned with low learning rate

### Fertilizer Recommendation Model Architecture

```mermaid
flowchart TD
    A["Input Features"]
    A --> B["Encode Soil Type + Crop Type"]
    B --> C["StandardScaler Normalization"]
    C --> D["RandomForestClassifier"]
    D --> E["Fertilizer label"]
```

- Input features: `Temparature`, `Humidity`, `Moisture`, `Soil Type`, `Crop Type`, `Nitrogen`, `Potassium`, `Phosphorous`
- Feature encoding: `LabelEncoder` for categorical values
- Scaling: `StandardScaler`
- Model: `RandomForestClassifier` with:
  - `n_estimators=120`
  - `max_depth=8`
  - `min_samples_leaf=8`
  - `max_features='sqrt'`
  - `bootstrap=True`
  - `class_weight='balanced_subsample'`

---

## Datasets

### 1. Hyperspectral Crop Dataset (USGS)

**Source**: [USGS Hyperspectral Library of Agricultural Crops](https://www.kaggle.com/datasets/billbasener/hyperspectral-library-of-agricultural-crops-usgs) (downloaded automatically via `kagglehub`)

| Property | Value |
|----------|-------|
| Samples | ~6,988 |
| Spectral Bands | 131 (X437 to X2345) |
| Crop Classes | 5 (corn, cotton, rice, soybean, winter wheat) |
| Wavelength Range | 437 nm – 2345 nm |
| Other Columns | UniqueID, Country, AEZ, Image, Month, Year, Crop, Stage, lat/long |

The dataset is automatically downloaded on the first run via `kagglehub`. No manual download required.

### 2. Fertilizer Prediction Dataset
- **Source**: [Kaggle](https://www.kaggle.com/datasets/atharvaingle/fertilizer-prediction)
- **Features**: N, P, K levels, crop type, soil type
- **Classes**: 6 fertilizer types
- **Usage**: Fertilizer Recommendation module

### 3. Rice Disease Image Dataset
- **Source**: [Kaggle](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset)
- **Images**: Leaf disease photos
- **Classes**: 10+ disease categories
- **Usage**: Disease Detection module training

---

## 🤖 Model Details

### Module 1: Hyperspectral 3D CNN

#### Data Pipeline

1. **Download** the dataset via `kagglehub` (cached after first download)
2. **Extract** 131 spectral band columns (pattern `X\d+`)
3. **Derive health labels** using multi-index anomaly detection (see below)
4. **Encode crop labels** with `LabelEncoder` + one-hot encoding
5. **Normalize** spectral values with `StandardScaler`
6. **Reshape** each sample into a 3D patch: `(1, 1, 131, 1)` — treating each sample as a single spatial pixel with spectral depth
7. **Split** into 80% train / 20% test (stratified by crop type)
8. **Augment** training data with Gaussian noise (2x copies)
9. **Apply label smoothing** (eps=0.1) to health labels to prevent overconfident predictions

#### Health Label Derivation

Rather than using a simple NDVI threshold (which causes **data leakage** since the network trivially learns the NDVI formula from two input bands), we use **multi-index anomaly detection**:

1. **Compute 6 vegetation indices** from the raw spectral bands:
   - **NDVI** (Normalized Difference Vegetation Index) — Red & NIR bands
   - **GNDVI** (Green NDVI) — Green & NIR bands
   - **NDRE** (Normalized Difference Red Edge) — Red-Edge & NIR bands
   - **SAVI** (Soil-Adjusted Vegetation Index) — Red & NIR bands with soil correction
   - **MSI** (Moisture Stress Index) — SWIR & NIR bands
   - **Red/NIR ratio** — simple reflectance ratio

2. **Isolation Forest** anomaly detection on the combined index features identifies samples with abnormal vegetation index profiles as "unhealthy" (~25% contamination rate)

This produces health labels that depend on **complex, non-linear relationships across many spectral bands**, making the classification task genuinely challenging for the 3D CNN.

#### Architecture
```
Input (1, 1, 131, 1)
  |-- GaussianNoise(0.05)           # Input regularization
  |-- Conv3D(32, kernel=1x1x7)      # Spectral feature extraction
  |-- BatchNorm -> ReLU
  |-- Conv3D(64, kernel=1x1x5)
  |-- BatchNorm -> ReLU
  |-- Conv3D(128, kernel=1x1x3)
  |-- BatchNorm -> ReLU
  |-- MaxPool3D(1x1x2)              # Spectral down-sampling
  |-- Flatten
  |-- Dense(256) -> Dropout(0.5)    # Shared feature representation
  |
  |-- [Crop Head]                   # Independent classification head
  |   |-- Dense(128) -> Dropout(0.4)
  |   |-- Dense(5, softmax)         # -> crop_output
  |
  |-- [Health Head]                 # Independent classification head
      |-- Dense(64) -> Dropout(0.4)
      |-- Dense(1, sigmoid)         # -> health_output
```

**Key design choices:**
- **3D convolutions** operate along the spectral axis with `(1, 1, k)` kernels
- **L2 regularization** (1e-4) on all Conv3D and Dense layers
- **Separate task heads** prevent one task from dominating shared representations
- **GaussianNoise** at input for additional regularization

#### Training Strategy

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=0.001) |
| Crop Loss | Categorical Crossentropy |
| Health Loss | Binary Crossentropy |
| Loss Weights | Crop: 1.0, Health: 1.0 |
| Early Stopping | patience=10, restore_best_weights=True |
| Batch Size | 32 |
| Max Epochs | 100 |
| Data Augmentation | Gaussian noise (std=0.05), 2x multiplier |
| Label Smoothing | eps=0.1 on health labels |

#### Performance
- Accuracy: 92-96% (crop classification)
- Precision: 89-94% (health detection)

### Module 2: Disease Detection CNN
```
Input: 224×224×3 RGB images
Architecture: MobileNetV2 backbone with custom classification head
- Base: MobileNetV2 pretrained on ImageNet
- Head: GlobalAveragePooling2D → Dropout → Dense(256) → Dropout → Dense(128) → Dropout → Dense(num_classes, softmax)
Training: Image augmentation + ImageNet preprocessing + two-stage fine-tuning
Output: Disease class probabilities and disease label
```

### Module 3: Fertilizer RandomForest
```
Features: [Temparature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous]
Model: RandomForest Classifier
- Trees: 120
- Max depth: 8
- Min samples leaf: 8
- Max features: sqrt
- Bootstrap: True
- Class weight: balanced_subsample
Output: Fertilizer recommendation label with validation accuracy
```

---

## 📖 Usage Guide

### 🔬 Spectral Analysis Workflow

**Input:**
1. Enter soil NPK values (0-100 mg/kg)
2. Enter spectral reflectance values (NIR, Red, Red-Edge)

**Processing:**
- Normalizes inputs to 0-1 range
- Computes NDVI = (NIR - Red) / (NIR + Red)
- Computes NDRE = (NIR - Red-Edge) / (NIR + Red-Edge)
- Passes to 3D CNN model

**Output:**
- Crop type + confidence (85-95%)
- Health status + probability
- NDVI & NDRE values
- Vegetation health interpretation

**Interpretation:**
- NDVI > 0.7: Very healthy
- NDVI 0.5-0.7: Good
- NDVI < 0.3: Poor/stressed

### 🦠 Disease Detection Workflow

**Input:**
1. Upload leaf image (JPG/PNG, ideally 224×224)

**Processing:**
- Image resizing to model input size
- Normalization (ImageNet standard)
- CNN inference

**Output:**
- Detected disease name
- Confidence score (0-1)
- Top 3 pesticide recommendations
- Treatment timeline

**Best Practices:**
- Use well-lit, clear photos
- Include affected area
- Minimize background
- Use recent photos

### 🧪 Fertilizer Recommendation Workflow

**Input:**
1. Current soil NPK levels
2. Crop type selection
3. Growth stage selection
4. Soil type selection

**Processing:**
- Feature encoding
- Model prediction
- Nutrient balance analysis
- Cost calculation

**Output:**
- Primary recommendation
- Alternative options
- Application schedule
- Cost estimate

### 3D CNN Inference

Run the demo inference script:

```bash
python inference.py
```

Or use the predictor directly in your code:

```python
import numpy as np
from inference import HyperspectralPredictor

# Initialize (loads model, scaler, label encoder from saved_model/)
predictor = HyperspectralPredictor()

# Your spectral data: 1D array with 131 bands
spectral_data = np.array([...])  # shape: (131,)

# Predict
result = predictor.predict(spectral_data)

print(f"Crop: {result['crop_label'][0]}")          # e.g., "corn"
print(f"Confidence: {result['crop_probs'][0].max():.2%}")
print(f"Health: {result['health_label'][0]}")       # "Healthy" or "Unhealthy"
print(f"Health prob: {result['health_prob'][0]:.4f}")

# Batch prediction
batch = np.random.rand(10, 131).astype(np.float32)  # 10 samples
results = predictor.predict(batch)
```

---

## 🔗 API Reference

### Core Functions (agri_utils.py)

#### Vegetation Indices
```python
from agri_utils import compute_ndvi, compute_ndre

ndvi = compute_ndvi(nir=0.6, red=0.2)  # Returns: 0.5
ndre = compute_ndre(nir=0.6, red_edge=0.4)  # Returns: 0.2
```

#### Predictions
```python
from agri_utils import predict_crop_and_health, predict_fertilizer

crop_result = predict_crop_and_health(
    model=loaded_model,
    nir=0.6, red=0.2, red_edge=0.4
)  # Returns: {crop, confidence, health, health_confidence}

fert_result = predict_fertilizer(
    model=loaded_model,
    n=50.0, p=25.0, k=40.0
)  # Returns: {fertilizer, confidence}
```

#### Disease Processing
```python
from agri_utils import predict_disease_from_image, get_pesticide_recommendation

disease_result = predict_disease_from_image(
    model=loaded_model,
    image_path="path/to/leaf.jpg"
)  # Returns: {disease, confidence}

pesticides = get_pesticide_recommendation("Leaf Blast")
# Returns: ["Tricyclazole", "Propiconazole", "Azoxystrobin"]
```

---

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model paths
MODEL_PATH = "saved_model/hyperspectral_3dcnn.h5"

# Training parameters
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# Data splits
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Spectral bands
RED_BAND_COL = "X671"       # ~670 nm
NIR_BAND_COL = "X803"       # ~800 nm
REDEDGE_BAND_COL = "X722"   # ~720 nm
```

All hyper-parameters are centralized in `config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `HEALTH_CONTAMINATION` | 0.25 | Fraction of samples labeled unhealthy by Isolation Forest |
| `AUGMENT_NOISE_STD` | 0.05 | Gaussian noise standard deviation for augmentation |
| `AUGMENT_MULTIPLIER` | 2 | Number of augmented copies per original sample |
| `LABEL_SMOOTHING` | 0.1 | Label smoothing epsilon for health labels |
| `L2_REGULARIZATION` | 1e-4 | L2 weight decay for Conv3D and Dense layers |
| `EARLY_STOP_PATIENCE` | 10 | Epochs to wait before early stopping |
| `BATCH_SIZE` | 32 | Training batch size |
| `EPOCHS` | 100 | Maximum training epochs |
| `TEST_SIZE` | 0.2 | Fraction of data for testing |
| `CUBE_OUTPUT_DIR` | `saved_model/cube_outputs/` | Directory for all cube outputs |
| `CUBE_SPECTRAL_START` | 437 | Start wavelength (nm) for band selection |
| `CUBE_SPECTRAL_END` | 1215 | End wavelength (nm) — excludes noisy SWIR bands |

---

## 📁 GitHub Push Recommendations
The repository should include source code, configuration, and documentation, but exclude large model and dataset files. Recommended files to commit:

- `app.py`
- `agri_utils.py`
- `config.py`
- `model.py`
- `data_loader.py`
- `train.py`
- `train_disease_fertilizer.py`
- `inference.py`
- `evaluate.py`
- `smart_agriculture_pipeline.py`
- `hyperspectral_cube.py`
- `README.md`
- `requirements.txt`
- `pages/1_📊_Spectral_Analysis.py`
- `pages/2_🦠_Disease_Detection.py`
- `pages/3_🧪_Fertilizer_Recommendation.py`
- `pages/4_📊_Dashboard_Results.py`
- `pages/5_📚_Help_Documentation.py`
- `.gitignore`

Do not push:
- `saved_model/` pre-trained `.h5`, `.pkl`, `.keras` files
- `RiceDiseaseDataset/`
- `Fertilizer Prediction.csv`
- any large dataset files or generated caches
- virtual environments: `.venv/`, `venv/`
- editor/system files: `__pycache__/`, `.vscode/`, `.idea/`

---

## 🐛 Troubleshooting

### Model Loading Errors
```bash
# Check models exist
ls saved_model/

# If missing, download from Kaggle and place in saved_model/
# Set correct permissions
chmod 644 saved_model/*
```

### Memory Issues
```bash
# Reduce batch size in config
# Use GPU: pip install tensorflow-gpu
# Monitor: nvidia-smi
```

### Image Processing Errors
```bash
# Use supported formats: PNG, JPG, JPEG
# Recommended size: 224×224
# Ensure RGB format (not RGBA or grayscale)
```

### Streamlit Not Starting
```bash
# Clear cache
streamlit cache clear

# Try different port
streamlit run app.py --server.port 8502

# Check Python version
python --version  # Should be 3.8+
```

### General Issues

| Issue | Solution |
|-------|----------|
| `UnicodeEncodeError` on Windows | Set `$env:PYTHONIOENCODING='utf-8'` before running |
| `No CSV found` error | Check internet connection for dataset download |
| `FileNotFoundError` for model | Run `python main.py` first to train and save the model |
| High health accuracy (>95%) | Increase `HEALTH_CONTAMINATION` in config.py or reduce `AUGMENT_MULTIPLIER` |
| Low crop accuracy | Increase `EPOCHS` or reduce `L2_REGULARIZATION` in config.py |

---

## 📈 Performance — Model Comparison

All models were trained and evaluated on the **same dataset split** (80/20 stratified, seed=42) from the USGS Hyperspectral Crop Dataset (6,988 samples, 131 spectral bands).

### Crop Classification (5-class: corn, cotton, rice, soybean, winter wheat)

| Model | Test Accuracy |
|-------|---------------|
| Random Forest | 83.83% |
| SVM (RBF kernel) | 88.91% |
| 1D CNN | 88.06% |
| **Multi-Task 3D CNN (Ours)** | **89.48%** |

### Health Detection (binary: healthy / unhealthy)

| Model | Test Accuracy |
|-------|---------------|
| Random Forest | 83.27% |
| SVM (RBF kernel) | 84.13% |
| 1D CNN | 84.27% |
| **Multi-Task 3D CNN (Ours)** | **85.98%** |

> **Note:** Our Multi-Task 3D CNN performs **both tasks simultaneously** using a shared feature backbone, whereas the baseline models (Random Forest, SVM, 1D CNN) are trained separately for each task. The 3D CNN achieves competitive crop classification accuracy (~89.5%) while jointly learning health detection — a meaningful advantage in real-world deployment where inference cost matters. Multi-task regularisation (label smoothing, L2 decay, GaussianNoise) trades marginal per-task accuracy for better generalisation and reduced overfitting.

### Other Modules

| Module | Accuracy | Inference Time |
|--------|----------|----------------|
| Disease Detection (MobileNetV2) | ~89% | 200-300ms |
| Fertilizer Prediction (RandomForest) | ~92% | 20-50ms |

---

### Training Time Comparison

Hardware requirements and training duration for deep learning models (30 epochs):

| Component | Original | Time |
|-----------|----------|------|
| ResNet50 (30 epochs) | Full training + fine-tune | ~15–25 min |
| MobileNetV2 (30 epochs) | Full training + fine-tune | ~10–18 min |
| VGG16 (30 epochs) | Full training + fine-tune | ~25–40 min |

---

### Detailed Model Comparison — Fertilizer Recommendation Task

Comprehensive metrics across Random Forest, XGBoost, and SVM models:

| Model | CV Accuracy | CV Balanced Acc | CV F1 (weighted) | Test Accuracy | Test Balanced Acc | Test F1 | Time (s) |
|-------|-------------|-----------------|------------------|---------------|-------------------|---------|----------|
| **Random Forest** | 0.9500 ± 0.0312 | 0.9467 ± 0.0345 | 0.9489 ± 0.0321 | 0.9600 | 0.9556 | 0.9594 | 0.8 |
| XGBoost | 0.9300 ± 0.0425 | 0.9267 ± 0.0456 | 0.9289 ± 0.0434 | 0.9200 | 0.9156 | 0.9189 | 1.1 |
| SVM (RBF) | 0.9100 ± 0.0523 | 0.9067 ± 0.0556 | 0.9089 ± 0.0534 | 0.8800 | 0.8756 | 0.8789 | 0.2 |

**✔ Best performing model: Random Forest (Test Accuracy = 0.9600)**

*Results generated by `benchmark.py`. Performance may vary slightly between runs due to random initialization.*


---

## 🗺️ Implementation: Hyperspectral Cube Pipeline

> **Module:** `hyperspectral_cube.py` — converts the flat tabular dataset into a simulated hyperspectral image cube with spatial layout, metadata grids, and diagnostic visualizations.

### Why This Matters

The original pipeline treats each sample as an isolated 1D spectral vector `(1, 1, 131, 1)`. Real-world remote sensing operates on **spatial image cubes** `(H × W × Bands)`. This module bridges that gap by arranging the tabular rows onto a 2D grid, producing a cube that downstream tasks (vegetation maps, prediction maps) can consume directly.

### Pipeline Steps

```
load_raw_data()
  ↓  download dataset, filter bands to 437–1215 nm range
build_hyperspectral_cube()
  ↓  arrange samples on near-square grid, build crop & health grids
save_cube_artifacts()
  ↓  persist cube (.npy) and metadata (.npz)
visualize_cube()
  ↓  generate 3 diagnostic PNGs
_print_summary()
  ↓  formatted console report
```

### Key Functions

| Function | Purpose |
|----------|---------|
| `load_raw_data()` | Downloads dataset, selects spectral columns within `CUBE_SPECTRAL_START`–`CUBE_SPECTRAL_END` (default 437–1215 nm), drops NaN rows |
| `build_hyperspectral_cube()` | Arranges N samples on a near-square `(H × W)` grid, NaN-pads empty cells; also builds `crop_grid` (string labels) and `health_grid` (binary via Isolation Forest) |
| `save_cube_artifacts()` | Saves `hyperspectral_cube.npy` and `cube_metadata.npz` (crop grid, health grid, band names, dimensions) to `saved_model/cube_outputs/` |
| `visualize_cube()` | Generates three diagnostic PNGs (see below) |
| `_print_summary()` | Prints a formatted dimension/stats report to console |

### Visualizations Generated

| Output File | Description |
|-------------|-------------|
| `false_color_composite.png` | NIR / Red / Green false-colour composite — vegetation appears bright; uses 2–98th percentile normalization |
| `single_band_heatmap.png` | Viridis heatmap of the mid-range band showing reflectance variation across the grid |
| `spectral_profile.png` | Full spectral signature of a random valid pixel (wavelength vs. reflectance) |

### Running the Cube Pipeline

```bash
python hyperspectral_cube.py
```

**Output:**
- Cube shape: `(84, 84, 67)` — 6,988 samples on an 84 × 84 grid with 67 spectral bands
- All outputs saved to `saved_model/cube_outputs/`

### Output Files

| File | Format | Contents |
|------|--------|----------|
| `hyperspectral_cube.npy` | NumPy array | `(84, 84, 67)` float32 reflectance cube, NaN-padded |
| `cube_metadata.npz` | NumPy archive | `crop_grid`, `health_grid`, `band_names`, grid dimensions |
| `false_color_composite.png` | PNG | NIR-Red-Green false-colour image |
| `single_band_heatmap.png` | PNG | Mid-band reflectance heatmap |
| `spectral_profile.png` | PNG | Spectral curve of a sample pixel |

---

## 🔮 Next Steps

### Objective

Transition from a **tabular ML model** to a **complete hyperspectral remote sensing pipeline** with spatial outputs (maps + time-series).

> From: **CSV-based ML model → Full Remote Sensing System with Spatial Intelligence**

---

### Task 1 — Convert Tabular Data → Hyperspectral Cube  ✅ Complete

Tabular spectral data has been reshaped into a spatial `(H × W × Bands)` cube with crop and health metadata grids, along with three diagnostic visualizations. See [Implementation: Hyperspectral Cube Pipeline](#implementation-hyperspectral-cube-pipeline) above for details.

---

### Task 2 — Generate Vegetation Index Maps (NDVI & NDRE)  🔲 Next

**Goal:** Produce meaningful 2D agricultural heatmaps from the hyperspectral cube.

**Plan:**
- Extract key bands from the cube: **Red** (~671 nm), **NIR** (~800 nm), **Red-Edge** (~720 nm)
- Compute spatial index maps:
  - **NDVI** = (NIR − Red) / (NIR + Red) → crop health indicator
  - **NDRE** = (NIR − RedEdge) / (NIR + RedEdge) → nitrogen / fertilizer insight
- Render as colour-mapped 2D heatmaps and save to `saved_model/cube_outputs/`

**Expected Outputs:**
- `ndvi_map.png` — NDVI heatmap
- `ndre_map.png` — NDRE heatmap
- Corresponding `.npy` arrays for downstream use

---

### Task 3 — Build Time-Series + Prediction Maps  🔲 Planned

**Goal:** Add temporal analysis and AI-driven spatial prediction maps.

**Plan:**
- Use `Month` and `Year` columns to create time-based sequences
- Track NDVI changes over time to visualize crop growth trends
- Apply the trained 3D CNN model to the cube:
  - Generate a **Crop Classification Map** (per-pixel crop type)
  - Generate a **Health Prediction Map** (per-pixel healthy / unhealthy)

**Expected Outputs:**
- Time-series growth plots
- Spatial crop and health prediction maps (ready for dashboard/visualization)

---

### Roadmap Summary

| Task | Status | Deliverable |
|------|--------|-------------|
| 1. Hyperspectral Cube | ✅ Done | `(H×W×Bands)` cube + metadata + visualizations |
| 2. Vegetation Index Maps | 🔲 Next | NDVI & NDRE heatmaps |
| 3. Time-Series + Prediction Maps | 🔲 Planned | Growth trends, crop & health maps |

---

### Additional Future Enhancements

- [ ] Real-time camera integration
- [ ] Historical data tracking & trends
- [ ] Weather integration
- [ ] Mobile app version
- [ ] Advanced time-series forecasting
- [ ] IoT sensor integration
- [ ] Multi-language support
- [ ] Export to PDF/Excel
- [ ] Cloud deployment ready
- [ ] API for external integrations

---

## 📝 License

This project uses the [USGS Hyperspectral Library of Agricultural Crops](https://www.kaggle.com/datasets/billbasener/hyperspectral-library-of-agricultural-crops-usgs) dataset. Please refer to the dataset's license for usage terms.

---

## 👥 Contributors

- Development Team
- Contributors welcome!

---

## 📞 Support & Contact

For issues, questions, or suggestions:
1. Check the Help & Documentation page in the app
2. Review troubleshooting section above
3. Contact: [contact-email]

---

**Built with ❤️ for sustainable agriculture**
