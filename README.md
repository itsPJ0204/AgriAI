# AgriAI - Hyperspectral Crop Classification & Health Detection

A multi-task **3D Convolutional Neural Network** that classifies **crop type** (multi-class) and **crop health** (binary) from hyperspectral reflectance data using TensorFlow/Keras.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
  - [Data Pipeline](#data-pipeline)
  - [Health Label Derivation](#health-label-derivation)
  - [Model Architecture](#model-architecture)
  - [Training Strategy](#training-strategy)
- [Installation](#installation)
- [Usage](#usage)
  - [Training & Evaluation](#training--evaluation)
  - [Inference on New Data](#inference-on-new-data)
  - [Using the Predictor in Your Code](#using-the-predictor-in-your-code)
- [Configuration](#configuration)
- [Output Files](#output-files)
- [Results](#results)
- [Implementation: Hyperspectral Cube Pipeline](#implementation-hyperspectral-cube-pipeline)
- [Next Steps](#next-steps)
  - [Task 1 — Hyperspectral Cube ✅](#task-1--convert-tabular-data--hyperspectral-cube--complete)
  - [Task 2 — Vegetation Index Maps 🔲](#task-2--generate-vegetation-index-maps-ndvi--ndre--next)
  - [Task 3 — Time-Series + Prediction Maps 🔲](#task-3--build-time-series--prediction-maps--planned)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project takes tabular hyperspectral reflectance data (spectral bands from ~437 nm to ~2345 nm) and performs **two simultaneous classification tasks** using a single 3D CNN:

1. **Crop Classification** (multi-class, softmax) - identifies the crop type (corn, rice, cotton, soybean, winter wheat)
2. **Health Classification** (binary, sigmoid) - determines if a sample is healthy or unhealthy

The model uses a **multi-task learning** architecture where both tasks share convolutional feature extractors but have independent classification heads, allowing them to benefit from shared spectral representations.

---

## Dataset

**Source**: [USGS Hyperspectral Library of Agricultural Crops](https://www.kaggle.com/datasets/billbasener/hyperspectral-library-of-agricultural-crops-usgs) (downloaded automatically via `kagglehub`)

| Property | Value |
|----------|-------|
| Samples | ~6,988 |
| Spectral Bands | 131 (X437 to X2345) |
| Crop Classes | 5 (corn, cotton, rice, soybean, winter wheat) |
| Wavelength Range | 437 nm - 2345 nm |
| Other Columns | UniqueID, Country, AEZ, Image, Month, Year, Crop, Stage, lat/long |

The dataset is automatically downloaded on the first run. No manual download required.

---

## Project Structure

```
AgriAI/
|-- config.py           # Centralized hyper-parameters and paths
|-- data_loader.py      # Data download, preprocessing, augmentation
|-- model.py            # 3D CNN architecture (Keras Functional API)
|-- train.py            # Training loop with early stopping
|-- evaluate.py         # Evaluation metrics, reports, confusion matrices
|-- inference.py        # Load saved model & predict on new data
|-- main.py             # End-to-end pipeline orchestrator
|-- hyperspectral_cube.py # Task 1: tabular → H×W×Bands cube + visualisations
|-- requirements.txt    # Python dependencies
|-- README.md           # This file
|-- saved_model/        # Created after training
    |-- hyperspectral_3dcnn.h5     # Trained model weights
    |-- scaler.pkl                 # Fitted StandardScaler
    |-- label_encoder.pkl          # Fitted LabelEncoder
    |-- training_history.png       # Loss/accuracy curves
```

---

## How It Works

### Data Pipeline

1. **Download** the dataset via `kagglehub` (cached after first download)
2. **Extract** 131 spectral band columns (pattern `X\d+`)
3. **Derive health labels** using multi-index anomaly detection (see below)
4. **Encode crop labels** with `LabelEncoder` + one-hot encoding
5. **Normalize** spectral values with `StandardScaler`
6. **Reshape** each sample into a 3D patch: `(1, 1, 131, 1)` - treating each sample as a single spatial pixel with spectral depth
7. **Split** into 80% train / 20% test (stratified by crop type)
8. **Augment** training data with Gaussian noise (2x copies)
9. **Apply label smoothing** (eps=0.1) to health labels to prevent overconfident predictions

### Health Label Derivation

Rather than using a simple NDVI threshold (which causes **data leakage** since the network trivially learns the NDVI formula from two input bands), we use **multi-index anomaly detection**:

1. **Compute 6 vegetation indices** from the raw spectral bands:
   - **NDVI** (Normalized Difference Vegetation Index) - Red & NIR bands
   - **GNDVI** (Green NDVI) - Green & NIR bands
   - **NDRE** (Normalized Difference Red Edge) - Red-Edge & NIR bands
   - **SAVI** (Soil-Adjusted Vegetation Index) - Red & NIR bands with soil correction
   - **MSI** (Moisture Stress Index) - SWIR & NIR bands
   - **Red/NIR ratio** - simple reflectance ratio

2. **Isolation Forest** anomaly detection on the combined index features identifies samples with abnormal vegetation index profiles as "unhealthy" (~25% contamination rate)

This produces health labels that depend on **complex, non-linear relationships across many spectral bands**, making the classification task genuinely challenging for the 3D CNN.

### Model Architecture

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

### Training Strategy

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

---

## Installation

### Prerequisites
- Python 3.10+
- pip

### Setup

```bash
cd d:\AgriAI
pip install -r requirements.txt
```

**Dependencies:**
- `tensorflow>=2.12` - deep learning framework
- `kagglehub` - automatic dataset download
- `pandas`, `numpy` - data handling
- `scikit-learn` - preprocessing, anomaly detection, metrics
- `matplotlib` - training history plots

> **Note:** You need a Kaggle account configured with API credentials. See [Kaggle API setup](https://github.com/Kaggle/kagglehub#authenticate) if you haven't done this before.

---

## Usage

### Training & Evaluation

Run the full pipeline (download -> preprocess -> train -> evaluate -> save):

```bash
python main.py
```

This will:
1. Download the dataset (first run only, cached afterwards)
2. Preprocess and augment the data
3. Print the model summary
4. Train with early stopping
5. Evaluate on the test set and print metrics
6. Save the model and training artifacts to `saved_model/`

### Inference on New Data

Run the demo inference script:

```bash
python inference.py
```

This loads the saved model and runs prediction on a random spectral vector.

### Using the Predictor in Your Code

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

## Configuration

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

---

## Output Files

After training, the following files are saved to `saved_model/`:

| File | Description |
|------|-------------|
| `hyperspectral_3dcnn.h5` | Trained Keras model (~25 MB) |
| `scaler.pkl` | Fitted StandardScaler for input normalization |
| `label_encoder.pkl` | Fitted LabelEncoder for crop label decoding |
| `training_history.png` | 4-panel plot: total loss, crop loss, crop accuracy, health accuracy |

---

## Results

After training with the default configuration:

| Task | Metric | Value |
|------|--------|-------|
| Crop Classification | Test Accuracy | ~80-83% |
| Health Detection | Test Accuracy | ~82-83% |

The model generalizes well across both tasks without overfitting, thanks to multi-index anomaly detection for health labels, data augmentation, label smoothing, and L2 regularization.

---

## Implementation: Hyperspectral Cube Pipeline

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

### Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CUBE_OUTPUT_DIR` | `saved_model/cube_outputs/` | Directory for all cube outputs |
| `CUBE_SPECTRAL_START` | 437 | Start wavelength (nm) for band selection |
| `CUBE_SPECTRAL_END` | 1215 | End wavelength (nm) — excludes noisy SWIR bands |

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

## Next Steps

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

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `UnicodeEncodeError` on Windows | Set `$env:PYTHONIOENCODING='utf-8'` before running |
| `No CSV found` error | Check internet connection for dataset download |
| `FileNotFoundError` for model | Run `python main.py` first to train and save the model |
| High health accuracy (>95%) | Increase `HEALTH_CONTAMINATION` in config.py or reduce `AUGMENT_MULTIPLIER` |
| Low crop accuracy | Increase `EPOCHS` or reduce `L2_REGULARIZATION` in config.py |

---

## License

This project uses the [USGS Hyperspectral Library of Agricultural Crops](https://www.kaggle.com/datasets/billbasener/hyperspectral-library-of-agricultural-crops-usgs) dataset. Please refer to the dataset's license for usage terms.
