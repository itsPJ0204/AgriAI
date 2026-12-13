# 🌾 AgriAI - Agricultural Intelligence System

A comprehensive AI-powered agriculture platform combining hyperspectral crop analysis, leaf disease detection, fertilizer recommendation, crop yield prediction, and smart irrigation.

---

## 🎯 Overview

**AgriAI** integrates five AI modules into a single system:

1. **🔬 Spectral Analysis** - multi-task 3D CNN for crop type and health classification from hyperspectral inputs.
2. **🦠 Disease Detection** - CNN-based leaf disease classification with pesticide suggestions.
3. **🧪 Fertilizer Recommendation** - RandomForest-based nutrient analysis and fertilizer guidance.
4. **🌱 Crop Yield Prediction** - RandomForest/XGBoost regression for predicting crop yield from climate and farming inputs.
5. **💧 Smart Irrigation** - ML + rule-engine irrigation scheduling with water amount and urgency estimates.

This repository also includes a spatial hyperspectral cube pipeline for vegetation index maps and planned time-series prediction maps.

---

## 📋 Table of Contents

- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Usage Guide](#usage-guide)
- [Model Setup & Loading](#model-setup--loading)
- [API Reference](#api-reference)
- [How It Works](#how-it-works)
- [Implementation: Hyperspectral Cube Pipeline](#implementation-hyperspectral-cube-pipeline)
- [Next Steps](#next-steps)
- [Troubleshooting](#troubleshooting)
- [Performance](#performance)
- [Future Enhancements](#future-enhancements)
- [License](#license)
- [Contributors](#contributors)
- [Support & Contact](#support--contact)

---

## ✨ Features

- Hyperspectral crop type classification and health assessment
- NDVI / NDRE vegetation index computation
- Leaf disease detection with treatment guidance
- Fertilizer recommendation using soil and crop features
- Crop yield prediction using climate, region, and farming data
- Smart irrigation scheduling with water amount (mm, L/ha) estimates
- Spatial cube generation and map-ready outputs
- Multi-page Streamlit interface for analysis and reporting

---

## 🖥️ System Requirements

### Hardware
- CPU: Dual-core or better
- RAM: 4GB minimum (8GB recommended)
- GPU: Optional for faster inference
- Disk: 2GB free space

### Software
- Python 3.8+ (3.10 recommended)
- pip or conda
- Windows, macOS, or Linux

---

## 📦 Installation

~~~bash
cd ~\Downloads
git clone <repository-url>
cd AgriAI
~~~

Create and activate a Python environment:

~~~bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux
~~~

Install dependencies:

~~~bash
pip install -r requirements.txt
~~~

Place pretrained models in saved_model/:

~~~text
saved_model/
├── hyperspectral_3dcnn.h5
├── disease_model.h5
├── fertilizer_model.pkl
├── yield_model.pkl
└── irrigation_model.pkl
~~~

---

## 🚀 Quick Start

Run the Streamlit app:

~~~bash
venv\Scripts\activate
streamlit run app.py
~~~

Open the browser at http://localhost:8501.

---

## Run on Another Laptop

To run the disease detection model on a different laptop, follow these steps:

1. Copy the entire repository folder to the new laptop.
2. Ensure the following files are present in `saved_model/`:
   - `rice_disease_resnet50_final.keras`
   - `disease_classes (1).pkl`
   - `confusion_matrix.png` (optional, for reference)
3. Create and activate a Python environment:

~~~bash
python -m venv venv
venv\Scripts\activate  # Windows
# or on macOS/Linux:
# source venv/bin/activate
~~~

4. Install the required packages:

~~~bash
pip install -r requirements.txt
~~~

5. Confirm the model can be loaded from Python:

~~~python
from agri_utils import load_disease_model
info = load_disease_model()
print(info['status'])
print(info['path'])
print(info['class_names'])
~~~

6. Run the Streamlit interface:

~~~bash
streamlit run app.py
~~~

7. In the app, open the **Disease Detection** page and upload a leaf image.

> Notes:
> - The app now uses `saved_model/rice_disease_resnet50_final.keras` and `saved_model/disease_classes (1).pkl` for disease inference.
> - If the notebook or laptop is missing required packages, reinstall using `pip install -r requirements.txt`.

---

## �📁 Project Structure

~~~text
AgriAI/
├── app.py
├── agri_utils.py
├── config.py
├── model.py
├── train.py
├── inference.py
├── data_loader.py
├── evaluate.py
├── hyperspectral_cube.py
├── train_disease_fertilizer.py
├── smart_agriculture_pipeline.py
├── requirements.txt
├── README.md
├── README (1).md
├── saved_model/
│   ├── hyperspectral_3dcnn.h5
│   ├── disease_model.h5
│   ├── fertilizer_model.pkl
│   ├── yield_model.pkl
│   ├── irrigation_model.pkl
│   └── cube_outputs/
└── pages/
    ├── 1_📊_Spectral_Analysis.py
    ├── 2_🦠_Disease_Detection.py
    ├── 3_🧪_Fertilizer_Recommendation.py
    ├── 4_🌱_Crop_Yield_Prediction.py
    ├── 5_💧_Smart_Irrigation.py
    ├── 6_📊_Dashboard_Results.py
    └── 7_📚_Help_Documentation.py
~~~

---

## Datasets

- Hyperspectral Crop Dataset
- Fertilizer Prediction Dataset
- Rice Disease Image Dataset
- [Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) — `yield_df.csv`
- [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) — `Crop_recommendation.csv` (used for irrigation)

---

## Usage Guide

### Spectral Analysis
- Enter soil NPK values and reflectance bands
- Compute NDVI / NDRE
- Get crop type, health status, and vegetation metrics

### Disease Detection
- Upload leaf image
- Receive disease class and confidence
- Get pesticide or treatment suggestions

### Fertilizer Recommendation
- Supply soil/crop features
- Receive fertilizer recommendation and application guidance

### Crop Yield Prediction
- Select crop type and region
- Enter rainfall, temperature, and pesticide usage
- Get predicted yield in hg/ha and tons/ha with rating

### Smart Irrigation
- Enter soil moisture, temperature, humidity, and rainfall
- Select crop type, soil type, and growth stage
- Receive irrigation action (Irrigate Now / Schedule / No Need), water amount (mm, L/ha), and urgency level

---

## Model Setup & Loading

The app loads models automatically from `agri_utils.py`. If you need to verify:

~~~python
from agri_utils import load_disease_model, load_fertilizer_model

disease_info = load_disease_model()
print(disease_info)

fert_info = load_fertilizer_model()
print(fert_info)
~~~

---

## API Reference

~~~python
from agri_utils import compute_ndvi, compute_ndre, predict_crop_and_health, predict_fertilizer
~~~

Use compute_ndvi and compute_ndre for vegetation indices, and predict_crop_and_health or predict_fertilizer for model inference.

---

## How It Works

### Data Pipeline
1. Download dataset via kagglehub
2. Extract spectral band columns
3. Derive health labels with anomaly detection
4. Encode labels and normalize inputs
5. Reshape data for 3D CNN training
6. Train and evaluate models

### Health Label Derivation
Compute multiple vegetation indices including NDVI, NDRE, GNDVI, SAVI, MSI, and Red/NIR ratio, then use Isolation Forest to label unhealthy samples.

---

## Model Details

### Spectral Analysis Model
- Input: (1, 1, 131, 1)
- 3D convolutional layers along spectral axis
- Shared feature backbone with separate crop and health heads

### Disease Detection Model
- MobileNetV2 backbone
- Leaf image classification with image augmentation

### Fertilizer Recommendation Model
- RandomForest classifier on soil and crop features

### Crop Yield Prediction Model
- RandomForest / GradientBoosting / XGBoost regressors
- Input: Crop type, region, rainfall, temperature, pesticides, year
- Output: Yield in hg/ha

### Smart Irrigation Model
- RandomForest classifier + rule-based water engine
- Input: Crop, soil type, growth stage, temperature, humidity, moisture, rainfall, NPK, pH
- Output: Irrigation class, water amount (mm), urgency, schedule

---

## Implementation: Hyperspectral Cube Pipeline

This repository includes hyperspectral_cube.py, which converts tabular hyperspectral data into a simulated spatial cube and produces diagnostic visualizations.

### Current Outputs
- `hyperspectral_cube.npy`
- `cube_metadata.npz`
- `false_color_composite.png`
- `single_band_heatmap.png`
- `spectral_profile.png`

---

## Next Steps

### Task 1 — Hyperspectral Cube ✅ Complete
- Tabular data reshaped into an (H × W × Bands) cube

### Task 2 — Vegetation Index Maps 🔲 Next
- NDVI and NDRE heatmaps from the hyperspectral cube

### Task 3 — Time-Series + Prediction Maps 🔲 Planned
- Temporal NDVI trends
- Spatial crop and health prediction maps

---

## Troubleshooting

- If models are missing, put them in saved_model/
- If Streamlit fails to start, try streamlit run app.py --server.port 8502
- If image inference fails, use supported PNG/JPG input

---

## Performance

- Spectral Analysis: 94% accuracy
- Disease Detection: 89% accuracy
- Fertilizer Recommendation: 96% test accuracy
- Crop Yield Prediction: ~0.95 R2 score
- Smart Irrigation: ~95% test accuracy

---

## Future Enhancements

- Real-time camera integration
- Historical trend tracking
- Weather integration
- Mobile app version
- Time-series forecasting
- IoT sensor integration
- API and cloud deployment

---

## License

Please refer to the dataset licenses for usage terms.

---

## Contributors

- Development Team

---

## Support & Contact

For questions or issues, consult the app Help page or email [contact-email].
