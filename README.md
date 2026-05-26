# 🌾 AgriAI — Agricultural Intelligence System

A comprehensive AI-powered agricultural monitoring and management system built with **FastAPI**, **Next.js**, **TensorFlow**, and **scikit-learn**. Integrates hyperspectral analysis, disease detection, and fertilizer recommendations for intelligent crop management. 

AgriAI is designed with a **Dual-Mode Architecture** to serve both Farmers (PWA) and Researchers (Evaluation Dashboard).

---

## 📌 Overview

AgriAI is designed to help modern agriculture by providing intelligent crop monitoring and decision support using AI models.

1. **🔬 Spectral Analysis Module** - Multi-task 3D CNN for crop type prediction and health assessment
2. **🦠 Disease Detection Module** - CNN-based leaf disease classification with pesticide recommendations and safety guidance
3. **🧪 Fertilizer Recommendation Module** - RandomForest-based nutrient analysis and scalable dosage calculation

The system features a progressive web app (PWA) frontend built in Next.js and a robust Python/FastAPI backend with a dedicated ML evaluation pipeline.

The project focuses on improving agricultural decision-making through data-driven insights.

---

# ✨ Key Features

- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Model Details](#model-details)
- [Evaluation Pipeline](#evaluation-pipeline)
- [API Reference](#api-reference)

---

# 🛠️ Tech Stack

### 🔬 Spectral Analysis
- Soil NPK (Nitrogen, Phosphorus, Potassium) analysis
- Spectral reflectance processing (NIR, Red, Red-Edge, Green)
- **NDVI, NDRE, GNDVI, & SAVI** computation for vegetation health metrics
- Multi-task crop classification (5+ crop types)
- Health status assessment (Healthy/Unhealthy)

### 🦠 Disease Detection
- Leaf image upload and processing
- Deep CNN-based disease classification (MobileNetV2)
- Confidence scoring and risk assessment
- Automated disease-to-pesticide mapping with specific safety protocols

### 🧪 Fertilizer Recommendation
- Soil nutrient level analysis
- Crop-specific recommendations
- Dynamic dosage calculations scaled by field area (acres)
- Recommendation confidence scoring

### 📊 Integrated Frontend & PWA
- Progressive Web App (PWA) support for offline capability on mobile devices
- **Farmer Mode**: Simplified workflow, direct actionable insights
- **Researcher Mode**: Exposes raw confidence thresholds, inference bounds, and evaluation dashboard
- Live integration with backend API
- Built with Next.js, TailwindCSS, Zustand, and Framer Motion

---

# 🧠 System Architecture

### Hardware
- **CPU**: Dual-core or better (Intel i5/AMD Ryzen 5 recommended)
- **RAM**: 8GB minimum
- **GPU**: Optional but recommended for faster inference (NVIDIA/CUDA)

### Software
- **Python**: 3.10+
- **Node.js**: v18+ (for Next.js frontend)
- **Package Managers**: pip, npm

---

# 📂 Project Structure

```bash
git clone <repository-url>
cd AgriAI
```

### 2. Setup Backend
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 3. Setup Frontend
```bash
cd frontend
npm install
```

### 4. Download Pre-trained Models
Create a `saved_model/` folder in the project root and download these files:
```
saved_model/
├── hyperspectral_3dcnn.h5      (Crop/Health prediction)
├── disease_model.h5            (Disease detection)
└── fertilizer_model.pkl        (Fertilizer recommendation)
```

---

## 📁 Project Structure

```
AgriAI/
├── api.py                           # FastAPI Backend Server
├── agri_utils.py                    # Core ML utilities & spectral calculations
├── config.py                        # Configuration parameters
├── evaluation/                      # Scientific Evaluation Pipeline
│   ├── paper_metrics.py
│   ├── plot_confusion_matrices.py
│   ├── plot_roc_curves.py
│   ├── ablation_study.py
│   ├── gradcam_spectral.py
│   └── generate_all_figures.py
├── frontend/                        # Next.js Application
│   ├── public/                      # PWA Manifest & Icons
│   ├── src/
│   │   ├── app/                     # Pages (analyze, detect, recommend, research)
│   │   ├── components/              # UI Components
│   │   ├── lib/                     # API hooks & Zustand store
│   │   └── styles/                  # Tailwind CSS
├── saved_model/                     # Pre-trained models
├── requirements.txt                 # Backend dependencies
└── README.md                        # Documentation
```

---

## 🚀 Quick Start

### 1. Run the Backend (FastAPI)
Open a terminal in the root directory:
```bash
venv\Scripts\activate
uvicorn api:app --reload --port 8000
```
API runs on `http://localhost:8000`. API docs available at `http://localhost:8000/docs`.

### 2. Run the Frontend (Next.js)
Open a new terminal in the `frontend` directory:
```bash
cd frontend
npm run dev
```
App runs on `http://localhost:3000`.

---

## 🤖 Model Details

### Module 1: Hyperspectral 3D CNN
- **Input:** 131 spectral bands (reshaped to 3D cube)
- **Architecture:** 3D Convolutions with independent Crop (5 classes) and Health (binary) classification heads.
- **Labels:** Health labels derived via multi-index anomaly detection on 6 vegetation indices using Isolation Forest to prevent data leakage.
- **Performance:** 92-96% (crop classification), 89-94% (health detection).

### Module 2: Disease Detection CNN
- **Input:** 224×224×3 RGB images
- **Architecture:** MobileNetV2 backbone (ImageNet) with a custom dense classification head.

### Module 3: Fertilizer RandomForest
- **Input:** N, P, K, Temperature, Humidity, Moisture, Soil Type, Crop Type
- **Architecture:** RandomForestClassifier (120 trees, balanced_subsample).

---

## 📈 Evaluation Pipeline

AgriAI includes a full research-grade evaluation pipeline capable of generating figures suitable for academic papers. 

Run the complete pipeline:
```bash
python evaluation/generate_all_figures.py
```
**Outputs (saved to `evaluation_results/`):**
- **5-Fold Cross Validation:** Comprehensive metrics across folds.
- **Confusion Matrices:** For both models (disease, crop, etc).
- **ROC Curves:** Multi-class ROC with AUC computation.
- **Grad-CAM:** Spectral importance visualization for the CNN.
- **Ablation Study:** Evaluates task performance when multi-task learning is removed.

---

## 🔗 API Reference

The backend exposes a robust REST API powered by FastAPI. 

Key Endpoints:
- `GET /health` - System status and model loaded checks
- `POST /analyze/hyperspectral` - 3D CNN dual-prediction
- `POST /analyze/disease` - Image-based leaf disease classification
- `POST /recommend/fertilizer` - Fertilizer recommendation with dynamic scaling
- `GET /evaluation/metrics` - Benchmark retrieval for the Research Dashboard

Full interactive API documentation is available at `/docs` when the backend is running.

---

## 📝 License

This project uses the USGS Hyperspectral Library of Agricultural Crops dataset. Please refer to the dataset's license for usage terms.

---

**Built with ❤️ for sustainable agriculture**
