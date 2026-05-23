# 🌾 AgriAI — Agricultural Intelligence System

An AI-powered smart agriculture platform that combines **crop disease detection**, **fertilizer recommendation**, and **hyperspectral crop analysis** into a single integrated system using Machine Learning and Deep Learning techniques.

Developed as an academic project at **Heritage Institute of Technology**.

---

## 📌 Overview

AgriAI is designed to help modern agriculture by providing intelligent crop monitoring and decision support using AI models.

The system integrates multiple agricultural AI modules into one platform:

* 🦠 **Disease Detection Module** — Detects crop diseases from leaf images using CNN models
* 🧪 **Fertilizer Recommendation Module** — Suggests suitable fertilizers based on soil nutrients and crop conditions
* 🔬 **Spectral Analysis Module** — Uses hyperspectral data and vegetation indices for crop health assessment
* 📊 **Integrated Dashboard** — Displays combined analysis and recommendations

The project focuses on improving agricultural decision-making through data-driven insights.

---

# ✨ Key Features

## 🦠 Disease Detection

* Leaf image upload support
* CNN-based disease classification
* Confidence score prediction
* Disease-specific pesticide suggestions
* Real-time prediction interface

## 🧪 Fertilizer Recommendation

* Soil nutrient analysis
* Crop-specific fertilizer suggestions
* RandomForest-based prediction system
* Nutrient balance assessment

## 🔬 Spectral Analysis

* NDVI & NDRE vegetation index calculation
* Hyperspectral crop analysis
* Crop type prediction
* Crop health classification
* Multi-task 3D CNN architecture

## 📊 Dashboard

* Integrated results visualization
* Multi-module workflow
* Streamlit-based user interface
* Export-ready architecture

---

# 🛠️ Tech Stack

| Category             | Technologies      |
| -------------------- | ----------------- |
| Programming Language | Python            |
| Frontend/UI          | Streamlit         |
| Deep Learning        | TensorFlow, Keras |
| Machine Learning     | Scikit-learn      |
| Image Processing     | OpenCV            |
| Data Processing      | NumPy, Pandas     |
| Visualization        | Matplotlib        |
| Dataset Handling     | KaggleHub         |

---

# 🧠 System Architecture

```text
                    ┌─────────────────────┐
                    │   User Input Data   │
                    └──────────┬──────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼

┌────────────────┐   ┌────────────────┐   ┌──────────────────┐
│ Disease Module │   │ Fertilizer ML │   │ Spectral Analysis │
│   CNN Model    │   │ Random Forest │   │     3D CNN        │
└────────┬───────┘   └────────┬───────┘   └────────┬─────────┘
         │                    │                     │
         └────────────────────┼─────────────────────┘
                              ▼
                  ┌─────────────────────┐
                  │ Integrated Dashboard│
                  └─────────────────────┘
```

---

# 📂 Project Structure

```bash
AgriAI/
│
├── app.py
├── agri_utils.py
├── config.py
├── model.py
├── train.py
├── inference.py
├── data_loader.py
├── evaluate.py
├── hyperspectral_cube.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 1_📊_Spectral_Analysis.py
│   ├── 2_🦠_Disease_Detection.py
│   ├── 3_🧪_Fertilizer_Recommendation.py
│   ├── 4_📊_Dashboard_Results.py
│   └── 5_📚_Help_Documentation.py
│
├── saved_model/
│
└── datasets/
```

---

# 🚀 Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/itsPJ0204/AgriAI.git

cd AgriAI
```

---

## 2️⃣ Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser:

```text
http://localhost:8501
```

---

# 📊 Datasets Used

## 1. Hyperspectral Crop Dataset

Used for:

* Crop classification
* Crop health prediction
* Vegetation index analysis

Source:

* USGS Hyperspectral Agricultural Dataset
* Kaggle hyperspectral datasets

---

## 2. Rice Disease Image Dataset

Used for:

* Disease detection module
* CNN image classification training

---

## 3. Fertilizer Prediction Dataset

Used for:

* Fertilizer recommendation
* Nutrient analysis

---

# 🤖 Machine Learning Models

## 🔬 Spectral Analysis Model

### Multi-Task 3D CNN

The hyperspectral module uses a custom 3D CNN model for:

* Crop classification
* Crop health prediction

### Input

* Hyperspectral bands
* Vegetation indices

### Output

* Crop type
* Health status

---

## 🦠 Disease Detection Model

### CNN-Based Image Classifier

Used for identifying plant diseases from leaf images.

### Workflow

1. Upload leaf image
2. Image preprocessing
3. CNN prediction
4. Disease classification
5. Recommendation generation

---

## 🧪 Fertilizer Recommendation Model

### RandomForest Classifier

Uses:

* Nitrogen
* Phosphorous
* Potassium
* Soil type
* Crop type

to predict suitable fertilizers.

---

# 📈 Vegetation Indices

## NDVI Formula

NDVI = \frac{NIR - Red}{NIR + Red}

Used for vegetation health analysis.

---

## NDRE Formula

NDRE = \frac{NIR - RedEdge}{NIR + RedEdge}

Used for nitrogen and crop stress assessment.

---

# 📖 Usage Guide

## 🦠 Disease Detection

1. Open Disease Detection page
2. Upload crop leaf image
3. Click prediction
4. View:

   * Disease name
   * Confidence score
   * Suggested pesticide

---

## 🧪 Fertilizer Recommendation

1. Enter soil nutrient values
2. Select crop type
3. Submit input
4. View recommended fertilizer

---

## 🔬 Spectral Analysis

1. Enter spectral values
2. Compute vegetation indices
3. Generate prediction
4. Analyze crop health

---

# 📊 Current Working Modules

| Module                    | Status          |
| ------------------------- | --------------- |
| Disease Detection         | ✅ Working       |
| Fertilizer Recommendation | ✅ Working       |
| Spectral Analysis         | ⚠️ Experimental |
| Dashboard Integration     | ⚠️ Partial      |
| Time-Series Analysis      | ❌ Planned       |

---

# 📌 Future Enhancements

* Real-time IoT sensor integration
* Weather API integration
* Mobile application
* Cloud deployment
* Advanced crop monitoring
* Time-series prediction maps
* Satellite imagery support
* Multi-language support

---

# ⚠️ Limitations

* Requires quality input images
* Limited dataset size
* Experimental hyperspectral pipeline
* Not tested on real-time field deployment
* Accuracy may vary for unseen datasets

---

# 🧪 Sample Workflow

```text
User Input
   ↓
AI Model Processing
   ↓
Prediction Generation
   ↓
Recommendation System
   ↓
Dashboard Output
```

---

# 🔧 Troubleshooting

## Streamlit Not Running

```bash
streamlit cache clear
```

---

## TensorFlow Installation Error

```bash
pip install tensorflow-cpu
```

---

## Missing Model Error

Ensure trained model files are placed inside:

```text
saved_model/
```

---

# 📚 Academic Information

## Institution

Heritage Institute of Technology

## Project Type

Academic Project

## Domain

Artificial Intelligence in Agriculture

---

# 👨‍💻 Contributors

* Mahima
* Pawan Kumar
* Piyush Jain
* Alok Kumar Gupta
* Nashrah Nazreen

---

# 🔗 GitHub Repository

[AgriAI GitHub Repository](https://github.com/itsPJ0204/AgriAI.git?utm_source=chatgpt.com)

---

# 📜 License

This project is developed for academic and educational purposes.

---

# 🙌 Acknowledgements

* TensorFlow
* Streamlit
* Scikit-learn
* Kaggle Datasets
* USGS Hyperspectral Dataset

---

# ❤️ Conclusion

AgriAI demonstrates how Artificial Intelligence can be integrated into agriculture for smarter crop monitoring, disease detection, and nutrient management.

The project combines Machine Learning, Deep Learning, and hyperspectral analysis into a unified agricultural intelligence platform aimed at supporting modern precision farming.
