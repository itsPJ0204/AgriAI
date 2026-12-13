"""
config.py
---------
Centralized configuration for the Hyperspectral 3D CNN project.
All hyper-parameters, paths, and constants live here so every
module pulls from a single source of truth.
"""

import os

# ── Dataset ──────────────────────────────────────────────────────────
KAGGLE_DATASET = "billbasener/hyperspectral-library-of-agricultural-crops-usgs"
KAGGLE_YIELD_DATASET = "patelris/crop-yield-prediction-dataset"
KAGGLE_IRRIGATION_DATASET = "atharvaingle/crop-recommendation-dataset"

# ── Spectral columns ────────────────────────────────────────────────
# Wavelength anchors for vegetation index computation.
RED_BAND_COL     = "X671"   # ~670 nm  (Red)
NIR_BAND_COL     = "X803"   # ~800 nm  (Near-Infrared)
GREEN_BAND_COL   = "X549"   # ~550 nm  (Green)
REDEDGE_BAND_COL = "X722"   # ~720 nm  (Red-Edge)
SWIR_BAND_COL    = "X1609"  # ~1610 nm (Short-Wave Infrared)

# ── Health label strategy ────────────────────────────────────────────
# Use multi-index anomaly detection (Isolation Forest) instead of a
# simple NDVI threshold to avoid data leakage.
HEALTH_CONTAMINATION = 0.25   # expected fraction of unhealthy samples
HEALTH_RANDOM_STATE  = 42

# ── Data augmentation ───────────────────────────────────────────────
AUGMENT_NOISE_STD  = 0.05     # Gaussian noise std for spectral augmentation
AUGMENT_MULTIPLIER = 2        # how many augmented copies per original sample
LABEL_SMOOTHING    = 0.1      # smooth binary health labels (0->0.1, 1->0.9)

# ── Patch / reshape settings ────────────────────────────────────────
PATCH_HEIGHT = 1
PATCH_WIDTH  = 1

# ── Training ─────────────────────────────────────────────────────────
TEST_SIZE           = 0.2
RANDOM_STATE        = 42
BATCH_SIZE          = 32
EPOCHS              = 100
LEARNING_RATE       = 1e-3
EARLY_STOP_PATIENCE = 10
L2_REGULARIZATION   = 1e-4    # L2 weight decay for Conv3D and Dense layers

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_DIR        = os.path.dirname(os.path.abspath(__file__))
SAVED_MODEL_DIR    = os.path.join(PROJECT_DIR, "saved_model")
MODEL_FILENAME     = "hyperspectral_3dcnn.h5"
MODEL_PATH         = os.path.join(SAVED_MODEL_DIR, MODEL_FILENAME)
HISTORY_PLOT       = os.path.join(SAVED_MODEL_DIR, "training_history.png")
SCALER_PATH        = os.path.join(SAVED_MODEL_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(SAVED_MODEL_DIR, "label_encoder.pkl")

# ── Crop Yield Prediction ───────────────────────────────────────────
YIELD_MODEL_PATH   = os.path.join(SAVED_MODEL_DIR, "yield_model.pkl")
DEFAULT_YIELD_CSV  = os.path.join(PROJECT_DIR, "yield_df.csv")

# ── Smart Irrigation ────────────────────────────────────────────────
IRRIGATION_MODEL_PATH = os.path.join(SAVED_MODEL_DIR, "irrigation_model.pkl")
DEFAULT_IRRIGATION_CSV = os.path.join(PROJECT_DIR, "Crop_recommendation.csv")

# Crop water requirements in mm/day (average during peak growth)
CROP_WATER_NEEDS = {
    "Rice": 8.0, "Wheat": 4.5, "Corn": 5.5, "Maize": 5.5,
    "Soybean": 5.0, "Cotton": 6.5, "Sugarcane": 7.0, "Barley": 4.0,
    "Oats": 4.0, "Rye": 3.5, "Potato": 5.0, "Tomato": 4.5,
    "Banana": 6.0, "Mango": 5.0, "Grapes": 4.0, "Apple": 4.5,
    "Orange": 5.5, "Coconut": 4.5, "Coffee": 5.0, "Lentil": 3.5,
    "Chickpea": 3.5, "Jute": 5.5, "Muskmelon": 4.5, "Watermelon": 5.0,
    "Kidney Beans": 4.0, "Pigeon Peas": 4.0, "Moth Beans": 3.0,
    "Mung Bean": 3.5, "Black Gram": 3.5, "Pomegranate": 4.0,
    "Papaya": 5.5, "Chili": 4.0,
}

# Growth stage water multipliers (fraction of peak water need)
GROWTH_STAGE_MULTIPLIERS = {
    "Seedling": 0.4,
    "Vegetative": 0.7,
    "Flowering": 1.0,
    "Fruiting": 0.9,
    "Maturity": 0.5,
}

# Soil drainage rate categories (mm/hour infiltration)
SOIL_DRAINAGE_RATES = {
    "Sandy": 50.0,    # drains fast, needs frequent irrigation
    "Loamy": 25.0,    # balanced drainage
    "Clay": 5.0,      # retains water, less frequent irrigation
    "Black": 8.0,     # high retention (black cotton soil)
    "Red": 15.0,      # moderate drainage
}

# ── Hyperspectral Cube ──────────────────────────────────────────────
CUBE_OUTPUT_DIR      = os.path.join(SAVED_MODEL_DIR, "cube_outputs")
CUBE_SPECTRAL_START  = 437    # start wavelength (nm) for cube extraction
CUBE_SPECTRAL_END    = 1215   # end wavelength (nm) for cube extraction
