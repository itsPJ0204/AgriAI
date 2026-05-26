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

# ── Hyperspectral Cube ──────────────────────────────────────────────
CUBE_OUTPUT_DIR      = os.path.join(SAVED_MODEL_DIR, "cube_outputs")
CUBE_SPECTRAL_START  = 437    # start wavelength (nm) for cube extraction
CUBE_SPECTRAL_END    = 1215   # end wavelength (nm) for cube extraction

# ── Evaluation / Paper Figures ─────────────────────────────────────
EVALUATION_DIR       = os.path.join(PROJECT_DIR, "evaluation")
FIGURES_DIR          = os.path.join(EVALUATION_DIR, "figures")
RESULTS_DIR          = os.path.join(EVALUATION_DIR, "results")

# ── API ────────────────────────────────────────────────────────────
API_VERSION          = "1.1.0"
