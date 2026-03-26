"""
data_loader.py
--------------
Handles dataset downloading, loading, preprocessing, anomaly-detection-
based health label derivation, spectral normalisation with augmentation,
3D patch reshaping, and train/test splitting.

Health Label Strategy (v2)
--------------------------
Instead of a simple NDVI threshold (which causes data leakage because
the network trivially learns NDVI = f(band_670, band_800) from the raw
input), we now compute MULTIPLE vegetation indices and feed them into an
Isolation Forest anomaly detector.  This produces health labels that
depend on complex, non-linear relationships across many bands, making
the classification task genuinely challenging for the 3D CNN.
"""

import os
import re
import glob
import pickle

import kagglehub
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.utils import to_categorical

import config


# ─────────────────────────────────────────────────────────────────────
# 1.  Download / locate dataset
# ─────────────────────────────────────────────────────────────────────
def download_dataset() -> str:
    """Download the dataset via kagglehub and return the local path."""
    path = kagglehub.dataset_download(config.KAGGLE_DATASET)
    print(f"[INFO] Dataset downloaded to: {path}")
    return path


def _find_csv(dataset_dir: str) -> str:
    """Recursively locate the first CSV file inside the dataset dir."""
    csvs = glob.glob(os.path.join(dataset_dir, "**", "*.csv"), recursive=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV found under {dataset_dir}")
    print(f"[INFO] Using CSV: {csvs[0]}")
    return csvs[0]


# ─────────────────────────────────────────────────────────────────────
# 2.  Vegetation indices
# ─────────────────────────────────────────────────────────────────────
def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise a / b with zero-division protection."""
    return np.where(np.abs(b) > 1e-8, a / b, 0.0)


def _compute_vegetation_indices(df: pd.DataFrame, spectral_cols: list) -> np.ndarray:
    """
    Compute multiple vegetation indices to capture crop health from
    different spectral perspectives.  Returns an (N, num_indices) array.

    Indices computed
    ----------------
    1. NDVI   = (NIR - Red) / (NIR + Red)
    2. GNDVI  = (NIR - Green) / (NIR + Green)
    3. NDRE   = (NIR - RedEdge) / (NIR + RedEdge)
    4. SAVI   = 1.5 * (NIR - Red) / (NIR + Red + 0.5)
    5. MSI    = SWIR / NIR  (Moisture Stress Index)
    6. Red/NIR ratio
    """
    band_wavelengths = np.array([int(c[1:]) for c in spectral_cols])

    def _get_band(col_name: str) -> np.ndarray:
        """Get band values by column name, fallback to closest wavelength."""
        if col_name in df.columns:
            return df[col_name].values.astype(np.float32)
        target_nm = int(col_name[1:])
        idx = np.argmin(np.abs(band_wavelengths - target_nm))
        return df[spectral_cols[idx]].values.astype(np.float32)

    red      = _get_band(config.RED_BAND_COL)
    nir      = _get_band(config.NIR_BAND_COL)
    green    = _get_band(config.GREEN_BAND_COL)
    rededge  = _get_band(config.REDEDGE_BAND_COL)
    swir     = _get_band(config.SWIR_BAND_COL)

    ndvi  = _safe_ratio(nir - red, nir + red)
    gndvi = _safe_ratio(nir - green, nir + green)
    ndre  = _safe_ratio(nir - rededge, nir + rededge)
    savi  = 1.5 * _safe_ratio(nir - red, nir + red + 0.5)
    msi   = _safe_ratio(swir, nir)
    rr    = _safe_ratio(red, nir)

    indices = np.column_stack([ndvi, gndvi, ndre, savi, msi, rr])
    names   = ["NDVI", "GNDVI", "NDRE", "SAVI", "MSI", "Red/NIR"]
    print(f"[INFO] Computed {len(names)} vegetation indices: {names}")
    return indices


# ─────────────────────────────────────────────────────────────────────
# 3.  Health label derivation via Isolation Forest
# ─────────────────────────────────────────────────────────────────────
def _derive_health_labels(veg_indices: np.ndarray) -> np.ndarray:
    """
    Use Isolation Forest on vegetation indices to identify anomalous
    (unhealthy) samples.  Returns binary labels: 1=healthy, 0=unhealthy.
    """
    iso = IsolationForest(
        contamination=config.HEALTH_CONTAMINATION,
        random_state=config.HEALTH_RANDOM_STATE,
        n_estimators=200,
        n_jobs=-1,
    )
    preds = iso.fit_predict(veg_indices)           # +1 = inlier, -1 = outlier
    health = (preds == 1).astype(np.float32)       # inlier = healthy

    n_healthy   = int(health.sum())
    n_unhealthy = len(health) - n_healthy
    print(f"[INFO] Health labels (Isolation Forest) -> "
          f"healthy: {n_healthy} ({n_healthy/len(health)*100:.1f}%), "
          f"unhealthy: {n_unhealthy} ({n_unhealthy/len(health)*100:.1f}%)")
    return health


# ─────────────────────────────────────────────────────────────────────
# 4.  Spectral data augmentation
# ─────────────────────────────────────────────────────────────────────
def _augment_training_data(
    X: np.ndarray,
    y_crop: np.ndarray,
    y_health: np.ndarray,
) -> tuple:
    """
    Apply Gaussian noise augmentation to the training set.
    Returns augmented (X, y_crop, y_health).
    """
    if config.AUGMENT_MULTIPLIER <= 0:
        return X, y_crop, y_health

    aug_X = []
    aug_crop = []
    aug_health = []

    for _ in range(config.AUGMENT_MULTIPLIER):
        noise = np.random.normal(0, config.AUGMENT_NOISE_STD, size=X.shape)
        aug_X.append(X + noise.astype(np.float32))
        aug_crop.append(y_crop)
        aug_health.append(y_health)

    X_out       = np.concatenate([X] + aug_X, axis=0)
    crop_out    = np.concatenate([y_crop] + aug_crop, axis=0)
    health_out  = np.concatenate([y_health] + aug_health, axis=0)

    print(f"[INFO] Augmentation: {X.shape[0]} -> {X_out.shape[0]} samples "
          f"({config.AUGMENT_MULTIPLIER}x copies + original)")
    return X_out, crop_out, health_out


# ─────────────────────────────────────────────────────────────────────
# 5.  Main pipeline
# ─────────────────────────────────────────────────────────────────────
def load_and_preprocess(dataset_dir: str | None = None):
    """
    End-to-end data pipeline.

    Returns
    -------
    data : dict with keys
        X_train, X_test          - 5-D numpy arrays (N, 1, 1, B, 1)
        y_crop_train, y_crop_test - one-hot encoded crop labels
        y_health_train, y_health_test - binary health labels (N, 1)
        num_classes              - number of unique crop types
        num_bands                - number of spectral bands
        label_encoder            - fitted LabelEncoder
        scaler                   - fitted StandardScaler
    """

    # ── 5a. Download if needed ───────────────────────────────────────
    if dataset_dir is None:
        dataset_dir = download_dataset()

    csv_path = _find_csv(dataset_dir)
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded DataFrame: {df.shape[0]} rows, {df.shape[1]} cols")

    # ── 5b. Identify spectral columns (X followed by digits) ────────
    spectral_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"X\d+", c)],
        key=lambda c: int(c[1:]),
    )
    print(f"[INFO] Found {len(spectral_cols)} spectral bands")

    # ── 5c. Drop rows with missing spectral values or Crop label ────
    df = df.dropna(subset=spectral_cols + ["Crop"]).reset_index(drop=True)

    # ── 5d. Extract spectral matrix ─────────────────────────────────
    X = df[spectral_cols].values.astype(np.float32)

    # ── 5e. Derive health labels via multi-index anomaly detection ───
    veg_indices  = _compute_vegetation_indices(df, spectral_cols)
    health_labels = _derive_health_labels(veg_indices)

    # ── 5f. Encode crop labels ──────────────────────────────────────
    le = LabelEncoder()
    crop_labels_int = le.fit_transform(df["Crop"].values)
    num_classes = len(le.classes_)
    print(f"[INFO] {num_classes} crop classes: {list(le.classes_)}")

    crop_labels_onehot = to_categorical(crop_labels_int, num_classes=num_classes)

    # ── 5g. Normalise spectral values ───────────────────────────────
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ── 5h. Reshape to 3D patches: (N, 1, 1, num_bands, 1) ─────────
    num_bands = X.shape[1]
    X = X.reshape(-1, config.PATCH_HEIGHT, config.PATCH_WIDTH, num_bands, 1)

    # ── 5i. Train / test split ──────────────────────────────────────
    (X_train, X_test,
     y_crop_train, y_crop_test,
     y_health_train, y_health_test) = train_test_split(
        X, crop_labels_onehot, health_labels,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=crop_labels_int,
    )

    # ── 5j. Data augmentation (training set only) ───────────────────
    X_train, y_crop_train, y_health_train = _augment_training_data(
        X_train, y_crop_train, y_health_train
    )

    # Reshape health to (N, 1)
    y_health_train = y_health_train.reshape(-1, 1)
    y_health_test  = y_health_test.reshape(-1, 1)

    print(f"[INFO] Final train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # ── 5l. Persist scaler & label encoder for inference ────────────
    os.makedirs(config.SAVED_MODEL_DIR, exist_ok=True)
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(config.LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    print(f"[INFO] Scaler & LabelEncoder saved to {config.SAVED_MODEL_DIR}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_crop_train": y_crop_train,
        "y_crop_test": y_crop_test,
        "y_health_train": y_health_train,
        "y_health_test": y_health_test,
        "num_classes": num_classes,
        "num_bands": num_bands,
        "label_encoder": le,
        "scaler": scaler,
    }
