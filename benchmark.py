"""
benchmark.py
------------
Compare the multi-task 3D CNN against baseline models on the SAME
dataset / train-test split for both tasks:
  1. Crop Classification  (5 classes)
  2. Health Detection     (binary)

Baselines
---------
  - Random Forest
  - SVM (RBF kernel)
  - 1D CNN (Keras)

Metrics: Test Accuracy for each task.
"""

import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from tensorflow.keras import Input, Model, Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model

import config
from data_loader import load_and_preprocess

# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _flatten(X: np.ndarray) -> np.ndarray:
    """Flatten 5-D array (N,1,1,B,1) to 2-D (N,B) for sklearn."""
    return X.reshape(X.shape[0], -1)


def _to_1d_input(X: np.ndarray) -> np.ndarray:
    """Reshape 5-D array (N,1,1,B,1) to 3-D (N,B,1) for Conv1D."""
    flat = _flatten(X)
    return flat.reshape(flat.shape[0], flat.shape[1], 1)


def _crop_labels_int(y_onehot: np.ndarray) -> np.ndarray:
    """One-hot -> integer labels."""
    return np.argmax(y_onehot, axis=1)


def _health_labels_int(y: np.ndarray) -> np.ndarray:
    """(N,1) float -> (N,) int."""
    return y.flatten().astype(int)


# ─────────────────────────────────────────────────────────────────────
# 1. Random Forest
# ─────────────────────────────────────────────────────────────────────

def train_eval_random_forest(data: dict) -> dict:
    """Train & evaluate Random Forest on both tasks."""
    X_tr = _flatten(data["X_train"])
    X_te = _flatten(data["X_test"])

    # --- Crop ---
    y_crop_tr = _crop_labels_int(data["y_crop_train"])
    y_crop_te = _crop_labels_int(data["y_crop_test"])

    rf_crop = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=42, n_jobs=-1
    )
    rf_crop.fit(X_tr, y_crop_tr)
    crop_acc = accuracy_score(y_crop_te, rf_crop.predict(X_te))

    # --- Health ---
    y_health_tr = _health_labels_int(data["y_health_train"])
    y_health_te = _health_labels_int(data["y_health_test"])

    rf_health = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=42, n_jobs=-1
    )
    rf_health.fit(X_tr, y_health_tr)
    health_acc = accuracy_score(y_health_te, rf_health.predict(X_te))

    return {"crop_acc": crop_acc, "health_acc": health_acc}


# ─────────────────────────────────────────────────────────────────────
# 2. SVM
# ─────────────────────────────────────────────────────────────────────

def train_eval_svm(data: dict) -> dict:
    """Train & evaluate SVM (RBF) on both tasks."""
    X_tr = _flatten(data["X_train"])
    X_te = _flatten(data["X_test"])

    # --- Crop ---
    y_crop_tr = _crop_labels_int(data["y_crop_train"])
    y_crop_te = _crop_labels_int(data["y_crop_test"])

    svm_crop = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm_crop.fit(X_tr, y_crop_tr)
    crop_acc = accuracy_score(y_crop_te, svm_crop.predict(X_te))

    # --- Health ---
    y_health_tr = _health_labels_int(data["y_health_train"])
    y_health_te = _health_labels_int(data["y_health_test"])

    svm_health = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm_health.fit(X_tr, y_health_tr)
    health_acc = accuracy_score(y_health_te, svm_health.predict(X_te))

    return {"crop_acc": crop_acc, "health_acc": health_acc}


# ─────────────────────────────────────────────────────────────────────
# 3. 1D CNN
# ─────────────────────────────────────────────────────────────────────

def _build_1d_cnn_crop(num_bands: int, num_classes: int) -> Model:
    """Simple 1D CNN for crop classification."""
    model = Sequential([
        Input(shape=(num_bands, 1)),
        Conv1D(32, kernel_size=7, padding="same", activation="relu"),
        BatchNormalization(),
        Conv1D(64, kernel_size=5, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def _build_1d_cnn_health(num_bands: int) -> Model:
    """Simple 1D CNN for binary health classification."""
    model = Sequential([
        Input(shape=(num_bands, 1)),
        Conv1D(32, kernel_size=7, padding="same", activation="relu"),
        BatchNormalization(),
        Conv1D(64, kernel_size=5, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.4),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train_eval_1d_cnn(data: dict) -> dict:
    """Train & evaluate 1D CNN on both tasks."""
    X_tr = _to_1d_input(data["X_train"])
    X_te = _to_1d_input(data["X_test"])
    num_bands = X_tr.shape[1]

    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=0)

    # --- Crop ---
    crop_model = _build_1d_cnn_crop(num_bands, data["num_classes"])
    crop_model.fit(
        X_tr, data["y_crop_train"],
        validation_data=(X_te, data["y_crop_test"]),
        epochs=80, batch_size=32, callbacks=[es], verbose=0,
    )
    crop_pred = np.argmax(crop_model.predict(X_te, verbose=0), axis=1)
    crop_true = _crop_labels_int(data["y_crop_test"])
    crop_acc = accuracy_score(crop_true, crop_pred)

    # --- Health ---
    health_model = _build_1d_cnn_health(num_bands)
    health_model.fit(
        X_tr, data["y_health_train"],
        validation_data=(X_te, data["y_health_test"]),
        epochs=80, batch_size=32, callbacks=[es], verbose=0,
    )
    health_pred = (health_model.predict(X_te, verbose=0).flatten() >= 0.5).astype(int)
    health_true = _health_labels_int(data["y_health_test"])
    health_acc = accuracy_score(health_true, health_pred)

    return {"crop_acc": crop_acc, "health_acc": health_acc}


# ─────────────────────────────────────────────────────────────────────
# 4. Our 3D CNN (load or re-train)
# ─────────────────────────────────────────────────────────────────────

def eval_3d_cnn(data: dict) -> dict:
    """
    Evaluate the multi-task 3D CNN.
    If a saved model exists, load it; otherwise train from scratch.
    """
    from model import build_model
    from train import train_model

    # Always train from scratch on the SAME data split for fair comparison
    print("  Training 3D CNN from scratch on the same data split ...")
    model = build_model(data["num_bands"], data["num_classes"])
    train_model(model, data)

    crop_pred_probs, health_pred_probs = model.predict(data["X_test"], verbose=0)

    crop_true  = _crop_labels_int(data["y_crop_test"])
    crop_pred  = np.argmax(crop_pred_probs, axis=1)
    crop_acc   = accuracy_score(crop_true, crop_pred)

    health_true = _health_labels_int(data["y_health_test"])
    health_pred = (health_pred_probs.flatten() >= 0.5).astype(int)
    health_acc  = accuracy_score(health_true, health_pred)

    return {"crop_acc": crop_acc, "health_acc": health_acc}


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  BENCHMARK — Model Comparison for Crop & Health Classification")
    print("=" * 65)

    # Load data (same split for every model)
    print("\n[1/5] Loading & preprocessing data ...")
    data = load_and_preprocess()

    results = {}

    # --- Random Forest ---
    print("\n[2/5] Training & evaluating Random Forest ...")
    results["Random Forest"] = train_eval_random_forest(data)
    print(f"       Crop: {results['Random Forest']['crop_acc']:.4f}  |  "
          f"Health: {results['Random Forest']['health_acc']:.4f}")

    # --- SVM ---
    print("\n[3/5] Training & evaluating SVM (RBF) ...")
    results["SVM (RBF)"] = train_eval_svm(data)
    print(f"       Crop: {results['SVM (RBF)']['crop_acc']:.4f}  |  "
          f"Health: {results['SVM (RBF)']['health_acc']:.4f}")

    # --- 1D CNN ---
    print("\n[4/5] Training & evaluating 1D CNN ...")
    results["1D CNN"] = train_eval_1d_cnn(data)
    print(f"       Crop: {results['1D CNN']['crop_acc']:.4f}  |  "
          f"Health: {results['1D CNN']['health_acc']:.4f}")

    # --- Our 3D CNN ---
    print("\n[5/5] Evaluating Multi-Task 3D CNN (Ours) ...")
    results["Multi-Task 3D CNN (Ours)"] = eval_3d_cnn(data)
    print(f"       Crop: {results['Multi-Task 3D CNN (Ours)']['crop_acc']:.4f}  |  "
          f"Health: {results['Multi-Task 3D CNN (Ours)']['health_acc']:.4f}")

    # ── Print comparison table ───────────────────────────────────────
    print("\n" + "=" * 65)
    print("  RESULTS — Model Comparison Table")
    print("=" * 65)

    header = f"{'Model':<30} {'Crop Acc.':<15} {'Health Acc.':<15}"
    print(header)
    print("-" * len(header))

    for name, metrics in results.items():
        marker = " **" if name == "Multi-Task 3D CNN (Ours)" else ""
        print(f"{name:<30} {metrics['crop_acc']*100:>6.2f}%        "
              f"{metrics['health_acc']*100:>6.2f}%{marker}")

    print("-" * len(header))

    # ── Print README-ready markdown table ────────────────────────────
    print("\n\nREADME-ready Markdown table (copy-paste):\n")
    print("| Model | Crop Classification Accuracy | Health Detection Accuracy |")
    print("|-------|------------------------------|---------------------------|")
    for name, metrics in results.items():
        crop_pct = f"{metrics['crop_acc']*100:.2f}%"
        health_pct = f"{metrics['health_acc']*100:.2f}%"
        if name == "Multi-Task 3D CNN (Ours)":
            print(f"| **{name}** | **{crop_pct}** | **{health_pct}** |")
        else:
            print(f"| {name} | {crop_pct} | {health_pct} |")

    print("\n[DONE] Benchmark complete.")


if __name__ == "__main__":
    main()
