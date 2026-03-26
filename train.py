"""
train.py
--------
Training loop for the multi-task 3D CNN.
Includes early stopping, history plotting, and model persistence.
"""

import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping

import config


def train_model(model, data: dict) -> dict:
    """
    Train the model and save it to disk.

    Parameters
    ----------
    model : keras.Model – compiled 3D CNN.
    data  : dict        – output of data_loader.load_and_preprocess().

    Returns
    -------
    history : dict – training history (loss & metrics per epoch).
    """

    # ── Callbacks ────────────────────────────────────────────────────
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOP_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    # ── Fit ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING START")
    print("=" * 60 + "\n")

    history = model.fit(
        data["X_train"],
        {
            "crop_output": data["y_crop_train"],
            "health_output": data["y_health_train"],
        },
        validation_data=(
            data["X_test"],
            {
                "crop_output": data["y_crop_test"],
                "health_output": data["y_health_test"],
            },
        ),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1,
    )

    # ── Save model ───────────────────────────────────────────────────
    os.makedirs(config.SAVED_MODEL_DIR, exist_ok=True)
    model.save(config.MODEL_PATH)
    print(f"\n[INFO] Model saved -> {config.MODEL_PATH}")

    # ── Plot training history ────────────────────────────────────────
    _plot_history(history.history)

    return history.history


def _plot_history(history: dict):
    """Save loss & accuracy curves to disk."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---------- Total loss ----------
    axes[0, 0].plot(history["loss"], label="Train Loss")
    axes[0, 0].plot(history["val_loss"], label="Val Loss")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # ---------- Crop loss ----------
    axes[0, 1].plot(history["crop_output_loss"], label="Train")
    axes[0, 1].plot(history["val_crop_output_loss"], label="Val")
    axes[0, 1].set_title("Crop Classification Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # ---------- Crop accuracy ----------
    axes[1, 0].plot(history["crop_output_accuracy"], label="Train")
    axes[1, 0].plot(history["val_crop_output_accuracy"], label="Val")
    axes[1, 0].set_title("Crop Classification Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # ---------- Health accuracy ----------
    axes[1, 1].plot(history["health_output_accuracy"], label="Train")
    axes[1, 1].plot(history["val_health_output_accuracy"], label="Val")
    axes[1, 1].set_title("Health Classification Accuracy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.HISTORY_PLOT, dpi=150)
    plt.close()
    print(f"[INFO] Training history plot saved -> {config.HISTORY_PLOT}")
