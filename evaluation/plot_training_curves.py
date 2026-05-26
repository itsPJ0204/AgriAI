"""
plot_training_curves.py
-----------------------
Re-trains the 3D CNN model (or loads history if available) and generates 
high-quality, publication-ready training curves (Loss and Accuracy).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import load_and_preprocess
from model import build_model

def plot_history(history):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Total Loss
    axes[0].plot(history["loss"], label="Train Loss", lw=2)
    axes[0].plot(history["val_loss"], label="Val Loss", lw=2)
    axes[0].set_title("Total Loss", fontsize=14)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 2. Crop Accuracy
    axes[1].plot(history["crop_output_accuracy"], label="Train Acc", lw=2)
    axes[1].plot(history["val_crop_output_accuracy"], label="Val Acc", lw=2)
    axes[1].set_title("Crop Classification Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # 3. Health Accuracy
    axes[2].plot(history["health_output_accuracy"], label="Train Acc", lw=2)
    axes[2].plot(history["val_health_output_accuracy"], label="Val Acc", lw=2)
    axes[2].set_title("Health Detection Accuracy", fontsize=14)
    axes[2].set_xlabel("Epoch", fontsize=12)
    axes[2].set_ylabel("Accuracy", fontsize=12)
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(config.FIGURES_DIR, "training_curves.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved {out_path}")

def main():
    print("Loading data...")
    data = load_and_preprocess()
    
    print("Training 3D CNN model to capture history...")
    model = build_model(data["num_bands"], data["num_classes"])
    
    es = EarlyStopping(monitor="val_loss", patience=config.EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=0)
    
    hist = model.fit(
        data["X_train"],
        {"crop_output": data["y_crop_train"], "health_output": data["y_health_train"]},
        validation_data=(data["X_test"], {"crop_output": data["y_crop_test"], "health_output": data["y_health_test"]}),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[es],
        verbose=1
    )
    
    plot_history(hist.history)

if __name__ == "__main__":
    main()
