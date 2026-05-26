"""
plot_confusion_matrices.py
--------------------------
Generates publication-quality confusion matrix heatmaps for the 3D CNN model
(Crop Classification and Health Detection tasks).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import load_and_preprocess

def plot_cm(cm, labels, title, filename, cmap="Blues", normalize=False):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap,
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Percentage' if normalize else 'Count'},
                square=True, annot_kws={"size": 12})
    plt.title(title, fontsize=14, pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(config.FIGURES_DIR, filename)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved {out_path}")

def main():
    print("Loading test data...")
    data = load_and_preprocess()
    
    if not os.path.exists(config.MODEL_PATH):
        print(f"[ERROR] Model not found at {config.MODEL_PATH}. Train it first.")
        return
        
    print("Loading 3D CNN model...")
    model = load_model(config.MODEL_PATH)
    
    print("Generating predictions...")
    c_prob, h_prob = model.predict(data["X_test"], verbose=0)
    
    crop_true = np.argmax(data["y_crop_test"], axis=1)
    crop_pred = np.argmax(c_prob, axis=1)
    
    health_true = data["y_health_test"].flatten().astype(int)
    health_pred = (h_prob.flatten() >= 0.5).astype(int)
    
    crop_labels = [str(c) for c in data["label_encoder"].classes_]
    health_labels = ["Unhealthy", "Healthy"]
    
    # Raw Counts
    cm_crop = confusion_matrix(crop_true, crop_pred)
    plot_cm(cm_crop, crop_labels, "Crop Classification Confusion Matrix", "cm_crop_counts.png")
    
    cm_health = confusion_matrix(health_true, health_pred)
    plot_cm(cm_health, health_labels, "Health Detection Confusion Matrix", "cm_health_counts.png")
    
    # Normalized
    plot_cm(cm_crop, crop_labels, "Crop Classification (Normalized)", "cm_crop_normalized.png", normalize=True)
    plot_cm(cm_health, health_labels, "Health Detection (Normalized)", "cm_health_normalized.png", normalize=True)

if __name__ == "__main__":
    main()
