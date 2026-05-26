"""
plot_roc_curves.py
------------------
Plots ROC curves and computes AUC for the 3D CNN model.
Produces separate figures for binary Health Detection and multiclass Crop Classification (One-vs-Rest).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import load_and_preprocess

def plot_health_roc(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Health Detection (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Plant Health Detection', fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(config.FIGURES_DIR, "roc_health.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved {out_path}")

def plot_crop_roc(y_true_onehot, y_prob, crop_labels):
    n_classes = len(crop_labels)
    plt.figure(figsize=(9, 7))
    
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    
    for i, color in zip(range(n_classes), colors):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{crop_labels[i]} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Crop Classification (One-vs-Rest)', fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    
    out_path = os.path.join(config.FIGURES_DIR, "roc_crop.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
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
    
    health_true = data["y_health_test"].flatten()
    health_prob = h_prob.flatten()
    
    crop_true_oh = data["y_crop_test"]
    crop_labels = [str(c) for c in data["label_encoder"].classes_]
    
    plot_health_roc(health_true, health_prob)
    plot_crop_roc(crop_true_oh, c_prob, crop_labels)

if __name__ == "__main__":
    main()
