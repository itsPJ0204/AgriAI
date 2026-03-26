"""
evaluate.py
-----------
Evaluate the trained multi-task 3D CNN on the test set.
Prints per-task accuracy, classification report, and confusion matrix.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def evaluate_model(model, data: dict):
    """
    Run evaluation on the test split and print metrics.

    Parameters
    ----------
    model : keras.Model – trained 3D CNN.
    data  : dict        – output of data_loader.load_and_preprocess().
    """

    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60 + "\n")

    # ── Keras built-in evaluation ────────────────────────────────────
    results = model.evaluate(
        data["X_test"],
        {
            "crop_output": data["y_crop_test"],
            "health_output": data["y_health_test"],
        },
        verbose=0,
    )

    metric_names = model.metrics_names
    print("Keras evaluation metrics:")
    for name, val in zip(metric_names, results):
        print(f"  {name:35s} : {val:.4f}")

    # ── Predictions ──────────────────────────────────────────────────
    crop_pred_probs, health_pred_probs = model.predict(data["X_test"], verbose=0)

    # Crop
    crop_true = np.argmax(data["y_crop_test"], axis=1)
    crop_pred = np.argmax(crop_pred_probs, axis=1)

    # Health
    health_true = data["y_health_test"].flatten().astype(int)
    health_pred = (health_pred_probs.flatten() >= 0.5).astype(int)

    # ── Crop classification report ───────────────────────────────────
    le = data["label_encoder"]
    target_names = [str(c) for c in le.classes_]

    print("\n-- Crop Classification Report --")
    all_labels = list(range(len(target_names)))
    print(classification_report(
        crop_true, crop_pred,
        labels=all_labels,
        target_names=target_names,
        zero_division=0,
    ))

    print("Crop Confusion Matrix:")
    cm_crop = confusion_matrix(crop_true, crop_pred, labels=all_labels)
    print(cm_crop)

    # ── Health classification report ─────────────────────────────────
    print("\n-- Health Classification Report --")
    print(classification_report(
        health_true, health_pred,
        labels=[0, 1],
        target_names=["Unhealthy", "Healthy"],
        zero_division=0,
    ))

    print("Health Confusion Matrix:")
    cm_health = confusion_matrix(health_true, health_pred)
    print(cm_health)

    # ── Summary ──────────────────────────────────────────────────────
    crop_acc   = accuracy_score(crop_true, crop_pred)
    health_acc = accuracy_score(health_true, health_pred)
    print(f"\n[OK] Crop accuracy   : {crop_acc:.4f}")
    print(f"[OK] Health accuracy : {health_acc:.4f}")
