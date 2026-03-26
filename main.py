"""
main.py
-------
Entry point that orchestrates the full pipeline:
  1. Download & preprocess data
  2. Build model
  3. Train with early stopping
  4. Evaluate on test set
  5. Save trained model
"""

import config
from data_loader import load_and_preprocess
from model import build_model
from train import train_model
from evaluate import evaluate_model


def main():
    print("=" * 60)
    print("  HYPERSPECTRAL 3D CNN  –  CROP & HEALTH CLASSIFICATION")
    print("=" * 60)

    # ── Step 1: Data ─────────────────────────────────────────────────
    print("\n>> Step 1 / 4  -- Loading & preprocessing data ...")
    data = load_and_preprocess()

    # ── Step 2: Model ────────────────────────────────────────────────
    print("\n>> Step 2 / 4  -- Building model ...")
    model = build_model(
        num_bands=data["num_bands"],
        num_classes=data["num_classes"],
    )
    model.summary(line_length=120)

    # ── Step 3: Train ────────────────────────────────────────────────
    print("\n>> Step 3 / 4  -- Training ...")
    train_model(model, data)

    # ── Step 4: Evaluate ─────────────────────────────────────────────
    print("\n>> Step 4 / 4  -- Evaluating ...")
    evaluate_model(model, data)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Model saved at: {config.MODEL_PATH}")
    print(f"  Run inference:  python inference.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
