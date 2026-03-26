"""
inference.py
------------
Load the saved 3D CNN model and run inference on new hyperspectral data.
Can be used as a standalone script or imported as a module.

Usage (standalone)
──────────────────
    python inference.py
    # Runs a demo prediction on a random spectral vector.

Usage (imported)
────────────────
    from inference import HyperspectralPredictor
    predictor = HyperspectralPredictor()
    result = predictor.predict(spectral_array)
"""

import os
import pickle
import numpy as np
import tensorflow as tf

import config


class HyperspectralPredictor:
    """
    Wraps the saved model, scaler, and label encoder for easy inference.
    """

    def __init__(self, model_path: str = None):
        model_path = model_path or config.MODEL_PATH

        # ── Load model ───────────────────────────────────────────────
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Train first with `python main.py`."
            )
        self.model = tf.keras.models.load_model(model_path)
        print(f"[INFO] Model loaded from {model_path}")

        # ── Load scaler ──────────────────────────────────────────────
        with open(config.SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
        print(f"[INFO] Scaler loaded from {config.SCALER_PATH}")

        # ── Load label encoder ───────────────────────────────────────
        with open(config.LABEL_ENCODER_PATH, "rb") as f:
            self.label_encoder = pickle.load(f)
        print(f"[INFO] LabelEncoder loaded from {config.LABEL_ENCODER_PATH}")

    def predict(self, spectral_values: np.ndarray) -> dict:
        """
        Predict crop type and health from a spectral reflectance vector.

        Parameters
        ----------
        spectral_values : np.ndarray
            1-D array of shape (num_bands,) or 2-D array (N, num_bands).

        Returns
        -------
        dict with keys:
            crop_label   – predicted crop name(s)
            crop_probs   – softmax probabilities
            health_label – "Healthy" / "Unhealthy"
            health_prob  – sigmoid probability
        """

        # Ensure 2-D
        if spectral_values.ndim == 1:
            spectral_values = spectral_values.reshape(1, -1)

        # Normalise
        X = self.scaler.transform(spectral_values.astype(np.float32))

        # Reshape to (N, 1, 1, bands, 1)
        num_bands = X.shape[1]
        X = X.reshape(-1, config.PATCH_HEIGHT, config.PATCH_WIDTH, num_bands, 1)

        # Predict
        crop_probs, health_probs = self.model.predict(X, verbose=0)

        # Decode
        crop_indices = np.argmax(crop_probs, axis=1)
        crop_labels  = self.label_encoder.inverse_transform(crop_indices)
        health_labels = np.where(
            health_probs.flatten() >= 0.5, "Healthy", "Unhealthy"
        )

        return {
            "crop_label": crop_labels,
            "crop_probs": crop_probs,
            "health_label": health_labels,
            "health_prob": health_probs.flatten(),
        }


# ─────────────────────────────────────────────────────────────────────
# Demo: predict on a random spectral vector
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    predictor = HyperspectralPredictor()

    # Create a dummy spectral vector with the expected number of bands
    expected_bands = predictor.scaler.n_features_in_
    print(f"\n[DEMO] Generating random spectral vector with {expected_bands} bands …")
    dummy_input = np.random.rand(expected_bands).astype(np.float32)

    result = predictor.predict(dummy_input)

    print(f"\n  Predicted crop   : {result['crop_label'][0]}")
    print(f"  Crop confidence  : {result['crop_probs'][0].max():.4f}")
    print(f"  Health status    : {result['health_label'][0]}")
    print(f"  Health confidence: {result['health_prob'][0]:.4f}")
