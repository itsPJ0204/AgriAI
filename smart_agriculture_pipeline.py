"""
smart_agriculture_pipeline.py
----------------------------
End-to-end smart agriculture inference pipeline for paddy fields.

Integrates:
- Hyperspectral 3D CNN (crop + health)
- MobileNetV2 image disease model
- RandomForest fertilizer recommendation

Usage:
    python smart_agriculture_pipeline.py

"""

import os
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

import config
from inference import HyperspectralPredictor

# --------------- Model paths --------------------------------------------------
HYPERSPECTRAL_MODEL_PATH = config.MODEL_PATH
DISEASE_MODEL_PATHS = [
    os.path.join(config.SAVED_MODEL_DIR, "rice_disease_resnet50_finetuned.h5"),
    os.path.join(config.SAVED_MODEL_DIR, "resnet50_best.h5"),
    os.path.join(config.SAVED_MODEL_DIR, "disease_model.keras"),
    os.path.join(config.SAVED_MODEL_DIR, "disease_model.best.keras"),
    os.path.join(config.SAVED_MODEL_DIR, "disease_model.h5"),
    os.path.join(config.SAVED_MODEL_DIR, "disease_model.best.h5"),
]
FERTILIZER_MODEL_PATH = os.path.join(config.SAVED_MODEL_DIR, "fertilizer_model.pkl")

# --------------- NDVI / NDRE --------------------------------------------------

def _safe_ratio(numerator: float, denominator: float, eps: float = 1e-8) -> float:
    if abs(denominator) < eps:
        return 0.0
    return float(numerator) / float(denominator)


def calculate_ndvi(nir: float, red: float) -> float:
    """Compute NDVI with zero-division safety."""
    return _safe_ratio(nir - red, nir + red)


def calculate_ndre(nir: float, rededge: float) -> float:
    """Compute NDRE with zero-division safety."""
    return _safe_ratio(nir - rededge, nir + rededge)


# --------------- Pesticide mapping -------------------------------------------
PESTICIDE_MAP = {
    "leaf blast": "Tricyclazole",
    "brown spot": "Mancozeb",
    "bacterial leaf blight": "Streptomycin + Copper",
    "sheath blight": "Validamycin",
    "leaf scald": "Carbendazim",
    "healthy": "No pesticide required",
}


def recommend_pesticide(disease_label: str) -> str:
    """Return pesticide recommendation for a disease label."""
    if not disease_label or not isinstance(disease_label, str):
        return "Unknown disease label"

    key = disease_label.strip().lower()
    if key in PESTICIDE_MAP:
        return PESTICIDE_MAP[key]

    # Fallback for close text
    for disease, pesticide in PESTICIDE_MAP.items():
        if disease in key:
            return pesticide

    return "No pesticide required"


# --------------- Model loaders -------------------------------------------------

def load_disease_model(model_path: str = None) -> tf.keras.Model:
    if model_path is None:
        model_path = next((path for path in DISEASE_MODEL_PATHS if os.path.exists(path)), None)

    if model_path is None or not os.path.exists(model_path):
        raise FileNotFoundError(f"Disease model not found in {DISEASE_MODEL_PATHS}")

    return tf.keras.models.load_model(model_path, compile=False)


def load_fertilizer_model(model_path: str = FERTILIZER_MODEL_PATH) -> Any:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Fertilizer model not found at {model_path}")
    with open(model_path, "rb") as f:
        return pickle.load(f)


# --------------- Data helpers --------------------------------------------------

def _resolve_spectral_bands(
    spectral_data: Union[np.ndarray, List[float], Dict[str, float]]
) -> Tuple[float, float, float]:
    """Extract the NIR, Red, RedEdge values from spectral data for index computation."""
    if isinstance(spectral_data, dict):
        keys = {k.lower(): v for k, v in spectral_data.items()}

        red = keys.get("red") or keys.get("x671")
        nir = keys.get("nir") or keys.get("x803")
        rededge = keys.get("rededge") or keys.get("x722")

        if red is None or nir is None or rededge is None:
            raise ValueError(
                "spectral_data dict must include red/nir/rededge or x671/x803/x722"
            )
        return float(nir), float(red), float(rededge)

    arr = np.asarray(spectral_data, dtype=np.float32).flatten()
    if arr.ndim != 1:
        raise ValueError("spectral_data must be 1D array-like or dict")

    if arr.size < 3:
        raise ValueError("spectral_data must contain at least 3 values for RED, NIR, REDEDGE")

    if arr.size == 3:
        red, nir, rededge = arr[0], arr[1], arr[2]
        return float(nir), float(red), float(rededge)

    if arr.size >= 131:
        red_idx = 54
        nir_idx = 80
        rededge_idx = 64
    else:
        red_idx = min(arr.size - 1, int(arr.size * 0.42))
        nin_idx = min(arr.size - 1, int(arr.size * 0.60))
        rededge_idx = min(arr.size - 1, int(arr.size * 0.46))
        nir_idx = nin_idx

    red = arr[red_idx]
    nir = arr[nir_idx]
    rededge = arr[rededge_idx]
    return float(nir), float(red), float(rededge)


def predict_disease(
    image_path: str,
    disease_model: Optional[tf.keras.Model] = None,
    class_names: Optional[List[str]] = None,
) -> Tuple[str, float]:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")

    if disease_model is None:
        disease_model = load_disease_model()

    img = image.load_img(image_path, target_size=(224, 224))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    preds = disease_model.predict(x, verbose=0)

    if preds.ndim == 1:
        # binary classification
        conf = float(preds[0])
        if conf >= 0.5:
            name = class_names[1] if class_names and len(class_names) == 2 else "diseased"
            return name, conf
        name = class_names[0] if class_names and len(class_names) == 2 else "healthy"
        return name, 1.0 - conf

    if preds.ndim == 2:
        probs = preds[0]
        idx = int(np.argmax(probs))
        confidence = float(np.max(probs))
        if class_names and len(class_names) == len(probs):
            disease_name = class_names[idx]
        else:
            disease_name = f"class_{idx}"
        return disease_name, confidence

    raise ValueError("Unsupported prediction output shape for disease model")


def predict_fertilizer(
    soil_data: Union[Dict[str, float], List[float], np.ndarray],
    fertilizer_model: Optional[Any] = None,
) -> str:
    if fertilizer_model is None:
        fertilizer_model = load_fertilizer_model()["model"]

    if isinstance(fertilizer_model, dict):
        model_obj = fertilizer_model.get("model")
        scaler = fertilizer_model.get("scaler")
        label_encoder = fertilizer_model.get("label_encoder")
        crop_encoder = fertilizer_model.get("crop_encoder")
        feature_columns = fertilizer_model.get("feature_columns", ["N", "P", "K"])
    else:
        model_obj = fertilizer_model
        scaler = None
        label_encoder = None
        crop_encoder = None
        feature_columns = ["N", "P", "K"]

    soil_keys = {}
    crop_value = None
    if isinstance(soil_data, dict):
        soil_keys = {k.lower(): v for k, v in soil_data.items()}
        crop_value = soil_keys.get("crop") or soil_keys.get("crop type")

    features = []
    for col in feature_columns:
        key = col.lower()
        if key == "n":
            features.append(float(soil_keys.get("n", 0.0)))
        elif key == "p":
            features.append(float(soil_keys.get("p", 0.0)))
        elif key == "k":
            features.append(float(soil_keys.get("k", 0.0)))
        elif key in {"crop", "crop type"}:
            if crop_value is None:
                features.append(0.0)
            elif crop_encoder is not None:
                try:
                    features.append(float(crop_encoder.transform([crop_value])[0]))
                except Exception:
                    features.append(0.0)
            else:
                features.append(0.0)
        else:
            features.append(float(soil_keys.get(key, 0.0)))

    X = np.array([features], dtype=np.float32)
    if scaler is not None:
        X = scaler.transform(X)

    prediction = model_obj.predict(X)

    if hasattr(prediction, "shape") and prediction.ndim == 2:
        fertilizer_idx = int(np.argmax(prediction[0]))
        if label_encoder is not None:
            return str(label_encoder.inverse_transform([fertilizer_idx])[0])
        return str(np.argmax(prediction[0]))

    if hasattr(prediction, "item"):
        return str(prediction.item())
    if isinstance(prediction, (list, np.ndarray)) and len(prediction) > 0:
        return str(prediction[0])
    return str(prediction)


# --------------- Main pipeline ------------------------------------------------

def predict_agriculture(
    spectral_data: Union[np.ndarray, List[float], Dict[str, float]],
    image_path: str,
    soil_data: Union[Dict[str, float], List[float], np.ndarray],
    hyperspectral_predictor: Optional[HyperspectralPredictor] = None,
    disease_model: Optional[tf.keras.Model] = None,
    fertilizer_model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the full smart agriculture pipeline and return a summary dict."""
    if hyperspectral_predictor is None:
        hyperspectral_predictor = HyperspectralPredictor(HYPERSPECTRAL_MODEL_PATH)

    crop_health = hyperspectral_predictor.predict(np.array(spectral_data, dtype=np.float32))

    crop_label = crop_health["crop_label"][0]
    health_label = crop_health["health_label"][0]

    nir_value, red_value, rededge_value = _resolve_spectral_bands(spectral_data)
    ndvi_score = calculate_ndvi(nir_value, red_value)
    ndre_score = calculate_ndre(nir_value, rededge_value)

    disease_label, disease_confidence = predict_disease(
        image_path, disease_model=disease_model
    )

    # fertilizer model may use computed indices or pre-computed soil values
    soil_dict = None
    if isinstance(soil_data, dict):
        soil_dict = soil_data.copy()
        soil_dict.setdefault("ndvi", ndvi_score)
        soil_dict.setdefault("ndre", ndre_score)
    else:
        # If list-like, augment by building dict for user clarity
        soil_dict = {
            "N": float(soil_data[0]) if len(soil_data) > 0 else None,
            "P": float(soil_data[1]) if len(soil_data) > 1 else None,
            "K": float(soil_data[2]) if len(soil_data) > 2 else None,
            "ndvi": ndvi_score,
            "ndre": ndre_score,
            "moisture": float(soil_data[5]) if len(soil_data) > 5 else None,
        }

    fertilizer_label = predict_fertilizer(soil_dict, fertilizer_model=fertilizer_model)
    pesticide_label = recommend_pesticide(disease_label)

    return {
        "crop": str(crop_label),
        "health": str(health_label),
        "disease": str(disease_label),
        "disease_confidence": float(disease_confidence),
        "ndvi": float(ndvi_score),
        "ndre": float(ndre_score),
        "fertilizer": fertilizer_label,
        "pesticide": pesticide_label,
    }


# --------------- CLI test block --------------------------------------------
if __name__ == "__main__":
    print("\n[INFO] Running smart agriculture pipeline sample execution\n")

    sample_spectral = np.linspace(0.02, 0.98, 131, dtype=np.float32)
    sample_image_path = os.path.join(config.PROJECT_DIR, "sample_leaf.jpg")

    sample_soil = {
        "N": 30.0,
        "P": 6.5,
        "K": 22.0,
        "moisture": 0.42,
        # NDVI and NDRE are optional if pipeline computes them
        # "ndvi": 0.45,
        # "ndre": 0.27,
    }

    try:
        result = predict_agriculture(
            spectral_data=sample_spectral,
            image_path=sample_image_path,
            soil_data=sample_soil,
        )

        print("=== Agriculture Prediction Result ===")
        for key, value in result.items():
            print(f"{key.title():<18}: {value}")

    except FileNotFoundError as e:
        print("[ERROR]", e)
        print("Ensure model files exist in saved_model/ and the image file exists.")
    except ValueError as e:
        print("[ERROR] Invalid input:", e)
    except Exception as e:
        print("[ERROR] Unexpected error:", type(e).__name__, e)
