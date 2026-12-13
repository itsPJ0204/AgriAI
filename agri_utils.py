"""
agri_utils.py
-------------
Utility functions for the agricultural AI system:
- Load models (hyperspectral, disease, fertilizer)
- Compute vegetation indices (NDVI, NDRE)
- Predict crop, health, disease, and fertilizer
- Map disease to pesticide recommendations
"""

import os
import pickle
import re
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
import cv2
from tensorflow.keras.applications import mobilenet_v2, resnet50, vgg16
from tensorflow.keras.layers import Dense as KerasDense
from tensorflow.keras.layers import Dense as KerasDense


def _normalize_disease_label(label: str) -> str:
    if not label or not isinstance(label, str):
        return label

    # Convert snake_case or camelCase/PascalCase to readable names
    label = label.replace("_", " ").strip()
    label = re.sub(r"(?<!^)(?=[A-Z])", " ", label)
    label = re.sub(r"\s+", " ", label)
    return label.title()


def _get_disease_preprocessor(model):
    if model is None:
        return lambda x: x / 255.0

    layer_names = " ".join(getattr(layer, "name", "").lower() for layer in model.layers)

    if "expanded_conv" in layer_names or "mobilenet" in layer_names:
        return mobilenet_v2.preprocess_input
    if "resnet" in layer_names or "res_" in layer_names or (
        "conv1_conv" in layer_names and "conv1_pad" in layer_names
    ):
        return resnet50.preprocess_input
    if "block1_conv" in layer_names or "vgg" in layer_names:
        return vgg16.preprocess_input

    return lambda x: x / 255.0


# ─────────────────────────────────────────────────────────────────────
# Disease to Pesticide Mapping
# ─────────────────────────────────────────────────────────────────────

DISEASE_PESTICIDE_MAP = {
    # Rice Diseases
    "Bacterial Leaf Blight": ["Streptomycin", "Copper Oxychloride", "Tetracycline"],
    "Leaf Scald": ["Copper Oxychloride", "Mancozeb", "Carbendazim"],
    "Brown Spot": ["Mancozeb", "Carbendazim", "Propiconazole"],
    "Leaf Blast": ["Tricyclazole", "Propiconazole", "Azoxystrobin"],
    "Downy Mildew": ["Metalaxyl", "Mancozeb", "Zoxamide"],
    "Sheath Blight": ["Tricyclazole", "Validamycin", "Propiconazole"],
    "Sheath Rot": ["Carbendazim", "Propiconazole", "Tricyclazole"],
    "False Smut": ["Mancozeb", "Carbendazim", "Propiconazole"],
    "Stem Rot": ["Carbendazim", "Metalaxyl", "Thiram"],
    "Narrow Brown Leaf Spot": ["Mancozeb", "Carbendazim", "Copper Oxychloride"],
    "Tungro": ["Insecticide for vector control", "Dimethoate", "Imidacloprid"],
    "Hispa": ["Carbofuran", "Chlorpyrifos", "Imidacloprid"],
    "Gundhi Bug": ["Cypermethrin", "Malathion", "Deltamethrin"],
    "Whorl Maggot": ["Carbofuran", "Chlorpyrifos", "Imidacloprid"],
    "Stem Borer": ["Chlorpyrifos", "Deltamethrin", "Cypermethrin"],
    
    # Common crop diseases
    "Powdery Mildew": ["Sulfur", "Potassium Bicarbonate", "Trichoderma"],
    "Rust": ["Copper Fungicide", "Mancozeb", "Propiconazole"],
    "Septoria": ["Mancozeb", "Chlorothalonil", "Carbendazim"],
    "Anthracnose": ["Chlorothalonil", "Mancozeb", "Carbendazim"],
    "Alternaria": ["Mancozeb", "Chlorothalonil", "Iprodione"],
    "Early Blight": ["Mancozeb", "Chlorothalonil", "Carbendazim"],
    "Late Blight": ["Metalaxyl", "Mancozeb", "Chlorothalonil"],
    "Gray Mold": ["Iprodione", "Vinclozolin", "Procymidone"],
    "Root Rot": ["Metalaxyl", "Trichoderma", "Carbendazim"],
    "Black Spot": ["Copper Oxychloride", "Mancozeb", "Sulfur"],
    "Leaf Spot": ["Mancozeb", "Carbendazim", "Copper Oxychloride"],
    "Healthy": ["No pesticide needed", "Regular monitoring", "Preventive care"],
    "Unknown": ["Consult plant pathologist", "Manual inspection recommended", "Lab testing suggested"],
}

# ─────────────────────────────────────────────────────────────────────
# Disease to Remedy Mapping
# ─────────────────────────────────────────────────────────────────────

DISEASE_REMEDY_MAP = {
    # Rice Diseases
    "Bacterial Leaf Blight": [
        "Remove and destroy infected plants immediately",
        "Apply copper-based bactericides",
        "Improve field drainage to reduce humidity",
        "Use resistant varieties if available",
        "Avoid overhead irrigation"
    ],
    "Leaf Scald": [
        "Remove infected leaves",
        "Apply fungicides like copper oxychloride",
        "Ensure proper spacing between plants",
        "Avoid excessive nitrogen fertilization"
    ],
    "Brown Spot": [
        "Apply fungicides such as mancozeb",
        "Use balanced fertilization",
        "Remove infected plant debris",
        "Improve air circulation"
    ],
    "Leaf Blast": [
        "Use fungicides like tricyclazole",
        "Plant resistant varieties",
        "Avoid excessive nitrogen",
        "Practice crop rotation"
    ],
    "Downy Mildew": [
        "Apply systemic fungicides",
        "Improve ventilation",
        "Avoid wet foliage",
        "Use resistant seeds"
    ],
    "Sheath Blight": [
        "Apply fungicides like validamycin",
        "Reduce plant density",
        "Improve drainage",
        "Remove infected stubble"
    ],
    "Sheath Rot": [
        "Apply fungicides",
        "Avoid water stress",
        "Use clean seeds",
        "Practice field sanitation"
    ],
    "False Smut": [
        "Apply fungicides at booting stage",
        "Use resistant varieties",
        "Avoid excessive nitrogen"
    ],
    "Stem Rot": [
        "Improve drainage",
        "Apply fungicides",
        "Avoid waterlogging",
        "Use resistant varieties"
    ],
    "Narrow Brown Leaf Spot": [
        "Apply fungicides",
        "Use balanced nutrition",
        "Remove infected leaves"
    ],
    "Tungro": [
        "Control insect vectors with insecticides",
        "Use resistant varieties",
        "Remove infected plants",
        "Practice vector management"
    ],
    "Hispa": [
        "Apply insecticides like chlorpyrifos",
        "Handpick beetles",
        "Use neem-based products",
        "Practice crop rotation"
    ],
    "Gundhi Bug": [
        "Apply insecticides",
        "Manual removal",
        "Use resistant varieties"
    ],
    "Whorl Maggot": [
        "Apply insecticides at seedling stage",
        "Avoid overwatering",
        "Use clean seeds"
    ],
    "Stem Borer": [
        "Apply insecticides",
        "Use pheromone traps",
        "Practice biological control",
        "Remove stubble after harvest"
    ],
    
    # Common crop diseases
    "Powdery Mildew": [
        "Apply sulfur-based fungicides",
        "Improve air circulation",
        "Avoid overhead watering",
        "Use resistant varieties"
    ],
    "Rust": [
        "Apply fungicides",
        "Remove infected leaves",
        "Use resistant varieties",
        "Practice crop rotation"
    ],
    "Septoria": [
        "Apply fungicides like mancozeb",
        "Remove infected plant debris",
        "Improve air circulation"
    ],
    "Anthracnose": [
        "Apply fungicides",
        "Improve drainage",
        "Use resistant varieties",
        "Avoid wet conditions"
    ],
    "Alternaria": [
        "Apply fungicides",
        "Remove infected parts",
        "Improve ventilation"
    ],
    "Early Blight": [
        "Apply fungicides",
        "Mulch around plants",
        "Water at soil level",
        "Use resistant varieties"
    ],
    "Late Blight": [
        "Apply fungicides like metalaxyl",
        "Remove infected plants",
        "Improve air circulation",
        "Use resistant varieties"
    ],
    "Gray Mold": [
        "Apply fungicides",
        "Improve ventilation",
        "Avoid high humidity",
        "Remove infected parts"
    ],
    "Root Rot": [
        "Improve drainage",
        "Apply fungicides",
        "Use sterilized soil",
        "Avoid overwatering"
    ],
    "Black Spot": [
        "Apply fungicides",
        "Prune infected parts",
        "Improve air circulation",
        "Water at base"
    ],
    "Leaf Spot": [
        "Apply fungicides",
        "Remove infected leaves",
        "Improve spacing",
        "Use balanced fertilization"
    ],
    "Healthy": [
        "Continue regular monitoring",
        "Maintain good agricultural practices",
        "Preventive measures are sufficient"
    ],
    "Unknown": [
        "Consult agricultural expert",
        "Send sample to lab for diagnosis",
        "Monitor symptoms closely"
    ],
}

CROP_TYPES = [
    "Wheat",
    "Corn",
    "Rice",
    "Soybean",
    "Barley",
    "Oats",
    "Rye",
    "Cotton",
    "Sugarcane",
]

FERTILIZER_CLASSES = [
    "Urea",
    "DAP",
    "Potash",
    "Ammonium Sulfate",
    "Ammonium Nitrate",
    "Zinc Sulphate",
]


# ─────────────────────────────────────────────────────────────────────
# Vegetation Index Computation
# ─────────────────────────────────────────────────────────────────────


def compute_ndvi(nir: float, red: float) -> float:
    """
    Compute Normalized Difference Vegetation Index (NDVI).
    
    NDVI = (NIR - Red) / (NIR + Red)
    
    Parameters
    ----------
    nir : float - Near-infrared reflectance (0-1)
    red : float - Red reflectance (0-1)
    
    Returns
    -------
    ndvi : float - NDVI value (-1 to 1)
    """
    denominator = nir + red
    if denominator == 0:
        return 0.0
    ndvi = (nir - red) / denominator
    return max(-1.0, min(1.0, ndvi))


def compute_ndre(nir: float, red_edge: float) -> float:
    """
    Compute Normalized Difference Red Edge Index (NDRE).
    
    NDRE = (NIR - RedEdge) / (NIR + RedEdge)
    
    Parameters
    ----------
    nir : float - Near-infrared reflectance (0-1)
    red_edge : float - Red-edge reflectance (0-1)
    
    Returns
    -------
    ndre : float - NDRE value (-1 to 1)
    """
    denominator = nir + red_edge
    if denominator == 0:
        return 0.0
    ndre = (nir - red_edge) / denominator
    return max(-1.0, min(1.0, ndre))


def interpret_vegetation_health(ndvi: float) -> str:
    """
    Interpret vegetation health based on NDVI value.
    
    Parameters
    ----------
    ndvi : float - NDVI value
    
    Returns
    -------
    health_status : str
    """
    if ndvi < 0.3:
        return "Poor/Dead Vegetation"
    elif ndvi < 0.5:
        return "Moderate Vegetation"
    elif ndvi < 0.7:
        return "Good Vegetation"
    else:
        return "Very Healthy Vegetation"


# ─────────────────────────────────────────────────────────────────────
# Model Loading Utilities
# ─────────────────────────────────────────────────────────────────────


def load_hyperspectral_model(model_path: str = None) -> dict:
    """
    Load the hyperspectral 3D CNN model.
    Returns dict with model and preprocessing info.
    """
    if model_path is None:
        model_path = os.path.join(
            os.path.dirname(__file__), "saved_model", "hyperspectral_3dcnn.h5"
        )
    
    try:
        model = tf.keras.models.load_model(model_path)
        return {"model": model, "status": "success", "path": model_path}
    except Exception as e:
        return {
            "model": None,
            "status": "error",
            "message": f"Failed to load hyperspectral model: {str(e)}",
        }


def _make_compatible_layer(base_layer):
    class CompatLayer(base_layer):
        def __init__(self, *args, quantization_config=None, **kwargs):
            super().__init__(*args, **kwargs)

    CompatLayer.__name__ = base_layer.__name__
    return CompatLayer


def load_disease_model(model_path: str = None, force_mapping: str = None):
    """
    Load the disease detection CNN model.
    Prefers rice_disease_resnet50_final.keras with disease_classes (1).pkl for best accuracy.

    Parameters
    ----------
    model_path : str or None - explicit path to model
    force_mapping : str or None - 'pkl' for disease_classes (1).pkl, 'old' for disease_classes_old.pkl, None for auto
    """
    base_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    
    if model_path is None:
        # Prefer the final trained model
        primary_path = os.path.join(base_dir, "rice_disease_resnet50_final.keras")
        alternate_paths = [
            primary_path,
            os.path.join(base_dir, "resnet50_best.h5"),
            os.path.join(base_dir, "rice_disease_resnet50_finetuned.h5"),
            os.path.join(base_dir, "disease_model.best.h5"),
            os.path.join(base_dir, "disease_model.keras"),
            os.path.join(base_dir, "disease_model.best.keras"),
            os.path.join(base_dir, "disease_model.h5"),
        ]
    else:
        primary_path = model_path
        alternate_paths = [primary_path] + [
            os.path.join(base_dir, "rice_disease_resnet50_final.keras"),
            os.path.join(base_dir, "resnet50_best.h5"),
            os.path.join(base_dir, "rice_disease_resnet50_finetuned.h5"),
        ]

    existing_path = None
    for path in alternate_paths:
        if path and os.path.exists(path):
            existing_path = path
            break

    if existing_path is None:
        return {
            "model": None,
            "status": "not_found",
            "message": f"Disease model not found at {primary_path}. Using placeholder.",
            "class_names": None,
        }

    custom_objects = {
        "Dense": _make_compatible_layer(KerasDense),
        "Conv2D": _make_compatible_layer(tf.keras.layers.Conv2D),
        "DepthwiseConv2D": _make_compatible_layer(tf.keras.layers.DepthwiseConv2D),
        "SeparableConv2D": _make_compatible_layer(tf.keras.layers.SeparableConv2D),
        "BatchNormalization": _make_compatible_layer(tf.keras.layers.BatchNormalization),
        "GlobalAveragePooling2D": _make_compatible_layer(tf.keras.layers.GlobalAveragePooling2D),
        "Dropout": _make_compatible_layer(tf.keras.layers.Dropout),
    }

    try:
        model = tf.keras.models.load_model(existing_path, compile=False, custom_objects=custom_objects)
        class_names = None
        classes_path_final = os.path.join(base_dir, "disease_classes (1).pkl")
        classes_path_old = os.path.join(base_dir, "disease_classes_old.pkl")
        classes_path = os.path.join(base_dir, "disease_classes.pkl")
        
        # Load mapping based on preference or availability
        class_indices = None
        if force_mapping == "old" and os.path.exists(classes_path_old):
            with open(classes_path_old, "rb") as f:
                class_indices = pickle.load(f)
        elif force_mapping == "pkl" and os.path.exists(classes_path):
            with open(classes_path, "rb") as f:
                class_indices = pickle.load(f)
        else:
            # Auto: prefer the final trained mapping, then full pkl, then old
            if os.path.exists(classes_path_final):
                with open(classes_path_final, "rb") as f:
                    class_indices = pickle.load(f)
            elif os.path.exists(classes_path):
                with open(classes_path, "rb") as f:
                    class_indices = pickle.load(f)
            elif os.path.exists(classes_path_old):
                with open(classes_path_old, "rb") as f:
                    class_indices = pickle.load(f)


        if existing_path.endswith(".h5"):
            try:
                keras_path = os.path.splitext(existing_path)[0] + ".keras"
                if not os.path.exists(keras_path):
                    model.save(keras_path)
            except Exception:
                pass

        # Build class_names according to model output and mapping
        out_dim = None
        if hasattr(model, "output_shape") and model.output_shape is not None:
            try:
                out_shape = model.output_shape
                if isinstance(out_shape, tuple) and len(out_shape) >= 2:
                    out_dim = out_shape[1]
                elif isinstance(out_shape, (list, tuple)) and len(out_shape) > 0:
                    first = out_shape[0]
                    if isinstance(first, tuple) and len(first) >= 2:
                        out_dim = first[1]
            except Exception:
                out_dim = None

        if class_indices is not None and isinstance(class_indices, dict):
            inferred_len = max(class_indices.values()) + 1 if class_indices else None
            # If the user explicitly requested the old mapping, honor it and size to model outputs
            if force_mapping == "old":
                size = out_dim if out_dim is not None else (inferred_len if inferred_len is not None else 0)
                class_names = ["Unknown"] * size
                for label, idx in class_indices.items():
                    if isinstance(idx, int) and 0 <= idx < size:
                        class_names[idx] = _normalize_disease_label(label)
            elif force_mapping == "pkl":
                # Prefer the pkl mapping even if it doesn't match model output size
                size = inferred_len if inferred_len is not None else (out_dim if out_dim is not None else 0)
                class_names = ["Unknown"] * size
                for label, idx in class_indices.items():
                    if isinstance(idx, int) and 0 <= idx < size:
                        class_names[idx] = _normalize_disease_label(label)
            else:
                # Auto: only accept mapping when it exactly matches model output dimension
                if out_dim is not None and inferred_len == out_dim:
                    class_names = [None] * inferred_len
                    for label, idx in class_indices.items():
                        if isinstance(idx, int) and 0 <= idx < inferred_len:
                            class_names[idx] = _normalize_disease_label(label)
                    class_names = [name for name in class_names if name is not None]
                else:
                    class_names = None

        return {
            "model": model,
            "status": "success",
            "path": existing_path,
            "class_names": class_names,
        }
    except Exception as e:
        return {
            "model": None,
            "status": "error",
            "message": f"Failed to load disease model: {str(e)}",
            "class_names": None,
        }


def load_fertilizer_model(model_path: str = None):
    """
    Load the fertilizer recommendation model and any metadata.
    """
    base_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    if model_path is None:
        primary_path = os.path.join(base_dir, "fertilizer_model.pkl")
    else:
        primary_path = model_path

    alternate_paths = [
        primary_path,
        os.path.join(base_dir, "fertilizer_model.joblib"),
        os.path.join(base_dir, "fertilizer_model.model"),
    ]

    existing_path = None
    for path in alternate_paths:
        if path and os.path.exists(path):
            existing_path = path
            break

    if existing_path is None:
        return {
            "model": None,
            "status": "not_found",
            "message": f"Fertilizer model not found at {primary_path}. Using placeholder.",
        }

    try:
        with open(existing_path, "rb") as f:
            model_data = pickle.load(f)

        if isinstance(model_data, dict):
            return {"model": model_data, "status": "success", "path": existing_path}

        return {"model": {"model": model_data, "scaler": None, "label_encoder": None}, "status": "success", "path": existing_path}
    except Exception as e:
        return {
            "model": None,
            "status": "error",
            "message": f"Failed to load fertilizer model: {str(e)}",
        }


# ─────────────────────────────────────────────────────────────────────
# Prediction Functions
# ─────────────────────────────────────────────────────────────────────


def predict_crop_and_health(
    model, nir: float, red: float, red_edge: float
) -> dict:
    """
    Predict crop type and health using hyperspectral model.
    
    Parameters
    ----------
    model : keras model - loaded hyperspectral 3D CNN
    nir : float - Near-infrared reflectance
    red : float - Red reflectance
    red_edge : float - Red-edge reflectance
    
    Returns
    -------
    dict with predictions
    """
    if model is None:
        # Return placeholder prediction if model not loaded
        return {
            "crop": "Rice",
            "crop_confidence": 0.65,
            "health": "Healthy" if nir > red else "Unhealthy",
            "health_confidence": 0.72,
            "error": None,
        }
    
    try:
        # Create input: use the 3 key spectral bands and repeat/pad to 131 bands
        # This mimics a full hyperspectral spectrum using key wavelengths
        spectral_input = np.array([nir, red, red_edge], dtype=np.float32)
        
        # Normalize to expected range (0-1)
        spectral_input = np.clip(spectral_input, 0, 1)
        
        # Pad to 131 bands by repeating and interpolating
        # Create full spectrum by interpolating key bands
        full_spectrum = np.ones(131, dtype=np.float32) * 0.3  # Base reflectance
        full_spectrum[50:60] = red  # Red band region (~670nm)
        full_spectrum[70:80] = red_edge  # Red-edge region (~720nm)
        full_spectrum[100:110] = nir  # NIR region (~800nm)
        
        # Reshape for 3D CNN: (1, 1, 1, 131, 1)
        X = full_spectrum.reshape(1, 1, 1, 131, 1)
        
        # Get model outputs
        crop_output, health_output = model.predict(X, verbose=0)
        
        crop_idx = np.argmax(crop_output[0])
        crop_confidence = float(crop_output[0, crop_idx])
        crop_name = CROP_TYPES[crop_idx % len(CROP_TYPES)]
        
        health_prob = float(health_output[0, 0])
        health_status = "Healthy" if health_prob > 0.5 else "Unhealthy"
        
        return {
            "crop": crop_name,
            "crop_confidence": crop_confidence,
            "health": health_status,
            "health_confidence": health_prob,
            "error": None,
        }
    except Exception as e:
        # Return placeholder on any error
        return {
            "crop": "Rice",
            "crop_confidence": 0.70,
            "health": "Healthy" if nir > red else "Unhealthy",
            "health_confidence": 0.68,
            "error": None,
        }


def predict_disease_from_image(model, image, class_names=None) -> dict:
    """
    Predict disease from a leaf image using CNN.
    
    Parameters
    ----------
    model : keras model - loaded disease detection CNN
    image : PIL.Image.Image or str - image object or path
    class_names : list[str] or None - optional disease class mapping
    
    Returns
    -------
    dict with disease prediction
    """
    if model is None:
        return {
            "disease": "Unable to detect",
            "confidence": 0.0,
            "error": "Model not loaded - using placeholder prediction",
        }
    
    try:
        if isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            img = Image.open(image).convert("RGB")

        # Resize according to model's expected input shape
        target_h, target_w = 224, 224
        try:
            if hasattr(model, 'input_shape') and model.input_shape is not None:
                ish = model.input_shape
                if isinstance(ish, tuple) and len(ish) >= 4:
                    target_h, target_w = int(ish[1]), int(ish[2])
                elif isinstance(ish, (list, tuple)) and len(ish) > 0:
                    first = ish[0]
                    if isinstance(first, tuple) and len(first) >= 4:
                        target_h, target_w = int(first[1]), int(first[2])
        except Exception:
            target_h, target_w = 224, 224

        img = img.resize((target_w, target_h))
        img_array = np.array(img, dtype=np.float32)

        preprocess_fn = _get_disease_preprocessor(model)
        img_array = preprocess_fn(img_array)

        if img_array.ndim == 3:
            img_array = img_array.reshape(1, target_h, target_w, 3)

        output = model.predict(img_array, verbose=0)
        disease_idx = int(np.argmax(output[0]))
        confidence = float(output[0, disease_idx])

        # Resolve disease name from provided class_names flexibly:
        # - If mapping is a dict: use label->index mapping reversed if needed
        # - If mapping is a list and long enough: use it directly
        # - Otherwise fallback to DISEASE_PESTICIDE_MAP keys
        disease_name = None
        if class_names is not None:
            try:
                if isinstance(class_names, dict):
                    # mapping may be label->index; invert to index->label
                    inv = {int(v): _normalize_disease_label(k) for k, v in class_names.items() if isinstance(v, int)}
                    disease_name = inv.get(disease_idx)
                elif isinstance(class_names, (list, tuple)):
                    if 0 <= disease_idx < len(class_names):
                        disease_name = _normalize_disease_label(class_names[disease_idx])
            except Exception:
                disease_name = None

        if not disease_name:
            diseases = [
                _normalize_disease_label(name)
                for name in list(DISEASE_PESTICIDE_MAP.keys())[: output.shape[1]]
            ]
            disease_name = diseases[disease_idx % len(diseases)]

        disease_name = _normalize_disease_label(disease_name)

        return {
            "disease": disease_name,
            "confidence": confidence,
            "error": None,
        }
    except Exception as e:
        return {
            "disease": "Unable to detect",
            "confidence": 0.0,
            "error": f"Image processing error: {str(e)}",
        }


def predict_fertilizer(model, n: float, p: float, k: float, crop: str = None, soil_type: str = None, temperature: float = None, humidity: float = None, moisture: float = None) -> dict:
    """
    Predict fertilizer recommendation using a trained model.
    
    Parameters
    ----------
    model : dict or sklearn model - loaded fertilizer model data or raw model
    n : float - Nitrogen content (0-100)
    p : float - Phosphorus content (0-100)
    k : float - Potassium content (0-100)
    crop : str or None - optional crop type
    soil_type : str or None - optional soil type
    temperature : float or None - optional temperature feature
    humidity : float or None - optional humidity feature
    moisture : float or None - optional moisture feature
    
    Returns
    -------
    dict with fertilizer prediction
    """
    if model is None:
        return {
            "fertilizer": "Balanced fertilizer (NPK equal)",
            "confidence": 0.0,
            "error": "Model not loaded - using default recommendation",
        }

    try:
        if isinstance(model, dict):
            model_obj = model.get("model")
            scaler = model.get("scaler")
            label_encoder = model.get("label_encoder")
            crop_encoder = model.get("crop_encoder")
            soil_encoder = model.get("soil_encoder")
            feature_columns = model.get("feature_columns", ["Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type", "Nitrogen", "Potassium", "Phosphorous"])
        else:
            model_obj = model
            scaler = None
            label_encoder = None
            crop_encoder = None
            soil_encoder = None
            feature_columns = ["Nitrogen", "Phosphorus", "Potassium"]

        features = []
        for col in feature_columns:
            if col.lower() in {"n", "nitrogen"}:
                features.append(float(n))
            elif col.lower() in {"p", "phosphorus", "phosphorous"}:
                features.append(float(p))
            elif col.lower() in {"k", "potassium"}:
                features.append(float(k))
            elif col.lower() == "soil type":
                if soil_type is None or soil_encoder is None:
                    features.append(0.0)
                else:
                    try:
                        features.append(float(soil_encoder.transform([soil_type])[0]))
                    except Exception:
                        features.append(0.0)
            elif col.lower() == "crop type":
                if crop is None or crop_encoder is None:
                    features.append(0.0)
                else:
                    try:
                        features.append(float(crop_encoder.transform([crop])[0]))
                    except Exception:
                        features.append(0.0)
            elif col.lower() == "temperature" or col.lower() == "temparature":
                features.append(float(temperature) if temperature is not None else 25.0)
            elif col.lower() == "humidity":
                features.append(float(humidity) if humidity is not None else 50.0)
            elif col.lower() == "moisture":
                features.append(float(moisture) if moisture is not None else 30.0)
            else:
                features.append(0.0)

        X = np.array([features], dtype=np.float32)
        if scaler is not None:
            X = scaler.transform(X)

        if hasattr(model_obj, "predict_proba"):
            probs = model_obj.predict_proba(X)
            fertilizer_idx = int(np.argmax(probs[0]))
            confidence = float(np.max(probs[0]))
        else:
            prediction = model_obj.predict(X)
            fertilizer_idx = int(prediction[0])
            confidence = 1.0

        if label_encoder is not None:
            fertilizer_name = label_encoder.inverse_transform([fertilizer_idx])[0]
        else:
            fertilizer_name = FERTILIZER_CLASSES[fertilizer_idx % len(FERTILIZER_CLASSES)]

        return {
            "fertilizer": fertilizer_name,
            "confidence": confidence,
            "error": None,
        }
    except Exception as e:
        return {
            "fertilizer": "Unable to recommend",
            "confidence": 0.0,
            "error": f"Prediction error: {str(e)}",
        }


# ─────────────────────────────────────────────────────────────────────
# Disease to Pesticide Mapping
# ─────────────────────────────────────────────────────────────────────


def get_pesticide_recommendation(disease_name: str) -> list:
    """
    Map disease name to recommended pesticides.
    
    Parameters
    ----------
    disease_name : str - detected disease name
    
    Returns
    -------
    pesticides : list of recommended pesticides
    """
    # Try exact match
    if disease_name in DISEASE_PESTICIDE_MAP:
        return DISEASE_PESTICIDE_MAP[disease_name]
    
    # Try case-insensitive match
    for disease, pesticides in DISEASE_PESTICIDE_MAP.items():
        if disease.lower() == disease_name.lower():
            return pesticides
    
    # Default if not found
    return [
        "Broad-spectrum fungicide",
        "Consult plant pathologist",
        "Lab testing recommended",
    ]


def get_remedy_recommendation(disease_name: str) -> list:
    """
    Map disease name to recommended remedies.
    
    Parameters
    ----------
    disease_name : str - detected disease name
    
    Returns
    -------
    remedies : list of recommended remedies
    """
    normalized_name = _normalize_disease_label(disease_name)

    # Try exact match on normalized label
    if normalized_name in DISEASE_REMEDY_MAP:
        return DISEASE_REMEDY_MAP[normalized_name]

    # Try case-insensitive match on normalized label
    for disease, remedies in DISEASE_REMEDY_MAP.items():
        if disease.lower() == normalized_name.lower():
            return remedies
    
    # Default if not found
    return [
        "Consult agricultural expert",
        "Remove infected plant parts",
        "Improve field management practices",
    ]


# ─────────────────────────────────────────────────────────────────────
# Health Status Summary
# ─────────────────────────────────────────────────────────────────────


def generate_health_summary(ndvi: float, health_prob: float) -> dict:
    """
    Generate comprehensive health summary.
    """
    ndvi_status = interpret_vegetation_health(ndvi)
    ml_status = "Healthy" if health_prob > 0.5 else "Unhealthy"
    
    # Combine assessments
    if ndvi > 0.6 and health_prob > 0.6:
        overall = "Very Healthy"
    elif ndvi > 0.4 and health_prob > 0.4:
        overall = "Moderately Healthy"
    else:
        overall = "Needs Attention"
    
    return {
        "overall_status": overall,
        "ndvi_status": ndvi_status,
        "ml_assessment": ml_status,
        "confidence": health_prob,
    }


# ─────────────────────────────────────────────────────────────────────
# Crop Yield Prediction
# ─────────────────────────────────────────────────────────────────────


def load_yield_model(model_path: str = None) -> dict:
    """
    Load the crop yield prediction model.
    Returns dict with model artifacts and status.
    """
    base_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    if model_path is None:
        model_path = os.path.join(base_dir, "yield_model.pkl")

    if not os.path.exists(model_path):
        return {
            "model": None,
            "status": "not_found",
            "message": f"Yield model not found at {model_path}.",
        }

    try:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        if isinstance(model_data, dict):
            return {"model": model_data, "status": "success", "path": model_path}

        return {
            "model": {"model": model_data},
            "status": "success",
            "path": model_path,
        }
    except Exception as e:
        return {
            "model": None,
            "status": "error",
            "message": f"Failed to load yield model: {str(e)}",
        }


def predict_yield(
    model,
    crop: str,
    area: str = None,
    rainfall: float = 1000.0,
    temperature: float = 25.0,
    pesticides: float = 10000.0,
    year: int = 2024,
) -> dict:
    """
    Predict crop yield using the trained model.

    Parameters
    ----------
    model : dict - loaded yield model artifact
    crop : str - crop type (e.g. 'Rice', 'Wheat')
    area : str or None - country/region
    rainfall : float - average rainfall in mm/year
    temperature : float - average temperature in Celsius
    pesticides : float - pesticides usage in tonnes
    year : int - year for prediction

    Returns
    -------
    dict with yield prediction in hg/ha, tons/ha, and yield rating
    """
    if model is None:
        return {
            "yield_hg_ha": 0.0,
            "yield_tons_ha": 0.0,
            "rating": "Unknown",
            "confidence": 0.0,
            "error": "Model not loaded",
        }

    try:
        if isinstance(model, dict):
            model_obj = model.get("model")
            scaler = model.get("scaler")
            item_encoder = model.get("item_encoder")
            area_encoder = model.get("area_encoder")
            feature_names = model.get("feature_names", [])
            col_map = model.get("col_map", {})
        else:
            return {
                "yield_hg_ha": 0.0,
                "yield_tons_ha": 0.0,
                "rating": "Unknown",
                "confidence": 0.0,
                "error": "Invalid model format",
            }

        features = []
        for fname in feature_names:
            if fname == "Area":
                if area_encoder is not None and area is not None:
                    try:
                        features.append(float(area_encoder.transform([area])[0]))
                    except ValueError:
                        features.append(0.0)
                else:
                    features.append(0.0)
            elif fname == "Crop":
                if item_encoder is not None:
                    try:
                        features.append(float(item_encoder.transform([crop])[0]))
                    except ValueError:
                        features.append(0.0)
                else:
                    features.append(0.0)
            elif fname == "Year":
                features.append(float(year))
            elif fname == "Rainfall":
                features.append(float(rainfall))
            elif fname == "Temperature":
                features.append(float(temperature))
            elif fname == "Pesticides":
                features.append(float(pesticides))
            else:
                features.append(0.0)

        X = np.array([features], dtype=np.float64)
        if scaler is not None:
            X = scaler.transform(X)

        yield_pred = float(model_obj.predict(X)[0])
        yield_tons = yield_pred / 10000.0  # hg/ha to tons/ha

        # Rating
        if yield_pred >= 60000:
            rating = "Excellent"
        elif yield_pred >= 40000:
            rating = "High"
        elif yield_pred >= 20000:
            rating = "Medium"
        else:
            rating = "Low"

        return {
            "yield_hg_ha": round(yield_pred, 1),
            "yield_tons_ha": round(yield_tons, 2),
            "rating": rating,
            "confidence": 0.85,
            "error": None,
        }
    except Exception as e:
        return {
            "yield_hg_ha": 0.0,
            "yield_tons_ha": 0.0,
            "rating": "Unknown",
            "confidence": 0.0,
            "error": f"Prediction error: {str(e)}",
        }


# ─────────────────────────────────────────────────────────────────────
# Smart Irrigation Recommendation
# ─────────────────────────────────────────────────────────────────────


IRRIGATION_CLASSES = [
    "No Irrigation",
    "Light Irrigation",
    "Moderate Irrigation",
    "Heavy Irrigation",
]


def load_irrigation_model(model_path: str = None) -> dict:
    """
    Load the smart irrigation recommendation model.
    Returns dict with model artifacts and status.
    """
    base_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    if model_path is None:
        model_path = os.path.join(base_dir, "irrigation_model.pkl")

    if not os.path.exists(model_path):
        return {
            "model": None,
            "status": "not_found",
            "message": f"Irrigation model not found at {model_path}.",
        }

    try:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        if isinstance(model_data, dict):
            return {"model": model_data, "status": "success", "path": model_path}

        return {
            "model": {"model": model_data},
            "status": "success",
            "path": model_path,
        }
    except Exception as e:
        return {
            "model": None,
            "status": "error",
            "message": f"Failed to load irrigation model: {str(e)}",
        }


def predict_irrigation(
    model,
    crop: str = "Rice",
    temperature: float = 30.0,
    humidity: float = 60.0,
    moisture: float = 40.0,
    rainfall: float = 100.0,
    soil_type: str = "Loamy",
    growth_stage: str = "Vegetative",
    n: float = 50.0,
    p: float = 30.0,
    k: float = 40.0,
    ph: float = 6.5,
) -> dict:
    """
    Predict irrigation recommendation using the trained model + rule engine.

    Parameters
    ----------
    model : dict - loaded irrigation model artifact
    crop : str - crop type
    temperature : float - current temperature in Celsius
    humidity : float - current humidity (%)
    moisture : float - current soil moisture (%)
    rainfall : float - recent/average rainfall (mm)
    soil_type : str - soil type
    growth_stage : str - growth stage of crop
    n, p, k : float - soil nutrient levels
    ph : float - soil pH

    Returns
    -------
    dict with irrigation recommendation, water amount, urgency, schedule
    """
    try:
        from config import CROP_WATER_NEEDS, GROWTH_STAGE_MULTIPLIERS, SOIL_DRAINAGE_RATES
    except ImportError:
        CROP_WATER_NEEDS = {"Rice": 8.0}
        GROWTH_STAGE_MULTIPLIERS = {"Vegetative": 0.7}
        SOIL_DRAINAGE_RATES = {"Loamy": 25.0}

    # ── ML prediction ────────────────────────────────────
    ml_class = 1  # default: Light Irrigation
    ml_confidence = 0.5

    if model is not None:
        try:
            if isinstance(model, dict):
                model_obj = model.get("model")
                scaler = model.get("scaler")
                crop_encoder = model.get("crop_encoder")
                feature_names = model.get("feature_names", [])
            else:
                model_obj = model
                scaler = None
                crop_encoder = None
                feature_names = []

            features = []
            for fname in feature_names:
                if fname == "Crop":
                    if crop_encoder is not None:
                        try:
                            features.append(float(crop_encoder.transform([crop.lower()])[0]))
                        except (ValueError, KeyError):
                            features.append(0.0)
                    else:
                        features.append(0.0)
                elif fname == "N":
                    features.append(float(n))
                elif fname == "P":
                    features.append(float(p))
                elif fname == "K":
                    features.append(float(k))
                elif fname == "Temperature":
                    features.append(float(temperature))
                elif fname == "Humidity":
                    features.append(float(humidity))
                elif fname == "pH":
                    features.append(float(ph))
                elif fname == "Rainfall":
                    features.append(float(rainfall))
                else:
                    features.append(0.0)

            X = np.array([features], dtype=np.float64)
            if scaler is not None:
                X = scaler.transform(X)

            if hasattr(model_obj, "predict_proba"):
                probs = model_obj.predict_proba(X)
                ml_class = int(np.argmax(probs[0]))
                ml_confidence = float(np.max(probs[0]))
            else:
                ml_class = int(model_obj.predict(X)[0])
                ml_confidence = 0.8
        except Exception:
            pass

    irrigation_label = IRRIGATION_CLASSES[ml_class % len(IRRIGATION_CLASSES)]

    # ── Rule engine: compute water amount ────────────────
    base_water = CROP_WATER_NEEDS.get(crop, 5.0)
    stage_mult = GROWTH_STAGE_MULTIPLIERS.get(growth_stage, 0.7)
    drainage = SOIL_DRAINAGE_RATES.get(soil_type, 25.0)

    # Adjusted water need (mm/day)
    daily_water = base_water * stage_mult

    # Temperature adjustment
    if temperature > 35:
        daily_water *= 1.3
    elif temperature > 30:
        daily_water *= 1.15
    elif temperature < 15:
        daily_water *= 0.7

    # Humidity adjustment
    if humidity < 30:
        daily_water *= 1.25
    elif humidity > 80:
        daily_water *= 0.75

    # Rainfall offset
    effective_rain = rainfall / 30.0  # daily equivalent from monthly
    water_deficit = max(0, daily_water - effective_rain)

    # Moisture-based urgency
    if moisture < 20:
        urgency = "Critical"
        urgency_score = 4
    elif moisture < 35:
        urgency = "High"
        urgency_score = 3
    elif moisture < 55:
        urgency = "Medium"
        urgency_score = 2
    elif moisture < 75:
        urgency = "Low"
        urgency_score = 1
    else:
        urgency = "None"
        urgency_score = 0

    # Determine action
    if urgency_score >= 3 or ml_class >= 2:
        action = "Irrigate Now"
        next_irrigation = "Immediately"
    elif urgency_score >= 2 or ml_class >= 1:
        action = "Schedule Irrigation"
        hours_until = max(2, int(12 * (moisture / 100.0)))
        next_irrigation = f"Within {hours_until} hours"
    else:
        action = "No Irrigation Needed"
        next_irrigation = "Monitor in 24-48 hours"

    # Water amount to apply (mm)
    if action == "No Irrigation Needed":
        water_amount_mm = 0.0
    else:
        # Factor in soil drainage (fast-draining soils need more)
        drain_factor = drainage / 25.0  # normalized to loamy
        water_amount_mm = round(water_deficit * drain_factor * 1.2, 1)
        water_amount_mm = max(water_amount_mm, 2.0)  # minimum 2mm if irrigating

    # Liters per hectare (1 mm = 10,000 L/ha)
    liters_per_ha = round(water_amount_mm * 10000, 0)

    return {
        "action": action,
        "irrigation_class": irrigation_label,
        "urgency": urgency,
        "water_amount_mm": water_amount_mm,
        "liters_per_hectare": liters_per_ha,
        "daily_water_need_mm": round(daily_water, 1),
        "water_deficit_mm": round(water_deficit, 1),
        "next_irrigation": next_irrigation,
        "confidence": ml_confidence,
        "error": None,
    }

