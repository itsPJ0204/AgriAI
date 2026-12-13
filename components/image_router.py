"""
components/image_router.py
==========================
Smart multi-image classifier and router.

Classifies each uploaded image into one of 4 types, then dispatches images to
the correct analysis modules. Supports aggregating disease results from multiple
leaf close-up images.
"""

import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────
# Image Type IDs
# ─────────────────────────────────────────────────────────────────────

IMAGE_TYPES = {
    "hyperspectral_field": {
        "label":       "🛰️ Hyperspectral / False-Color Field Image",
        "description": "Aerial false-color view of the field (NDVI visualization from drone/satellite)",
        "modules":     ["spectral", "ndvi", "npk"],
    },
    "rgb_leaf_closeup": {
        "label":       "🍃 Leaf Close-Up",
        "description": "Close-up photograph of a single leaf for disease detection",
        "modules":     ["disease"],
    },
    "rgb_canopy": {
        "label":       "🌿 Crop Canopy Photo",
        "description": "Wide or overhead RGB photo of the crop canopy",
        "modules":     ["spectral_fallback"],
    },
    "soil_surface": {
        "label":       "🪨 Soil Surface Photo",
        "description": "Close-up of the soil for future soil analysis",
        "modules":     ["soil"],
    },
}


# ─────────────────────────────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────────────────────────────

def _extract_features(img_array: np.ndarray) -> dict:
    """Extract pixel statistics used for classification."""
    r = img_array[:, :, 0].astype(np.float32)
    g = img_array[:, :, 1].astype(np.float32)
    b = img_array[:, :, 2].astype(np.float32)
    total = r + g + b + 1e-6

    r_mean, g_mean, b_mean = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    r_std,  g_std,  b_std  = float(np.std(r)),  float(np.std(g)),  float(np.std(b))

    saturation_range = max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)
    intensity_variance = float(np.std((r + g + b) / 3.0))

    green_ratio = g_mean / (r_mean + g_mean + b_mean + 1e-6)
    red_ratio   = r_mean / (r_mean + g_mean + b_mean + 1e-6)
    blue_ratio  = b_mean / (r_mean + g_mean + b_mean + 1e-6)

    h, w = img_array.shape[:2]
    aspect_ratio = w / max(h, 1)

    # Hue estimation (simplified HSV)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c + 1e-6
    # Compute dominant hue in degrees
    hue_map = np.where(
        max_c == r, ((g - b) / delta) % 6,
        np.where(max_c == g, (b - r) / delta + 2, (r - g) / delta + 4)
    ) * 60.0
    dominant_hue = float(np.mean(hue_map[(delta > 20)]) if np.any(delta > 20) else 0)

    return {
        "r_mean": r_mean, "g_mean": g_mean, "b_mean": b_mean,
        "r_std": r_std, "g_std": g_std, "b_std": b_std,
        "saturation_range": saturation_range,
        "intensity_variance": intensity_variance,
        "green_ratio": green_ratio,
        "red_ratio": red_ratio,
        "blue_ratio": blue_ratio,
        "aspect_ratio": aspect_ratio,
        "dominant_hue": dominant_hue,
    }


# ─────────────────────────────────────────────────────────────────────
# Scoring Rules
# ─────────────────────────────────────────────────────────────────────

def _score_hyperspectral_field(f: dict) -> float:
    """
    High saturation (vivid false-color), strong green dominance,
    high texture variance (aerial mosaic), may have blue patches (water/shadow).
    """
    score = 0.0
    if f["saturation_range"] > 60:     score += 0.35
    elif f["saturation_range"] > 40:   score += 0.15
    if f["green_ratio"] > 0.42:        score += 0.25
    elif f["green_ratio"] > 0.35:      score += 0.10
    if f["intensity_variance"] > 35:   score += 0.20  # high spatial variation = aerial mosaic
    elif f["intensity_variance"] > 20: score += 0.08
    if f["blue_ratio"] > 0.15:         score += 0.10  # blue patches = water/shadow in false-color
    if f["aspect_ratio"] > 1.4:        score += 0.10  # wide = aerial view
    return min(score, 1.0)


def _score_rgb_leaf_closeup(f: dict) -> float:
    """
    Uniformly green, low spatial variance (single flat leaf), no vivid false-color.
    """
    score = 0.0
    if f["green_ratio"] > 0.38:                    score += 0.30
    elif f["green_ratio"] > 0.30:                  score += 0.15
    if f["intensity_variance"] < 30:               score += 0.25  # smooth uniform leaf
    elif f["intensity_variance"] < 45:             score += 0.10
    if f["saturation_range"] < 70:                 score += 0.15  # not vivid false-color
    # Hue in green range (80-160°)
    if 70 <= f["dominant_hue"] <= 170:             score += 0.20
    elif 50 <= f["dominant_hue"] <= 200:           score += 0.08
    if f["aspect_ratio"] < 1.6:                    score += 0.10  # close-up usually portrait/square
    return min(score, 1.0)


def _score_rgb_canopy(f: dict) -> float:
    """
    Greenish but mixed with other colors (sky, paths, soil), moderate variance.
    """
    score = 0.0
    if 0.28 <= f["green_ratio"] <= 0.45:  score += 0.30
    if 20 <= f["intensity_variance"] <= 55: score += 0.25
    if f["saturation_range"] < 60:        score += 0.20
    if f["blue_ratio"] > 0.20:            score += 0.15  # sky often visible
    if f["aspect_ratio"] > 1.0:           score += 0.10
    return min(score, 1.0)


def _score_soil_surface(f: dict) -> float:
    """
    Brownish/tan, red channel dominant, low green, low saturation.
    """
    score = 0.0
    if f["red_ratio"] > 0.38:             score += 0.40
    elif f["red_ratio"] > 0.32:           score += 0.20
    if f["green_ratio"] < 0.35:           score += 0.25
    if f["saturation_range"] < 50:        score += 0.20
    if f["intensity_variance"] < 40:      score += 0.15
    return min(score, 1.0)


# ─────────────────────────────────────────────────────────────────────
# Public: Classify Single Image
# ─────────────────────────────────────────────────────────────────────

def classify_image(image: Image.Image) -> dict:
    """
    Classify a single image into one of the 4 types.

    Returns:
        {
          "type":       str,   # image type ID
          "confidence": float, # 0-1
          "label":      str,   # human-readable label
          "modules":    list,  # which modules this image feeds
          "reasoning":  str,   # brief explanation
          "scores":     dict,  # raw scores for all 4 types
        }
    """
    img_array = np.array(image.convert("RGB"), dtype=np.float32)
    f = _extract_features(img_array)

    scores = {
        "hyperspectral_field": _score_hyperspectral_field(f),
        "rgb_leaf_closeup":    _score_rgb_leaf_closeup(f),
        "rgb_canopy":          _score_rgb_canopy(f),
        "soil_surface":        _score_soil_surface(f),
    }

    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]

    # Normalize confidence relative to the score distribution
    total = sum(scores.values()) + 1e-6
    confidence = best_score / total * len(scores) / 2.0  # scale to 0-1
    confidence = round(min(confidence, 1.0), 3)

    # Generate reasoning
    reasoning_map = {
        "hyperspectral_field": f"High saturation ({f['saturation_range']:.0f}), strong green ({f['green_ratio']*100:.0f}%), high spatial variance ({f['intensity_variance']:.0f})",
        "rgb_leaf_closeup":    f"Uniform green tone (hue {f['dominant_hue']:.0f}°), low spatial variance ({f['intensity_variance']:.0f}), green ratio {f['green_ratio']*100:.0f}%",
        "rgb_canopy":          f"Mixed green ({f['green_ratio']*100:.0f}%), moderate variance ({f['intensity_variance']:.0f}), aspect ratio {f['aspect_ratio']:.1f}",
        "soil_surface":        f"Red-dominant ({f['red_ratio']*100:.0f}%), low green ({f['green_ratio']*100:.0f}%), low saturation ({f['saturation_range']:.0f})",
    }

    return {
        "type":       best_type,
        "confidence": confidence,
        "label":      IMAGE_TYPES[best_type]["label"],
        "modules":    IMAGE_TYPES[best_type]["modules"],
        "description": IMAGE_TYPES[best_type]["description"],
        "reasoning":  reasoning_map[best_type],
        "scores":     {k: round(v, 3) for k, v in scores.items()},
    }


# ─────────────────────────────────────────────────────────────────────
# Public: Route Multiple Images
# ─────────────────────────────────────────────────────────────────────

def route_images(images: list) -> dict:
    """
    Takes a list of dictionaries with keys:
      - "name": str
      - "image": PIL.Image
      - "type_override": str or None
    and returns a routing plan.

    Returns:
        {
          "spectral_image":    PIL.Image or None,
          "disease_images":    list of PIL.Image,
          "soil_image":        PIL.Image or None,
          "routing_report":    list of per-image classification dicts,
          "warnings":          list of str,
          "suggestions":       list of str,
          "has_spectral":      bool,
          "has_disease":       bool,
        }
    """
    routing_report = []
    hyperspectral_candidates = []
    canopy_candidates = []
    leaf_candidates = []
    soil_candidates = []

    for item in images:
        name = item["name"]
        image = item["image"]
        type_override = item.get("type_override")
        
        result = classify_image(image)
        result["filename"] = name
        result["image"] = image
        
        # Apply manual override if provided
        if type_override and type_override != result["type"]:
            result["type"] = type_override
            result["label"] = IMAGE_TYPES[type_override]["label"]
            result["reasoning"] = "Manually overridden by user"
            result["confidence"] = 1.0

        routing_report.append(result)

        t = result["type"]
        if t == "hyperspectral_field":
            hyperspectral_candidates.append(result)
        elif t == "rgb_leaf_closeup":
            leaf_candidates.append(result)
        elif t == "rgb_canopy":
            canopy_candidates.append(result)
        elif t == "soil_surface":
            soil_candidates.append(result)

    # Select best spectral source
    spectral_image = None
    spectral_source = None
    if hyperspectral_candidates:
        best_hyper = max(hyperspectral_candidates, key=lambda x: x["confidence"])
        spectral_image = best_hyper["image"]
        spectral_source = "hyperspectral_field"
    elif canopy_candidates:
        best_canopy = max(canopy_candidates, key=lambda x: x["confidence"])
        spectral_image = best_canopy["image"]
        spectral_source = "rgb_canopy"
    elif leaf_candidates:
        # Fallback: use best leaf for spectral proxy
        best_leaf = max(leaf_candidates, key=lambda x: x["confidence"])
        spectral_image = best_leaf["image"]
        spectral_source = "rgb_leaf_fallback"

    # Collect disease images
    disease_images = [r["image"] for r in leaf_candidates]

    # Soil image
    soil_image = soil_candidates[0]["image"] if soil_candidates else None

    # Build warnings & suggestions
    warnings = []
    suggestions = []

    if not hyperspectral_candidates and not canopy_candidates:
        if leaf_candidates:
            warnings.append("No field/canopy image found. Using leaf image as spectral proxy — NDVI accuracy is reduced.")
        else:
            warnings.append("No image suitable for spectral analysis (NDVI/NDRE/NPK) found.")

    if not leaf_candidates:
        warnings.append("No leaf close-up found. Disease detection is unavailable for this analysis.")
        suggestions.append("📸 Upload a close-up photo of a leaf to enable disease detection.")

    if not hyperspectral_candidates and canopy_candidates:
        suggestions.append("🛰️ Upload a hyperspectral false-color field image for more accurate NDVI/NPK values.")

    if len(leaf_candidates) > 1:
        suggestions.append(f"✅ {len(leaf_candidates)} leaf images found — disease results will be aggregated across all samples for higher confidence.")

    return {
        "spectral_image":   spectral_image,
        "spectral_source":  spectral_source,
        "disease_images":   disease_images,
        "soil_image":       soil_image,
        "routing_report":   routing_report,
        "warnings":         warnings,
        "suggestions":      suggestions,
        "has_spectral":     spectral_image is not None,
        "has_disease":      len(disease_images) > 0,
    }


# ─────────────────────────────────────────────────────────────────────
# Public: Aggregate Multi-Leaf Disease Results
# ─────────────────────────────────────────────────────────────────────

def aggregate_disease_results(results: list) -> dict:
    """
    Aggregate disease predictions from multiple leaf images.

    Args:
        results: list of dicts from predict_disease_from_image()

    Returns:
        {
          "disease":          str,   # majority-vote winner
          "confidence":       float, # avg confidence across matching predictions
          "agreement":        str,   # "High" | "Moderate" | "Low"
          "agreement_ratio":  float, # fraction of images that agree on top disease
          "all_predictions":  list,
          "conflict":         bool,
          "conflict_note":    str or None,
          "pesticides":       list,
          "remedies":         list,
        }
    """
    from agri_utils import get_pesticide_recommendation, get_remedy_recommendation

    if not results:
        return {"disease": "Unknown", "confidence": 0.0, "agreement": "None", "all_predictions": []}

    if len(results) == 1:
        r = results[0]
        return {
            "disease": r.get("disease", "Unknown"),
            "confidence": r.get("confidence", 0.0),
            "agreement": "Single sample",
            "agreement_ratio": 1.0,
            "all_predictions": results,
            "conflict": False,
            "conflict_note": None,
            "pesticides": r.get("pesticides", []),
            "remedies": r.get("remedies", []),
        }

    # Count disease votes
    from collections import Counter
    disease_votes = Counter(r.get("disease", "Unknown") for r in results)
    winner_disease, winner_count = disease_votes.most_common(1)[0]
    agreement_ratio = winner_count / len(results)

    # Average confidence of winning predictions only
    winner_confidences = [r["confidence"] for r in results if r.get("disease") == winner_disease]
    avg_confidence = float(np.mean(winner_confidences))

    # Agreement level
    if agreement_ratio >= 0.80:   agreement = "High"
    elif agreement_ratio >= 0.55: agreement = "Moderate"
    else:                          agreement = "Low"

    # Conflict note
    conflict = len(disease_votes) > 1
    conflict_note = None
    if conflict:
        minority = [(d, c) for d, c in disease_votes.most_common() if d != winner_disease]
        parts = [f"{c} of {len(results)} samples suggest {d}" for d, c in minority]
        conflict_note = "; ".join(parts)

    return {
        "disease":          winner_disease,
        "confidence":       round(avg_confidence, 4),
        "agreement":        agreement,
        "agreement_ratio":  round(agreement_ratio, 3),
        "all_predictions":  results,
        "conflict":         conflict,
        "conflict_note":    conflict_note,
        "pesticides":       get_pesticide_recommendation(winner_disease),
        "remedies":         get_remedy_recommendation(winner_disease),
    }
