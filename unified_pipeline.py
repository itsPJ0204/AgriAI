from datetime import datetime
from PIL import Image

from agri_utils import (
    compute_ndvi, compute_ndre, predict_crop_and_health,
    predict_disease_from_image, predict_fertilizer, predict_yield, predict_irrigation,
    get_pesticide_recommendation, get_remedy_recommendation
)
from components.image_analyzer import extract_spectral_and_nutrients
from components.image_router import route_images, aggregate_disease_results


def run_unified_analysis(
    # Farm profile
    farmer_name: str, farm_name: str, crop: str, region: str,
    soil_type: str, growth_stage: str, year: int,
    # Sensor inputs
    temperature: float, humidity: float, moisture: float,
    rainfall: float, pesticides: float, ph: float,
    # Images: list of (filename, PIL.Image) tuples
    images: list,
    # Preloaded models dict
    models: dict,
    # Simulated NPK overrides from IoT mode
    simulated_npk: dict = None,
) -> dict:
    """
    Runs all 5 AI modules using smart multi-image routing and returns unified results.

    images: list of (filename: str, image: PIL.Image) tuples — 1 to 5 images
    """

    # ── 1. Route images to correct modules ───────────────────────────
    routed = route_images(images)

    # ── 2. Spectral analysis from the best available image ───────────
    spectral_image = routed.get("spectral_image")
    if spectral_image is not None:
        extracted_data = extract_spectral_and_nutrients(spectral_image)
    else:
        # No image at all — use neutral defaults
        extracted_data = {
            "nir": 0.5, "red": 0.5, "red_edge": 0.5,
            "ndvi": 0.0, "ndre": 0.0,
            "n": 40.0, "p": 20.0, "k": 30.0,
            "image_type": "none",
        }

    nir = extracted_data["nir"]
    red = extracted_data["red"]
    red_edge = extracted_data["red_edge"]
    
    n = simulated_npk["nitrogen"] if simulated_npk and "nitrogen" in simulated_npk else extracted_data["n"]
    p = simulated_npk["phosphorus"] if simulated_npk and "phosphorus" in simulated_npk else extracted_data["p"]
    k = simulated_npk["potassium"] if simulated_npk and "potassium" in simulated_npk else extracted_data["k"]
    ndvi = extracted_data["ndvi"]
    ndre = extracted_data["ndre"]

    # Mark image type with spectral source for display
    image_type_display = routed.get("spectral_source", extracted_data.get("image_type", "unknown"))

    # ── 3. Spectral / crop health prediction (3D CNN) ─────────────────
    spectral_result = predict_crop_and_health(models.get("hyperspectral"), nir, red, red_edge)

    # ── 4. Disease detection — run on ALL leaf close-ups, aggregate ───
    disease_results_raw = []
    for leaf_img in routed.get("disease_images", []):
        r = predict_disease_from_image(models.get("disease"), leaf_img)
        r["pesticides"] = get_pesticide_recommendation(r.get("disease", "Unknown"))
        r["remedies"] = get_remedy_recommendation(r.get("disease", "Unknown"))
        disease_results_raw.append(r)

    if disease_results_raw:
        disease_result = aggregate_disease_results(disease_results_raw)
    else:
        # No leaf image — disease unavailable
        disease_result = {
            "disease": "Not available",
            "confidence": 0.0,
            "agreement": "No leaf image",
            "all_predictions": [],
            "conflict": False,
            "conflict_note": None,
            "pesticides": [],
            "remedies": [],
            "error": "Upload a leaf close-up photo to enable disease detection.",
        }

    # ── 5. Fertilizer recommendation ──────────────────────────────────
    fert_result = predict_fertilizer(
        models.get("fertilizer"), n=n, p=p, k=k,
        crop=crop, soil_type=soil_type,
        temperature=temperature, humidity=humidity, moisture=moisture
    )

    # ── 6. Yield prediction ───────────────────────────────────────────
    yield_result = predict_yield(
        models.get("yield"), crop=crop, area=region,
        rainfall=rainfall, temperature=temperature,
        pesticides=pesticides, year=year
    )

    # ── 7. Irrigation recommendation ──────────────────────────────────
    irr_result = predict_irrigation(
        models.get("irrigation"), crop=crop, soil_type=soil_type,
        growth_stage=growth_stage, temperature=temperature,
        humidity=humidity, moisture=moisture, rainfall=rainfall,
        n=n, p=p, k=k, ph=ph
    )

    return {
        "farmer":             {"name": farmer_name, "farm": farm_name, "crop": crop, "region": region},
        "extracted_nutrients": {"n": n, "p": p, "k": k},
        "spectral": {
            "ndvi": ndvi, "ndre": ndre,
            "image_type": image_type_display,
            "spectral_source": routed.get("spectral_source"),
            **spectral_result,
        },
        "disease":    disease_result,
        "fertilizer": fert_result,
        "yield":      yield_result,
        "irrigation": irr_result,
        "routing": {
            "report":       routed["routing_report"],
            "warnings":     routed["warnings"],
            "suggestions":  routed["suggestions"],
            "has_spectral": routed["has_spectral"],
            "has_disease":  routed["has_disease"],
            "image_count":  len(images),
            "leaf_count":   len(routed.get("disease_images", [])),
        },
        "generated_at": datetime.now().isoformat(),
    }
