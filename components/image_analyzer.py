import numpy as np
from PIL import Image


def _is_false_color_hyperspectral(img_array: np.ndarray) -> bool:
    """
    Detect if the image is a false-color hyperspectral visualization 
    (like NDVI false-color where green=healthy, red/orange=stressed, blue=water/shadow).
    Heuristic: high green channel dominance relative to red indicates false-color NDVI rendering.
    """
    r_mean = np.mean(img_array[:, :, 0])
    g_mean = np.mean(img_array[:, :, 1])
    b_mean = np.mean(img_array[:, :, 2])

    # In a false-color NDVI image, green channel is usually much higher than blue
    # and there is a strong separation between R and G
    green_dominance = g_mean > (b_mean * 1.5)
    high_saturation = (max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)) > 40
    return green_dominance and high_saturation


def _extract_from_false_color_hyperspectral(img_array: np.ndarray) -> dict:
    """
    Interpret a false-color hyperspectral visualization image.

    Standard CIR (Color Infrared) false-color mapping used by most drones/satellites:
      - Green channel → NIR reflectance (bright green = high NIR = healthy vegetation)
      - Red channel   → Red reflectance  (high red = stressed / bare soil)
      - Blue channel  → Green reflectance (not critical for NDVI)

    Pixel-by-pixel NDVI is computed from the actual channel values so results
    reflect the real spatial variation in the image.
    """
    r = img_array[:, :, 0].astype(np.float32) / 255.0   # Red reflectance proxy
    g = img_array[:, :, 1].astype(np.float32) / 255.0   # NIR proxy (mapped to green in CIR)
    b = img_array[:, :, 2].astype(np.float32) / 255.0   # Green reflectance proxy

    # Only compute over vegetation pixels (exclude near-white sky / pure-blue water pixels)
    mask = (g > 0.15) & (r < 0.85)

    nir_ref   = float(np.mean(g[mask])) if mask.any() else float(np.mean(g))
    red_ref   = float(np.mean(r[mask])) if mask.any() else float(np.mean(r))

    # Pixel-wise NDVI then average
    ndvi_map = (g - r) / (g + r + 1e-8)
    ndvi     = float(np.clip(np.mean(ndvi_map[mask]) if mask.any() else np.mean(ndvi_map), -1, 1))

    # Red-Edge (interpolated between Red and NIR)
    red_edge_ref = (red_ref + nir_ref) / 2.0
    ndre = (nir_ref - red_edge_ref) / (nir_ref + red_edge_ref + 1e-8)

    return nir_ref, red_ref, red_edge_ref, ndvi, ndre


def _extract_from_rgb_leaf(img_array: np.ndarray) -> dict:
    """
    Extract spectral proxies from a standard RGB leaf photograph.
    Healthy leaves absorb red strongly and reflect NIR strongly,
    so we invert the red channel as a NIR proxy.
    """
    r_mean = float(np.mean(img_array[:, :, 0])) / 255.0
    g_mean = float(np.mean(img_array[:, :, 1])) / 255.0

    red_ref      = r_mean
    # NIR proxy: inverse of red absorption + green boost
    nir_ref      = float(np.clip(1.0 - r_mean * 0.8 + g_mean * 0.1, 0.2, 1.0))
    red_edge_ref = (red_ref + nir_ref) / 2.0

    ndvi = (nir_ref - red_ref) / (nir_ref + red_ref + 1e-8)
    ndre = (nir_ref - red_edge_ref) / (nir_ref + red_edge_ref + 1e-8)

    return nir_ref, red_ref, red_edge_ref, ndvi, ndre


def extract_spectral_and_nutrients(image: Image.Image) -> dict:
    """
    Extract spectral bands and estimate soil nutrients from either:
      1. A false-color hyperspectral field image (drone/satellite NDVI visualization)
      2. A standard RGB close-up leaf photograph

    The function auto-detects the image type and applies the correct extraction logic.
    Returns NIR, Red, Red-Edge reflectances, NDVI, NDRE, and estimated N/P/K.
    """
    img_array = np.array(image.convert("RGB"), dtype=np.float32)

    if _is_false_color_hyperspectral(img_array):
        nir_ref, red_ref, red_edge_ref, ndvi, ndre = _extract_from_false_color_hyperspectral(img_array)
        image_type = "hyperspectral_false_color"
    else:
        nir_ref, red_ref, red_edge_ref, ndvi, ndre = _extract_from_rgb_leaf(img_array)
        image_type = "rgb_leaf"

    # Nutrient estimation from vegetation indices
    # NDRE (0.1–0.7 for crops) strongly correlates with canopy nitrogen
    ndre_clamped = float(np.clip(ndre, 0.05, 0.75))
    ndvi_clamped = float(np.clip(ndvi, 0.0, 1.0))

    n_val = round(max(10.0, min(120.0, ndre_clamped * 150.0 + 15.0)), 1)
    p_val = round(max(5.0,  min(80.0,  ndvi_clamped * 65.0  + 8.0)),  1)
    k_val = round(max(10.0, min(100.0, ndvi_clamped * 85.0  + 12.0)), 1)

    return {
        "nir":        round(nir_ref, 4),
        "red":        round(red_ref, 4),
        "red_edge":   round(red_edge_ref, 4),
        "ndvi":       round(ndvi, 4),
        "ndre":       round(ndre, 4),
        "n":          n_val,
        "p":          p_val,
        "k":          k_val,
        "image_type": image_type,
    }

