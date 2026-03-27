"""
hyperspectral_cube.py
---------------------
Task 1 — Convert tabular spectral data into a simulated hyperspectral
image cube of shape (H × W × Bands).

The dataset has no native spatial layout, so we arrange rows on a 2D
grid (near-square).  The resulting cube, metadata grids, and visual-
isation PNGs are saved to  saved_model/cube_outputs/ .

Run standalone:
    python hyperspectral_cube.py
"""

import os
import re
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_loader import download_dataset, _find_csv


# ─────────────────────────────────────────────────────────────────────
# 1.  Load raw data (no scaling / reshaping)
# ─────────────────────────────────────────────────────────────────────
def load_raw_data() -> tuple:
    """
    Download the dataset and return the DataFrame together with the
    *filtered* list of spectral column names (wavelength range defined
    in config.CUBE_SPECTRAL_START / CUBE_SPECTRAL_END).

    Returns
    -------
    df            : pd.DataFrame  – full dataset
    spectral_cols : list[str]     – filtered & sorted spectral columns
    """
    dataset_dir = download_dataset()
    csv_path = _find_csv(dataset_dir)
    df = pd.read_csv(csv_path)
    print(f"[CUBE] Loaded DataFrame: {df.shape[0]} rows, {df.shape[1]} cols")

    # All spectral columns (Xnnn pattern)
    all_spectral = sorted(
        [c for c in df.columns if re.fullmatch(r"X\d+", c)],
        key=lambda c: int(c[1:]),
    )

    # Filter to configured wavelength range
    spectral_cols = [
        c for c in all_spectral
        if config.CUBE_SPECTRAL_START <= int(c[1:]) <= config.CUBE_SPECTRAL_END
    ]
    print(f"[CUBE] Selected {len(spectral_cols)} bands "
          f"(X{config.CUBE_SPECTRAL_START} → X{config.CUBE_SPECTRAL_END}) "
          f"out of {len(all_spectral)} total")

    # Drop rows with missing spectral values or Crop label
    df = df.dropna(subset=spectral_cols + ["Crop"]).reset_index(drop=True)
    print(f"[CUBE] After dropping NaNs: {df.shape[0]} usable samples")

    return df, spectral_cols


# ─────────────────────────────────────────────────────────────────────
# 2.  Build the hyperspectral cube
# ─────────────────────────────────────────────────────────────────────
def build_hyperspectral_cube(df: pd.DataFrame, spectral_cols: list) -> dict:
    """
    Arrange tabular spectral data on a 2D spatial grid.

    Parameters
    ----------
    df            : DataFrame with spectral and metadata columns.
    spectral_cols : ordered list of spectral column names to include.

    Returns
    -------
    dict with keys:
        cube          – np.ndarray (H, W, Bands), NaN-padded
        crop_grid     – np.ndarray (H, W) object, NaN for empty cells
        health_grid   – np.ndarray (H, W) float, NaN for empty cells
        band_names    – list[str]
        height        – int H
        width         – int W
        num_bands     – int
        num_samples   – int N
        num_padded    – int (H*W - N)
    """
    N = len(df)
    num_bands = len(spectral_cols)

    # Near-square grid dimensions
    W = math.ceil(math.sqrt(N))
    H = math.ceil(N / W)
    total_pixels = H * W
    num_padded = total_pixels - N
    print(f"[CUBE] Grid dimensions: H={H}, W={W}  ({total_pixels} pixels, "
          f"{num_padded} padded)")

    # ── Spectral cube (H, W, Bands) ──────────────────────────────────
    spectral_values = df[spectral_cols].values.astype(np.float32)  # (N, B)

    # Pad to fill the grid
    if num_padded > 0:
        pad = np.full((num_padded, num_bands), np.nan, dtype=np.float32)
        spectral_values = np.concatenate([spectral_values, pad], axis=0)

    cube = spectral_values.reshape(H, W, num_bands)

    # ── Metadata grids ───────────────────────────────────────────────
    crop_labels = df["Crop"].values.tolist()
    crop_labels += [None] * num_padded  # pad with None
    crop_grid = np.array(crop_labels, dtype=object).reshape(H, W)

    # Health labels via vegetation-index anomaly detection (reuse logic)
    from data_loader import _compute_vegetation_indices, _derive_health_labels
    veg_idx = _compute_vegetation_indices(df, spectral_cols)
    health_vals = _derive_health_labels(veg_idx).tolist()
    health_vals += [np.nan] * num_padded
    health_grid = np.array(health_vals, dtype=np.float32).reshape(H, W)

    print(f"[CUBE] Cube shape : {cube.shape}")
    print(f"[CUBE] Crop grid  : {crop_grid.shape}")
    print(f"[CUBE] Health grid: {health_grid.shape}")

    return {
        "cube": cube,
        "crop_grid": crop_grid,
        "health_grid": health_grid,
        "band_names": spectral_cols,
        "height": H,
        "width": W,
        "num_bands": num_bands,
        "num_samples": N,
        "num_padded": num_padded,
    }


# ─────────────────────────────────────────────────────────────────────
# 3.  Save artifacts
# ─────────────────────────────────────────────────────────────────────
def save_cube_artifacts(cube_data: dict) -> None:
    """Persist the cube and metadata to disk."""
    out = config.CUBE_OUTPUT_DIR
    os.makedirs(out, exist_ok=True)

    cube_path = os.path.join(out, "hyperspectral_cube.npy")
    np.save(cube_path, cube_data["cube"])
    print(f"[CUBE] Saved cube        → {cube_path}")

    meta_path = os.path.join(out, "cube_metadata.npz")
    np.savez(
        meta_path,
        crop_grid=cube_data["crop_grid"],
        health_grid=cube_data["health_grid"],
        band_names=np.array(cube_data["band_names"]),
        height=cube_data["height"],
        width=cube_data["width"],
        num_bands=cube_data["num_bands"],
        num_samples=cube_data["num_samples"],
        num_padded=cube_data["num_padded"],
    )
    print(f"[CUBE] Saved metadata    → {meta_path}")


# ─────────────────────────────────────────────────────────────────────
# 4.  Visualisations
# ─────────────────────────────────────────────────────────────────────
def visualize_cube(cube_data: dict) -> None:
    """Generate and save three diagnostic plots."""
    out = config.CUBE_OUTPUT_DIR
    os.makedirs(out, exist_ok=True)
    cube = cube_data["cube"]
    bands = cube_data["band_names"]

    # ── 4a.  False-colour composite (RGB ← 3 bands) ─────────────────
    def _pick_band(target_nm: int) -> int:
        """Return index of the band closest to target_nm."""
        wavelengths = [int(b[1:]) for b in bands]
        return int(np.argmin(np.abs(np.array(wavelengths) - target_nm)))

    # NIR-Red-Green false colour for vegetation emphasis
    r_idx = _pick_band(800)   # NIR  → Red channel
    g_idx = _pick_band(671)   # Red  → Green channel
    b_idx = _pick_band(549)   # Green → Blue channel

    rgb = np.stack([cube[:, :, r_idx],
                    cube[:, :, g_idx],
                    cube[:, :, b_idx]], axis=-1)

    # Normalise each channel to [0, 1] ignoring NaN
    for ch in range(3):
        layer = rgb[:, :, ch]
        valid = layer[~np.isnan(layer)]
        if len(valid) > 0:
            lo, hi = np.nanpercentile(valid, [2, 98])
            layer = np.clip((layer - lo) / (hi - lo + 1e-8), 0, 1)
            rgb[:, :, ch] = layer
    rgb = np.nan_to_num(rgb, nan=0.0)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb)
    ax.set_title(f"False-Colour Composite  (NIR / Red / Green)\n"
                 f"Bands: {bands[r_idx]}, {bands[g_idx]}, {bands[b_idx]}",
                 fontsize=13)
    ax.set_xlabel("Width")
    ax.set_ylabel("Height")
    path_fc = os.path.join(out, "false_color_composite.png")
    plt.tight_layout()
    plt.savefig(path_fc, dpi=150)
    plt.close()
    print(f"[CUBE] Saved false-colour → {path_fc}")

    # ── 4b.  Single-band heatmap (mid-range band) ───────────────────
    mid = len(bands) // 2
    band_img = cube[:, :, mid].copy()
    band_img = np.nan_to_num(band_img, nan=0.0)

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(band_img, cmap="viridis")
    ax.set_title(f"Single Band Heatmap — {bands[mid]} "
                 f"({int(bands[mid][1:])} nm)", fontsize=13)
    ax.set_xlabel("Width")
    ax.set_ylabel("Height")
    plt.colorbar(im, ax=ax, label="Reflectance")
    plt.tight_layout()
    path_hm = os.path.join(out, "single_band_heatmap.png")
    plt.savefig(path_hm, dpi=150)
    plt.close()
    print(f"[CUBE] Saved heatmap     → {path_hm}")

    # ── 4c.  Spectral profile of a random valid pixel ────────────────
    H, W = cube_data["height"], cube_data["width"]
    # Find a valid (non-NaN) pixel
    valid_mask = ~np.isnan(cube[:, :, 0])
    valid_coords = np.argwhere(valid_mask)
    idx = valid_coords[np.random.randint(len(valid_coords))]
    pixel_spectrum = cube[idx[0], idx[1], :]
    wavelengths = [int(b[1:]) for b in bands]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(wavelengths, pixel_spectrum, color="#2196F3", linewidth=1.5)
    ax.fill_between(wavelengths, pixel_spectrum, alpha=0.15, color="#2196F3")
    ax.set_title(f"Spectral Profile — Pixel ({idx[0]}, {idx[1]})", fontsize=13)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path_sp = os.path.join(out, "spectral_profile.png")
    plt.savefig(path_sp, dpi=150)
    plt.close()
    print(f"[CUBE] Saved profile     → {path_sp}")


# ─────────────────────────────────────────────────────────────────────
# 5.  Summary report
# ─────────────────────────────────────────────────────────────────────
def _print_summary(cube_data: dict) -> None:
    """Print a formatted summary of the cube dimensions."""
    print("\n" + "=" * 60)
    print("  HYPERSPECTRAL CUBE — SUMMARY")
    print("=" * 60)
    print(f"  Height (H)        : {cube_data['height']}")
    print(f"  Width  (W)        : {cube_data['width']}")
    print(f"  Bands             : {cube_data['num_bands']}")
    print(f"  Cube shape        : {cube_data['cube'].shape}")
    print(f"  Total pixels      : {cube_data['height'] * cube_data['width']}")
    print(f"  Valid samples     : {cube_data['num_samples']}")
    print(f"  Padded (NaN) cells: {cube_data['num_padded']}")
    print(f"  Band range        : {cube_data['band_names'][0]} → "
          f"{cube_data['band_names'][-1]}")
    print(f"  Wavelength range  : {int(cube_data['band_names'][0][1:])} nm → "
          f"{int(cube_data['band_names'][-1][1:])} nm")
    print(f"  Output directory  : {config.CUBE_OUTPUT_DIR}")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────
# 6.  Entry point
# ─────────────────────────────────────────────────────────────────────
def main() -> None:
    """End-to-end: load → build cube → save → visualise → report."""
    print("=" * 60)
    print("  TASK 1 — CONVERT TABULAR DATA → HYPERSPECTRAL CUBE")
    print("=" * 60 + "\n")

    # Step 1: Load
    df, spectral_cols = load_raw_data()

    # Step 2: Build
    cube_data = build_hyperspectral_cube(df, spectral_cols)

    # Step 3: Save
    save_cube_artifacts(cube_data)

    # Step 4: Visualise
    visualize_cube(cube_data)

    # Step 5: Report
    _print_summary(cube_data)

    print("[CUBE] ✓ Task 1 complete — hyperspectral cube ready.\n")


if __name__ == "__main__":
    main()
