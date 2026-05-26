"""
gradcam_spectral.py
-------------------
Implements 1D Grad-CAM for the 3D CNN model to highlight the spectral 
bands (wavelengths) that are most discriminative for each crop class.
Generates a visualization overlaying the attention map on the reflectance curve.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import load_and_preprocess

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None, task="crop_output"):
    # We create a model that maps the input image to the activations
    # of the last conv layer as well as the output predictions
    grad_model = tf.keras.models.Model(
        model.inputs, 
        [model.get_layer(last_conv_layer_name).output, model.get_layer(task).output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # 3D CNN: grads shape is (batch, H, W, D, filters) -> here (1, 1, 1, bands/pool, filters)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2, 3))

    last_conv_layer_output = last_conv_layer_output[0]
    
    # Multiply each channel by "how important this channel is"
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def plot_gradcam_overlay(spectral_profile, heatmap, wavelengths, crop_name, out_filename):
    plt.figure(figsize=(10, 5))
    
    # Heatmap needs to be interpolated back to the original number of bands
    # The last conv layer pooled the bands (e.g., /2), so we resize:
    from scipy.interpolate import interp1d
    x_heat = np.linspace(0, 1, len(heatmap))
    x_orig = np.linspace(0, 1, len(spectral_profile))
    f = interp1d(x_heat, heatmap, kind='linear')
    heatmap_resized = f(x_orig)
    
    # Clip and normalize just in case
    heatmap_resized = np.clip(heatmap_resized, 0, 1)
    
    # Plot original spectral profile
    plt.plot(wavelengths, spectral_profile, color='black', lw=2, label="Reflectance")
    
    # Overlay heatmap as colored scatter or background shading
    plt.scatter(wavelengths, spectral_profile, c=heatmap_resized, cmap='jet', 
                s=50, zorder=5, label="Grad-CAM Attention")
    
    # Add colored background span based on heatmap intensity
    for i in range(len(wavelengths) - 1):
        plt.axvspan(wavelengths[i], wavelengths[i+1], color=plt.cm.jet(heatmap_resized[i]), alpha=0.3)
        
    plt.title(f'Spectral Grad-CAM: {crop_name}', fontsize=14, pad=15)
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.ylabel('Normalized Reflectance', fontsize=12)
    plt.grid(alpha=0.3)
    
    # Custom colorbar
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm)
    cbar.set_label('Importance', rotation=270, labelpad=15)
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(config.FIGURES_DIR, out_filename)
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
    
    # Find the last Conv3D layer
    last_conv_layer_name = None
    for layer in reversed(model.layers):
        if "conv3d" in layer.name:
            last_conv_layer_name = layer.name
            break
            
    if not last_conv_layer_name:
        print("[ERROR] No Conv3D layer found in model.")
        return
        
    crop_labels = data["label_encoder"].classes_
    y_true = np.argmax(data["y_crop_test"], axis=1)
    
    # We need the original wavelength values
    # They range from CUBE_SPECTRAL_START to CUBE_SPECTRAL_END roughly
    num_bands = data["X_test"].shape[3]
    wavelengths = np.linspace(config.CUBE_SPECTRAL_START, config.CUBE_SPECTRAL_END, num_bands)
    
    # Generate Grad-CAM for one typical sample per class
    for class_idx, class_name in enumerate(crop_labels):
        # Find a correctly predicted sample for this class
        class_samples = np.where(y_true == class_idx)[0]
        if len(class_samples) == 0:
            continue
            
        # Try to find a correct prediction
        sample_idx = class_samples[0]
        for idx in class_samples:
            img_array = data["X_test"][idx:idx+1]
            c_prob, _ = model.predict(img_array, verbose=0)
            if np.argmax(c_prob) == class_idx:
                sample_idx = idx
                break
                
        img_array = data["X_test"][sample_idx:sample_idx+1]
        
        # 1. Generate heatmap
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=class_idx)
        
        # 2. Extract 1D spectral profile (flatten spatial dims)
        spectral_profile = img_array[0, 0, 0, :, 0]
        
        # 3. Plot overlay
        out_filename = f"gradcam_crop_{class_name}.png"
        plot_gradcam_overlay(spectral_profile, heatmap, wavelengths, class_name, out_filename)

if __name__ == "__main__":
    main()
