"""
ablation_study.py
-----------------
Conducts an ablation study to quantify the impact of design choices in the 3D CNN:
- Baseline (Full model)
- No Gaussian Noise
- No Label Smoothing (Health task)
- No L2 Regularization
- Single-task (Crop only)
- Single-task (Health only)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv3D, MaxPooling3D, BatchNormalization, Activation, Flatten, Dense, Dropout, GaussianNoise
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.regularizers import l2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import load_and_preprocess

# Helper to build ablation models
def build_ablation_model(num_bands, num_classes, ablation_type="none"):
    """
    ablation_type: 
    'none' (full model)
    'no_noise'
    'no_l2'
    'crop_only'
    'health_only'
    """
    reg = l2(config.L2_REGULARIZATION) if ablation_type != "no_l2" else None
    
    inp = Input(shape=(config.PATCH_HEIGHT, config.PATCH_WIDTH, num_bands, 1))
    
    x = inp
    if ablation_type != "no_noise":
        x = GaussianNoise(0.05)(x)
        
    # Shared blocks
    x = Conv3D(32, (1, 1, 7), padding="same", kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    x = Conv3D(64, (1, 1, 5), padding="same", kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    x = Conv3D(128, (1, 1, 3), padding="same", kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    x = MaxPooling3D((1, 1, 2))(x)
    x = Flatten()(x)
    x = Dense(256, activation="relu", kernel_regularizer=reg)(x)
    x = Dropout(0.5)(x)
    
    outputs = []
    loss = {}
    metrics = {}
    
    # Crop head
    if ablation_type != "health_only":
        c = Dense(128, activation="relu", kernel_regularizer=reg)(x)
        c = Dropout(0.4)(c)
        c_out = Dense(num_classes, activation="softmax", name="crop_output")(c)
        outputs.append(c_out)
        loss["crop_output"] = "categorical_crossentropy"
        metrics["crop_output"] = ["accuracy"]
        
    # Health head
    if ablation_type != "crop_only":
        h = Dense(64, activation="relu", kernel_regularizer=reg)(x)
        h = Dropout(0.4)(h)
        h_out = Dense(1, activation="sigmoid", name="health_output")(h)
        outputs.append(h_out)
        
        # Another ablation: no label smoothing
        ls = config.LABEL_SMOOTHING if ablation_type != "no_smoothing" else 0.0
        loss["health_output"] = BinaryCrossentropy(label_smoothing=ls)
        metrics["health_output"] = ["accuracy"]
        
    model = Model(inputs=inp, outputs=outputs)
    model.compile(optimizer="adam", loss=loss, metrics=metrics)
    return model

def main():
    print("Loading data for ablation study...")
    data = load_and_preprocess()
    
    ablations = [
        "none", "no_noise", "no_l2", "no_smoothing", "crop_only", "health_only"
    ]
    
    results = []
    
    for ab in ablations:
        print(f"\n--- Training Ablation: {ab} ---")
        model = build_ablation_model(data["num_bands"], data["num_classes"], ab)
        
        # Prepare targets
        y_train = {}
        y_test = {}
        
        if ab != "health_only":
            y_train["crop_output"] = data["y_crop_train"]
            y_test["crop_output"] = data["y_crop_test"]
        if ab != "crop_only":
            y_train["health_output"] = data["y_health_train"]
            y_test["health_output"] = data["y_health_test"]
            
        es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=0)
        
        model.fit(
            data["X_train"], y_train,
            validation_data=(data["X_test"], y_test),
            epochs=60, batch_size=32, callbacks=[es], verbose=0
        )
        
        # Evaluate
        if len(model.outputs) > 1:
            c_prob, h_prob = model.predict(data["X_test"], verbose=0)
        else:
            if ab == "crop_only":
                c_prob = model.predict(data["X_test"], verbose=0)
                h_prob = None
            else:
                h_prob = model.predict(data["X_test"], verbose=0)
                c_prob = None
                
        c_acc = accuracy_score(np.argmax(data["y_crop_test"], axis=1), np.argmax(c_prob, axis=1)) if c_prob is not None else None
        h_acc = accuracy_score(data["y_health_test"].flatten(), (h_prob.flatten() >= 0.5).astype(int)) if h_prob is not None else None
        
        results.append({
            "Configuration": ab,
            "Crop Accuracy": c_acc,
            "Health Accuracy": h_acc
        })
        
        print(f"Result: Crop Acc = {c_acc}, Health Acc = {h_acc}")
        
    # Save results
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Saved ablation results to {out_path}")

if __name__ == "__main__":
    main()
