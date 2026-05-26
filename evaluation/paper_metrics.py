"""
paper_metrics.py
----------------
Evaluates the multi-task 3D CNN against baseline models (RF, SVM, 1D CNN, 1D Transformer)
using 5-fold Stratified Cross-Validation. Computes paper-grade metrics (Precision, Recall, F1, Kappa)
and saves the results to a JSON file for the PWA dashboard and paper tables.
"""

import os
import re
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import Input, Model, Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization,
    LayerNormalization, MultiHeadAttention, Add, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf

# Add parent directory to path to import config and models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import data_loader
from model import build_model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

def get_data_for_cv():
    """Loads and preprocesses the full dataset without splitting it."""
    dataset_dir = data_loader.download_dataset()
    csv_path = data_loader._find_csv(dataset_dir)
    df = pd.read_csv(csv_path)
    
    spectral_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"X\d+", c)],
        key=lambda c: int(c[1:]),
    )
    df = df.dropna(subset=spectral_cols + ["Crop"]).reset_index(drop=True)
    X = df[spectral_cols].values.astype(np.float32)
    
    veg_indices = data_loader._compute_vegetation_indices(df, spectral_cols)
    health_labels = data_loader._derive_health_labels(veg_indices).astype(np.float32)
    
    le = LabelEncoder()
    crop_labels_int = le.fit_transform(df["Crop"].values)
    crop_labels_onehot = to_categorical(crop_labels_int)
    
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    num_bands = X.shape[1]
    X_3d = X.reshape(-1, config.PATCH_HEIGHT, config.PATCH_WIDTH, num_bands, 1)
    
    return X_3d, crop_labels_int, crop_labels_onehot, health_labels, le, num_bands

def _flatten(X): return X.reshape(X.shape[0], -1)
def _to_1d_input(X): return _flatten(X).reshape(X.shape[0], X.shape[3], 1)

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention and Normalization
    x = LayerNormalization(epsilon=1e-6)(inputs)
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = Dropout(dropout)(x)
    res = Add()([x, inputs])

    # Feed Forward Part
    x = LayerNormalization(epsilon=1e-6)(res)
    x = Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = Dropout(dropout)(x)
    x = Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return Add()([x, res])

def build_1d_transformer(num_bands, num_classes):
    inputs = Input(shape=(num_bands, 1))
    x = transformer_encoder(inputs, head_size=64, num_heads=4, ff_dim=128, dropout=0.1)
    x = transformer_encoder(x, head_size=64, num_heads=4, ff_dim=128, dropout=0.1)
    x = GlobalAveragePooling1D(data_format="channels_last")(x)
    
    # Crop head
    crop_out = Dense(128, activation="relu")(x)
    crop_out = Dropout(0.4)(crop_out)
    crop_out = Dense(num_classes, activation="softmax", name="crop")(crop_out)
    
    # Health head
    health_out = Dense(64, activation="relu")(x)
    health_out = Dropout(0.4)(health_out)
    health_out = Dense(1, activation="sigmoid", name="health")(health_out)
    
    model = Model(inputs=inputs, outputs=[crop_out, health_out])
    model.compile(optimizer="adam", 
                  loss={"crop": "categorical_crossentropy", "health": "binary_crossentropy"},
                  metrics={"crop": "accuracy", "health": "accuracy"})
    return model

def build_1d_cnn_multitask(num_bands, num_classes):
    inputs = Input(shape=(num_bands, 1))
    x = Conv1D(32, 7, padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = Conv1D(64, 5, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Conv1D(128, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    
    # Crop head
    crop_out = Dense(128, activation="relu")(x)
    crop_out = Dropout(0.4)(crop_out)
    crop_out = Dense(num_classes, activation="softmax", name="crop")(crop_out)
    
    # Health head
    health_out = Dense(64, activation="relu")(x)
    health_out = Dropout(0.4)(health_out)
    health_out = Dense(1, activation="sigmoid", name="health")(health_out)
    
    model = Model(inputs=inputs, outputs=[crop_out, health_out])
    model.compile(optimizer="adam", 
                  loss={"crop": "categorical_crossentropy", "health": "binary_crossentropy"},
                  metrics={"crop": "accuracy", "health": "accuracy"})
    return model

def evaluate_predictions(y_true, y_pred, is_binary=False):
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    if is_binary:
        f1 = f1_score(y_true, y_pred)
        f1_macro = f1
    else:
        f1 = f1_score(y_true, y_pred, average="weighted")
        f1_macro = f1_score(y_true, y_pred, average="macro")
    return {"accuracy": acc, "balanced_accuracy": bacc, "f1_weighted": f1, "f1_macro": f1_macro, "kappa": kappa}

def main():
    print("Loading data for CV...")
    X, y_crop_int, y_crop_onehot, y_health, le, num_bands = get_data_for_cv()
    num_classes = len(le.classes_)
    
    # For stratified split, we combine crop and health into a single label to stratify properly
    y_strat = [f"{c}_{h}" for c, h in zip(y_crop_int, y_health)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {
        "Random Forest": {"crop": [], "health": [], "train_time": [], "infer_time": [], "params": "N/A"},
        "SVM (RBF)": {"crop": [], "health": [], "train_time": [], "infer_time": [], "params": "N/A"},
        "1D CNN": {"crop": [], "health": [], "train_time": [], "infer_time": [], "params": 0},
        "1D Transformer": {"crop": [], "health": [], "train_time": [], "infer_time": [], "params": 0},
        "Multi-Task 3D CNN (Ours)": {"crop": [], "health": [], "train_time": [], "infer_time": [], "params": 0}
    }
    
    fold = 1
    for train_idx, test_idx in skf.split(X, y_strat):
        print(f"\n--- Fold {fold}/5 ---")
        
        X_tr, X_te = X[train_idx], X[test_idx]
        yc_int_tr, yc_int_te = y_crop_int[train_idx], y_crop_int[test_idx]
        yc_oh_tr, yc_oh_te = y_crop_onehot[train_idx], y_crop_onehot[test_idx]
        yh_tr, yh_te = y_health[train_idx], y_health[test_idx]
        
        # --- Random Forest ---
        t0 = time.time()
        rf_c = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
        rf_h = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
        rf_c.fit(_flatten(X_tr), yc_int_tr)
        rf_h.fit(_flatten(X_tr), yh_tr)
        t_train = time.time() - t0
        
        t0 = time.time()
        rf_c_pred = rf_c.predict(_flatten(X_te))
        rf_h_pred = rf_h.predict(_flatten(X_te))
        t_infer = (time.time() - t0) / len(X_te) * 1000  # ms per sample
        
        results["Random Forest"]["crop"].append(evaluate_predictions(yc_int_te, rf_c_pred))
        results["Random Forest"]["health"].append(evaluate_predictions(yh_te, rf_h_pred, True))
        results["Random Forest"]["train_time"].append(t_train)
        results["Random Forest"]["infer_time"].append(t_infer)
        
        # --- SVM ---
        t0 = time.time()
        svm_c = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
        svm_h = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
        svm_c.fit(_flatten(X_tr), yc_int_tr)
        svm_h.fit(_flatten(X_tr), yh_tr)
        t_train = time.time() - t0
        
        t0 = time.time()
        svm_c_pred = svm_c.predict(_flatten(X_te))
        svm_h_pred = svm_h.predict(_flatten(X_te))
        t_infer = (time.time() - t0) / len(X_te) * 1000
        
        results["SVM (RBF)"]["crop"].append(evaluate_predictions(yc_int_te, svm_c_pred))
        results["SVM (RBF)"]["health"].append(evaluate_predictions(yh_te, svm_h_pred, True))
        results["SVM (RBF)"]["train_time"].append(t_train)
        results["SVM (RBF)"]["infer_time"].append(t_infer)
        
        # Neural Network Setup
        X_tr_1d, X_te_1d = _to_1d_input(X_tr), _to_1d_input(X_te)
        es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=0)
        
        # --- 1D CNN ---
        cnn1d = build_1d_cnn_multitask(num_bands, num_classes)
        if fold == 1: results["1D CNN"]["params"] = cnn1d.count_params()
        
        t0 = time.time()
        cnn1d.fit(X_tr_1d, {"crop": yc_oh_tr, "health": yh_tr}, 
                  validation_data=(X_te_1d, {"crop": yc_oh_te, "health": yh_te}),
                  epochs=80, batch_size=32, callbacks=[es], verbose=0)
        t_train = time.time() - t0
        
        t0 = time.time()
        c_prob, h_prob = cnn1d.predict(X_te_1d, verbose=0)
        t_infer = (time.time() - t0) / len(X_te) * 1000
        
        results["1D CNN"]["crop"].append(evaluate_predictions(yc_int_te, np.argmax(c_prob, axis=1)))
        results["1D CNN"]["health"].append(evaluate_predictions(yh_te, (h_prob.flatten() >= 0.5).astype(int), True))
        results["1D CNN"]["train_time"].append(t_train)
        results["1D CNN"]["infer_time"].append(t_infer)
        
        # --- 1D Transformer ---
        trans = build_1d_transformer(num_bands, num_classes)
        if fold == 1: results["1D Transformer"]["params"] = trans.count_params()
        
        t0 = time.time()
        trans.fit(X_tr_1d, {"crop": yc_oh_tr, "health": yh_tr}, 
                  validation_data=(X_te_1d, {"crop": yc_oh_te, "health": yh_te}),
                  epochs=80, batch_size=32, callbacks=[es], verbose=0)
        t_train = time.time() - t0
        
        t0 = time.time()
        c_prob, h_prob = trans.predict(X_te_1d, verbose=0)
        t_infer = (time.time() - t0) / len(X_te) * 1000
        
        results["1D Transformer"]["crop"].append(evaluate_predictions(yc_int_te, np.argmax(c_prob, axis=1)))
        results["1D Transformer"]["health"].append(evaluate_predictions(yh_te, (h_prob.flatten() >= 0.5).astype(int), True))
        results["1D Transformer"]["train_time"].append(t_train)
        results["1D Transformer"]["infer_time"].append(t_infer)
        
        # --- Multi-Task 3D CNN (Ours) ---
        cnn3d = build_model(num_bands, num_classes)
        if fold == 1: results["Multi-Task 3D CNN (Ours)"]["params"] = cnn3d.count_params()
        
        # Augment 3D train set for fold
        X_tr_aug, yc_oh_tr_aug, yh_tr_aug = data_loader._augment_training_data(X_tr, yc_oh_tr, yh_tr.reshape(-1,1))
        
        t0 = time.time()
        cnn3d.fit(X_tr_aug, {"crop_output": yc_oh_tr_aug, "health_output": yh_tr_aug}, 
                  validation_data=(X_te, {"crop_output": yc_oh_te, "health_output": yh_te.reshape(-1,1)}),
                  epochs=80, batch_size=32, callbacks=[es], verbose=0)
        t_train = time.time() - t0
        
        t0 = time.time()
        c_prob, h_prob = cnn3d.predict(X_te, verbose=0)
        t_infer = (time.time() - t0) / len(X_te) * 1000
        
        results["Multi-Task 3D CNN (Ours)"]["crop"].append(evaluate_predictions(yc_int_te, np.argmax(c_prob, axis=1)))
        results["Multi-Task 3D CNN (Ours)"]["health"].append(evaluate_predictions(yh_te, (h_prob.flatten() >= 0.5).astype(int), True))
        results["Multi-Task 3D CNN (Ours)"]["train_time"].append(t_train)
        results["Multi-Task 3D CNN (Ours)"]["infer_time"].append(t_infer)
        
        fold += 1

    # Aggregate results (mean and std across folds)
    summary = {}
    for model_name, m_data in results.items():
        summary[model_name] = {
            "params": m_data["params"],
            "train_time_sec_mean": np.mean(m_data["train_time"]),
            "infer_time_ms_mean": np.mean(m_data["infer_time"]),
            "crop": {},
            "health": {}
        }
        for task in ["crop", "health"]:
            for metric in m_data[task][0].keys():
                vals = [f_data[metric] for f_data in m_data[task]]
                summary[model_name][task][f"{metric}_mean"] = np.mean(vals)
                summary[model_name][task][f"{metric}_std"] = np.std(vals)

    print("\n--- Final 5-Fold CV Summary ---")
    for model_name, s_data in summary.items():
        print(f"\n{model_name}:")
        print(f"  Crop Acc: {s_data['crop']['accuracy_mean']:.4f} ± {s_data['crop']['accuracy_std']:.4f}")
        print(f"  Health Acc: {s_data['health']['accuracy_mean']:.4f} ± {s_data['health']['accuracy_std']:.4f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\n[OK] Results saved to {out_path}")

if __name__ == "__main__":
    main()
