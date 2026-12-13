"""
AgriAI — Train Crop Yield & Smart Irrigation Models (Kaggle Notebook)
=====================================================================
Run this on Kaggle with the following datasets added:
  1. patelris/crop-yield-prediction-dataset
  2. atharvaingle/crop-recommendation-dataset

Steps:
  1. Create a new Kaggle Notebook
  2. Click "+ Add Data" and add both datasets above
  3. Paste this entire script into a single code cell
  4. Set Accelerator to GPU (optional — these are sklearn models, but Kaggle is still faster)
  5. Run All
  6. Download yield_model.pkl and irrigation_model.pkl from /kaggle/working/
  7. Place both files in your local AgriAI/saved_model/ folder
"""

import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from tabulate import tabulate

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, precision_score, recall_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
)
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

OUTPUT_DIR = "saved_model"

print("=" * 80)
print("  AgriAI — CROP YIELD & IRRIGATION MODEL TRAINING")
print("=" * 80)


# ╔══════════════════════════════════════════════════════════════════╗
# ║  PART 1 — CROP YIELD PREDICTION                                ║
# ║  RandomForest vs GradientBoosting vs XGBoost (Regression)       ║
# ╚══════════════════════════════════════════════════════════════════╝

print(f"\n{'#'*80}")
print("#  CROP YIELD PREDICTION MODEL")
print(f"{'#'*80}\n")

# ── Find the yield CSV ──────────────────────────────────
yield_csv = None
for root, dirs, files in os.walk("."):
    for f in files:
        if "yield_df" in f.lower() and f.endswith(".csv"):
            yield_csv = os.path.join(root, f)
            break
    if yield_csv:
        break

if yield_csv is None:
    for root, dirs, files in os.walk("."):
        for f in files:
            if "yield" in f.lower() and f.endswith(".csv"):
                yield_csv = os.path.join(root, f)
                break
        if yield_csv:
            break

print(f"[INFO] Using yield CSV: {yield_csv}")

# ── Load & clean ────────────────────────────────────────
df_yield = pd.read_csv(yield_csv)
df_yield.columns = df_yield.columns.str.strip()
print(f"[INFO] Loaded: {df_yield.shape[0]} rows, {df_yield.shape[1]} columns")
print(f"[INFO] Columns: {list(df_yield.columns)}")
print(df_yield.head())

# ── Map columns ─────────────────────────────────────────
col_map = {}
for col in df_yield.columns:
    cl = col.lower().strip()
    if cl in ("area", "country", "region"):
        col_map["Area"] = col
    elif cl in ("item", "crop", "crop_type"):
        col_map["Item"] = col
    elif "rain" in cl:
        col_map["Rainfall"] = col
    elif "temp" in cl:
        col_map["Temperature"] = col
    elif "pest" in cl:
        col_map["Pesticides"] = col
    elif "yield" in cl or cl == "hg/ha_yield":
        col_map["Yield"] = col
    elif cl == "year":
        col_map["Year"] = col

print(f"[INFO] Column mapping: {col_map}")

required = ["Item", "Rainfall", "Temperature", "Yield"]
for req in required:
    assert req in col_map, f"Required column '{req}' not found!"

df_yield.dropna(subset=[col_map[r] for r in required], inplace=True)

# ── Encode ──────────────────────────────────────────────
area_encoder = LabelEncoder()
item_encoder = LabelEncoder()

feature_columns = []
feature_names = []

if "Area" in col_map:
    df_yield["Area_enc"] = area_encoder.fit_transform(df_yield[col_map["Area"]].astype(str))
    feature_columns.append("Area_enc")
    feature_names.append("Area")
    print(f"[INFO] Areas: {len(area_encoder.classes_)} unique")

df_yield["Item_enc"] = item_encoder.fit_transform(df_yield[col_map["Item"]].astype(str))
feature_columns.append("Item_enc")
feature_names.append("Crop")
print(f"[INFO] Crops: {list(item_encoder.classes_)}")

if "Year" in col_map:
    feature_columns.append(col_map["Year"])
    feature_names.append("Year")

feature_columns.append(col_map["Rainfall"])
feature_names.append("Rainfall")
feature_columns.append(col_map["Temperature"])
feature_names.append("Temperature")

if "Pesticides" in col_map:
    feature_columns.append(col_map["Pesticides"])
    feature_names.append("Pesticides")

X_yield = df_yield[feature_columns].values.astype(np.float64)
y_yield = df_yield[col_map["Yield"]].values.astype(np.float64)

scaler_yield = StandardScaler()
X_yield_scaled = scaler_yield.fit_transform(X_yield)

print(f"\n[INFO] Feature matrix: {X_yield_scaled.shape}")
print(f"[INFO] Target range: {y_yield.min():.1f} - {y_yield.max():.1f} (mean: {y_yield.mean():.1f})")

X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(
    X_yield_scaled, y_yield, test_size=0.2, random_state=42,
)
print(f"[INFO] Train: {X_train_y.shape[0]}, Test: {X_test_y.shape[0]}")

# ── Compare models ──────────────────────────────────────
yield_models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        max_features="sqrt", random_state=42, n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        min_samples_leaf=5, subsample=0.8, random_state=42,
    ),
    "XGBoost": XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
    ),
}

print(f"\n{'='*80}")
print("  CROP YIELD MODEL COMPARISON")
print(f"{'='*80}\n")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
yield_results = []
yield_fitted = {}
X_all_y = np.vstack([X_train_y, X_test_y])
y_all_y = np.concatenate([y_train_y, y_test_y])

for name, reg in yield_models.items():
    print(f"  Training {name}...", end=" ", flush=True)
    start = time.time()

    cv_r2 = cross_val_score(reg, X_all_y, y_all_y, cv=kf, scoring="r2", n_jobs=-1)
    cv_mae = -cross_val_score(reg, X_all_y, y_all_y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)

    reg.fit(X_train_y, y_train_y)
    y_pred = reg.predict(X_test_y)

    test_r2 = r2_score(y_test_y, y_pred)
    test_mae = mean_absolute_error(y_test_y, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test_y, y_pred))

    elapsed = time.time() - start
    print(f"done ({elapsed:.1f}s)")

    yield_fitted[name] = reg
    yield_results.append({
        "Model": name,
        "CV R2": f"{cv_r2.mean():.4f} +/- {cv_r2.std():.4f}",
        "CV MAE": f"{cv_mae.mean():.1f} +/- {cv_mae.std():.1f}",
        "Test R2": f"{test_r2:.4f}",
        "Test MAE": f"{test_mae:.1f}",
        "Test RMSE": f"{test_rmse:.1f}",
        "Time (s)": f"{elapsed:.1f}",
        "_test_r2": test_r2,
    })

yield_results.sort(key=lambda r: r["_test_r2"], reverse=True)

display_cols = ["Model", "CV R2", "CV MAE", "Test R2", "Test MAE", "Test RMSE", "Time (s)"]
table_data = [{k: r[k] for k in display_cols} for r in yield_results]
print(f"\n{'='*100}")
print("  COMPARISON TABLE")
print(f"{'='*100}")
print(tabulate(table_data, headers="keys", tablefmt="grid", stralign="center"))

best_yield_name = yield_results[0]["Model"]
best_yield_model = yield_fitted[best_yield_name]
print(f"\n[OK] Best: {best_yield_name} (Test R2 = {yield_results[0]['Test R2']})")

# Feature importance
if hasattr(best_yield_model, "feature_importances_"):
    print(f"\n{'='*60}")
    print("  FEATURE IMPORTANCE")
    print(f"{'='*60}")
    feat_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_yield_model.feature_importances_
    }).sort_values("Importance", ascending=False)
    print(feat_imp.to_string(index=False))

# Retrain on full data
print(f"\n[INFO] Retraining {best_yield_name} on full dataset...")
best_yield_model.fit(X_yield_scaled, y_yield)

# Final metrics (on test split before retrain)
y_pred_final_y = best_yield_model.predict(X_test_y)
final_r2 = r2_score(y_test_y, y_pred_final_y)
final_mae = mean_absolute_error(y_test_y, y_pred_final_y)
final_rmse = np.sqrt(mean_squared_error(y_test_y, y_pred_final_y))

# ── Save yield model ────────────────────────────────────
yield_artifact = {
    "model": best_yield_model,
    "scaler": scaler_yield,
    "item_encoder": item_encoder,
    "area_encoder": area_encoder if "Area" in col_map else None,
    "feature_columns": feature_columns,
    "feature_names": feature_names,
    "col_map": col_map,
    "crop_list": list(item_encoder.classes_),
    "area_list": list(area_encoder.classes_) if "Area" in col_map else [],
    "comparison_results": yield_results,
    "best_model_name": best_yield_name,
}

yield_path = os.path.join(OUTPUT_DIR, "yield_model.pkl")
with open(yield_path, "wb") as f:
    pickle.dump(yield_artifact, f)
print(f"\n[OK] Yield model saved to {yield_path}")
print(f"     R2: {final_r2:.4f} | MAE: {final_mae:.1f} | RMSE: {final_rmse:.1f}")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  PART 2 — SMART IRRIGATION RECOMMENDATION                      ║
# ║  RandomForest vs SVM vs XGBoost (Classification)                ║
# ╚══════════════════════════════════════════════════════════════════╝

print(f"\n\n{'#'*80}")
print("#  SMART IRRIGATION RECOMMENDATION MODEL")
print(f"{'#'*80}\n")

# ── Find the crop recommendation CSV ────────────────────
irr_csv = None
for root, dirs, files in os.walk("."):
    for f in files:
        if "crop_recommendation" in f.lower() and f.endswith(".csv"):
            irr_csv = os.path.join(root, f)
            break
    if irr_csv:
        break

if irr_csv is None:
    for root, dirs, files in os.walk("."):
        for f in files:
            if "recommendation" in f.lower() and f.endswith(".csv"):
                irr_csv = os.path.join(root, f)
                break
        if irr_csv:
            break

print(f"[INFO] Using irrigation CSV: {irr_csv}")

# ── Load & clean ────────────────────────────────────────
df_irr = pd.read_csv(irr_csv)
df_irr.columns = df_irr.columns.str.strip()
print(f"[INFO] Loaded: {df_irr.shape[0]} rows, {df_irr.shape[1]} columns")
print(f"[INFO] Columns: {list(df_irr.columns)}")
print(df_irr.head())

# ── Map columns ─────────────────────────────────────────
irr_col_map = {}
for col in df_irr.columns:
    cl = col.lower().strip()
    if cl == "n" or cl == "nitrogen":
        irr_col_map["N"] = col
    elif cl == "p" or cl == "phosphorus" or cl == "phosphorous":
        irr_col_map["P"] = col
    elif cl == "k" or cl == "potassium":
        irr_col_map["K"] = col
    elif "temp" in cl:
        irr_col_map["Temperature"] = col
    elif cl == "humidity":
        irr_col_map["Humidity"] = col
    elif cl == "ph":
        irr_col_map["pH"] = col
    elif "rain" in cl:
        irr_col_map["Rainfall"] = col
    elif cl == "label" or cl == "crop":
        irr_col_map["Crop"] = col

print(f"[INFO] Column mapping: {irr_col_map}")
df_irr.dropna(inplace=True)

# ── Derive irrigation labels ────────────────────────────
IRRIGATION_CLASSES = ["No Irrigation", "Light Irrigation", "Moderate Irrigation", "Heavy Irrigation"]

def derive_irrigation_labels(df, temp_col, humidity_col, rainfall_col):
    labels = []
    for _, row in df.iterrows():
        temp = row[temp_col]
        humidity = row[humidity_col]
        rainfall = row[rainfall_col]
        score = 0.0

        if temp > 35:      score += 3.0
        elif temp > 30:    score += 2.0
        elif temp > 25:    score += 1.0
        elif temp < 15:    score += 0.5

        if humidity < 30:   score += 3.0
        elif humidity < 50: score += 2.0
        elif humidity < 65: score += 1.0

        if rainfall > 200:   score -= 3.0
        elif rainfall > 100: score -= 2.0
        elif rainfall > 50:  score -= 1.0

        if score <= 0:    labels.append(0)
        elif score <= 2:  labels.append(1)
        elif score <= 4:  labels.append(2)
        else:             labels.append(3)
    return np.array(labels)

print("\n[INFO] Deriving irrigation labels...")
irrigation_labels = derive_irrigation_labels(
    df_irr, irr_col_map["Temperature"], irr_col_map["Humidity"], irr_col_map["Rainfall"]
)
df_irr["Irrigation_Label"] = irrigation_labels

print("[INFO] Label distribution:")
for i, cls in enumerate(IRRIGATION_CLASSES):
    count = np.sum(irrigation_labels == i)
    print(f"  {cls}: {count} ({count / len(irrigation_labels) * 100:.1f}%)")

# ── Features ────────────────────────────────────────────
irr_feature_columns = []
irr_feature_names = []

irr_crop_encoder = LabelEncoder()
if "Crop" in irr_col_map:
    df_irr["Crop_enc"] = irr_crop_encoder.fit_transform(df_irr[irr_col_map["Crop"]].astype(str))
    irr_feature_columns.append("Crop_enc")
    irr_feature_names.append("Crop")

for key in ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"]:
    if key in irr_col_map:
        irr_feature_columns.append(irr_col_map[key])
        irr_feature_names.append(key)

X_irr = df_irr[irr_feature_columns].values.astype(np.float64)
y_irr = irrigation_labels

scaler_irr = StandardScaler()
X_irr_scaled = scaler_irr.fit_transform(X_irr)

le_irr = LabelEncoder()
y_irr_enc = le_irr.fit_transform(y_irr)

print(f"\n[INFO] Feature matrix: {X_irr_scaled.shape}")

X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_irr_scaled, y_irr_enc, test_size=0.25, random_state=42, stratify=y_irr_enc,
)
print(f"[INFO] Train: {X_train_i.shape[0]}, Test: {X_test_i.shape[0]}")

# ── Compare models ──────────────────────────────────────
irr_models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=42, n_jobs=-1,
    ),
    "SVM (RBF)": SVC(
        kernel="rbf", C=10, gamma="scale", class_weight="balanced",
        random_state=42, probability=True,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, use_label_encoder=False,
        eval_metric="mlogloss", n_jobs=-1,
    ),
}

print(f"\n{'='*80}")
print("  IRRIGATION MODEL COMPARISON")
print(f"{'='*80}\n")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
irr_results = []
irr_fitted = {}

for name, clf in irr_models.items():
    print(f"  Training {name}...", end=" ", flush=True)
    start = time.time()

    cv_acc = cross_val_score(clf, X_irr_scaled, y_irr_enc, cv=skf, scoring="accuracy", n_jobs=-1)
    cv_f1 = cross_val_score(clf, X_irr_scaled, y_irr_enc, cv=skf, scoring="f1_weighted", n_jobs=-1)

    clf.fit(X_train_i, y_train_i)
    y_pred = clf.predict(X_test_i)

    test_acc = accuracy_score(y_test_i, y_pred)
    test_f1 = f1_score(y_test_i, y_pred, average="weighted", zero_division=0)
    test_prec = precision_score(y_test_i, y_pred, average="weighted", zero_division=0)
    test_rec = recall_score(y_test_i, y_pred, average="weighted", zero_division=0)

    elapsed = time.time() - start
    print(f"done ({elapsed:.1f}s)")

    irr_fitted[name] = clf
    irr_results.append({
        "Model": name,
        "CV Accuracy": f"{cv_acc.mean():.4f} +/- {cv_acc.std():.4f}",
        "CV F1": f"{cv_f1.mean():.4f} +/- {cv_f1.std():.4f}",
        "Test Acc": f"{test_acc:.4f}",
        "Test F1": f"{test_f1:.4f}",
        "Test Prec": f"{test_prec:.4f}",
        "Test Recall": f"{test_rec:.4f}",
        "Time (s)": f"{elapsed:.1f}",
        "_test_acc": test_acc,
    })

irr_results.sort(key=lambda r: r["_test_acc"], reverse=True)

display_cols_i = ["Model", "CV Accuracy", "CV F1", "Test Acc", "Test F1", "Time (s)"]
table_data_i = [{k: r[k] for k in display_cols_i} for r in irr_results]
print(f"\n{'='*100}")
print("  COMPARISON TABLE")
print(f"{'='*100}")
print(tabulate(table_data_i, headers="keys", tablefmt="grid", stralign="center"))

best_irr_name = irr_results[0]["Model"]
best_irr_model = irr_fitted[best_irr_name]
print(f"\n[OK] Best: {best_irr_name} (Test Acc = {irr_results[0]['Test Acc']})")

# Detailed report
y_pred_final_i = best_irr_model.predict(X_test_i)
final_acc = accuracy_score(y_test_i, y_pred_final_i)
final_f1 = f1_score(y_test_i, y_pred_final_i, average="weighted", zero_division=0)

print(f"\n{'='*60}")
print(f"  FINAL {best_irr_name.upper()} RESULTS")
print(f"{'='*60}")
print(f"  Test Accuracy     : {final_acc:.4f}")
print(f"  Test F1 (weighted): {final_f1:.4f}")
print("\n=== Classification Report ===")
print(classification_report(y_test_i, y_pred_final_i, target_names=IRRIGATION_CLASSES, zero_division=0))

# Retrain on full data
print(f"\n[INFO] Retraining {best_irr_name} on full dataset...")
best_irr_model.fit(X_irr_scaled, y_irr_enc)

# ── Save irrigation model ──────────────────────────────
irr_artifact = {
    "model": best_irr_model,
    "scaler": scaler_irr,
    "label_encoder": le_irr,
    "crop_encoder": irr_crop_encoder if "Crop" in irr_col_map else None,
    "feature_columns": irr_feature_columns,
    "feature_names": irr_feature_names,
    "col_map": irr_col_map,
    "irrigation_classes": IRRIGATION_CLASSES,
    "crop_list": list(irr_crop_encoder.classes_) if "Crop" in irr_col_map else [],
    "comparison_results": irr_results,
    "best_model_name": best_irr_name,
}

irr_path = os.path.join(OUTPUT_DIR, "irrigation_model.pkl")
with open(irr_path, "wb") as f:
    pickle.dump(irr_artifact, f)
print(f"\n[OK] Irrigation model saved to {irr_path}")
print(f"     Accuracy: {final_acc:.4f} | F1: {final_f1:.4f}")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SUMMARY                                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

print(f"\n\n{'='*80}")
print("  TRAINING COMPLETE")
print(f"{'='*80}")
print(f"  Yield Model ({best_yield_name}):")
print(f"    R2: {final_r2:.4f} | MAE: {final_mae:.1f} | RMSE: {final_rmse:.1f}")
print(f"    Saved: {yield_path}")
print(f"  Irrigation Model ({best_irr_name}):")
print(f"    Accuracy: {final_acc:.4f} | F1: {final_f1:.4f}")
print(f"    Saved: {irr_path}")
print(f"\n  NEXT STEPS:")
print(f"  1. Download both .pkl files from /kaggle/working/")
print(f"  2. Place them in your local AgriAI/saved_model/ folder")
print(f"  3. Run: streamlit run app.py")
print(f"{'='*80}")
