"""
train_disease_fertilizer.py
--------------------------
Supplies training routines for:
- Rice disease classification (MobileNetV2) -> saved_model/disease_model.h5
- Fertilizer recommendation (RandomForest) -> saved_model/fertilizer_model.pkl

Run:
    python train_disease_fertilizer.py
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import config

DEFAULT_DISEASE_ROOT = os.path.join(config.PROJECT_DIR, "RiceDiseaseDataset")
DEFAULT_FERTILIZER_CSV = os.path.join(config.PROJECT_DIR, "Fertilizer Prediction.csv")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def train_disease_model(
    data_dir: str = None,
    output_path: str = None,
    img_size: tuple = (224, 224),
    batch_size: int = 16,
    epochs: int = 25,
):
    if output_path is None:
        output_path = os.path.join(config.SAVED_MODEL_DIR, "disease_model.h5")
    if data_dir is None:
        data_dir = DEFAULT_DISEASE_ROOT

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "validation")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Rice disease dataset not found under {data_dir}."
            " Expected subfolders: train and validation."
        )

    train_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=40,
        width_shift_range=0.18,
        height_shift_range=0.18,
        shear_range=0.18,
        zoom_range=0.22,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_flow = train_gen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
    )

    val_flow = val_gen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
        seed=42,
    )

    num_classes = len(train_flow.class_indices)
    class_names = [None] * num_classes
    for label, idx in train_flow.class_indices.items():
        class_names[idx] = label

    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*img_size, 3))
    base.trainable = False

    out = base.output
    out = GlobalAveragePooling2D()(out)
    out = Dropout(0.5)(out)
    out = Dense(256, activation="relu")(out)
    out = Dropout(0.4)(out)
    out = Dense(128, activation="relu")(out)
    out = Dropout(0.2)(out)
    out = Dense(num_classes, activation="softmax")(out)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    ensure_dir(config.SAVED_MODEL_DIR)
    checkpoint_path = os.path.join(config.SAVED_MODEL_DIR, "disease_model.best.h5")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    initial_epochs = min(8, epochs)
    history = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=initial_epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if epochs > initial_epochs:
        base.trainable = True
        fine_tune_at = len(base.layers) - 50
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False
        for layer in base.layers[fine_tune_at:]:
            layer.trainable = True

        model.compile(
            optimizer=Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        print("\n[INFO] Fine-tuning the top MobileNetV2 layers...")
        fine_tune_epochs = epochs - initial_epochs
        history_fine = model.fit(
            train_flow,
            validation_data=val_flow,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )

        for key, values in history_fine.history.items():
            history.history[key].extend(values)

    val_metrics = model.evaluate(val_flow, verbose=1)
    val_loss, val_acc = val_metrics[0], val_metrics[1] if len(val_metrics) > 1 else None
    print(f"✔ Validation metrics: Loss={val_loss:.4f}, Accuracy={val_acc:.4f}" if val_acc is not None else f"✔ Validation metrics: {val_metrics}")

    preds = model.predict(val_flow, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_flow.classes

    print("\n=== Disease Validation Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    if val_acc is not None:
        print(f"✔ Final disease model validation accuracy: {val_acc:.4f}")

    model.save(output_path)
    print(f"✔ Disease model saved to {output_path}")

    if output_path.endswith(".h5"):
        keras_output = output_path[:-3] + ".keras"
        try:
            model.save(keras_output)
            print(f"✔ Disease model also saved to native Keras format: {keras_output}")
        except Exception:
            pass

    classes_path = os.path.join(config.SAVED_MODEL_DIR, "disease_classes.pkl")
    with open(classes_path, "wb") as f:
        pickle.dump(train_flow.class_indices, f)
    print(f"✔ Disease class indices saved to {classes_path}")

    return model, train_flow.class_indices, history.history


def train_fertilizer_model(
    csv_path: str = None,
    output_path: str = None,
):
    if csv_path is None:
        csv_path = DEFAULT_FERTILIZER_CSV
    if output_path is None:
        output_path = os.path.join(config.SAVED_MODEL_DIR, "fertilizer_model.pkl")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Fertilizer dataset CSV not found at {csv_path}."
            " Please download it before training."
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    feature_columns = [
        "Temparature",
        "Humidity",
        "Moisture",
        "Soil Type",
        "Crop Type",
        "Nitrogen",
        "Potassium",
        "Phosphorous",
    ]

    for col in feature_columns:
        if col not in df.columns:
            raise ValueError(f"Required fertilizer feature missing: {col}")

    target_col = "Fertilizer Name"
    if target_col not in df.columns:
        raise ValueError("Fertilizer label column not found: Fertilizer Name")

    X = df[feature_columns].copy()
    y = df[target_col].astype(str).copy()

    soil_encoder = LabelEncoder()
    X["Soil Type"] = soil_encoder.fit_transform(X["Soil Type"].astype(str))

    crop_encoder = LabelEncoder()
    X["Crop Type"] = crop_encoder.fit_transform(X["Crop Type"].astype(str))

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.3, random_state=42, stratify=y_enc
    )

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=8,
        max_features="sqrt",
        bootstrap=True,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    cv_scores = cross_val_score(model, X_scaled, y_enc, cv=5, scoring="accuracy", n_jobs=-1)
    balanced_scores = cross_val_score(model, X_scaled, y_enc, cv=5, scoring="balanced_accuracy", n_jobs=-1)
    print(f"✔ Fertilizer cross-validation accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"✔ Fertilizer cross-validation balanced accuracy: {balanced_scores.mean():.4f} ± {balanced_scores.std():.4f}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"✔ Fertilizer test accuracy: {acc:.4f}")
    print("\n=== Fertilizer Validation Report ===")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    ensure_dir(config.SAVED_MODEL_DIR)
    with open(output_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "label_encoder": le,
                "soil_encoder": soil_encoder,
                "crop_encoder": crop_encoder,
                "feature_columns": feature_columns,
            },
            f,
        )
    print(f"✔ Fertilizer model saved to {output_path}")

    return model, scaler, le, {"accuracy": acc}


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    try:
        disease_model, class_map, disease_history = train_disease_model()
    except Exception as e:
        print("[ERROR] Disease model training failed:", str(e))
        disease_model = None
        disease_history = None

    try:
        fertilizer_model, scaler, label_encoder, fertilizer_metrics = train_fertilizer_model()
    except Exception as e:
        print("[ERROR] Fertilizer model training failed:", str(e))
        fertilizer_model = None
        fertilizer_metrics = None

    if disease_history is not None:
        disease_val_acc = disease_history.get("val_accuracy", [None])[-1] if "val_accuracy" in disease_history else None
        if disease_val_acc is not None:
            print(f"\n[SUMMARY] Disease model final validation accuracy: {disease_val_acc:.4f}")

    if fertilizer_metrics is not None and "accuracy" in fertilizer_metrics:
        print(f"[SUMMARY] Fertilizer model validation accuracy: {fertilizer_metrics['accuracy']:.4f}")

    try:
        from smart_agriculture_pipeline import predict_agriculture

        sample_spectral = np.linspace(0.02, 0.98, 131, dtype=np.float32)
        sample_soil = {"N": 30.0, "P": 6.5, "K": 22.0, "moisture": 0.42}
        sample_image_path = os.path.join(os.path.dirname(__file__), "sample_leaf.jpg")

        if not os.path.exists(sample_image_path):
            print("[WARNING] sample_leaf.jpg is missing; skip pipeline validation.")
        else:
            result = predict_agriculture(
                spectral_data=sample_spectral,
                image_path=sample_image_path,
                soil_data=sample_soil,
                disease_model=disease_model,
                fertilizer_model=fertilizer_model,
            )
            print("\n>>> Validation result:", result)
    except Exception as e:
        print("[ERROR] Pipeline validation failed:", str(e))
