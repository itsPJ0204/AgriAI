"""
train_disease_fertilizer.py
--------------------------
Supplies training routines for:
- Rice disease classification (ResNet50 vs MobileNetV2 vs VGG16) -> saved_model/disease_model.h5
- Fertilizer recommendation (RandomForest vs SVM vs XGBoost) -> saved_model/fertilizer_model.pkl

Run:
    python train_disease_fertilizer.py
"""

import os
import pickle
import warnings
import time
import gc

import numpy as np
import pandas as pd
from tabulate import tabulate

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

import tensorflow as tf
from tensorflow.keras.applications import ResNet50, MobileNetV2, VGG16
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.regularizers import l2

import config

# ──────────────────────────────────────────────────────────
# PATH CONFIGURATION
# ──────────────────────────────────────────────────────────
DEFAULT_DISEASE_ROOT = os.path.join(config.PROJECT_DIR, "data")
DEFAULT_FERTILIZER_CSV = os.path.join(config.PROJECT_DIR, "Fertilizer Prediction.csv")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║   PART 1 — RICE DISEASE CLASSIFICATION                                      ║
# ║   Primary: ResNet50 | Comparison: MobileNetV2, VGG16                         ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def _build_generators_for_arch(
    train_dir, test_dir, img_size, batch_size, preprocess_fn
):
    """
    Build train (with 15% validation split) and test generators
    using the architecture-specific preprocessing function.
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.25,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=0.15,
    )

    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

    train_flow = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
        subset="training",
    )

    val_flow = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
        seed=42,
        subset="validation",
    )

    test_flow = None
    if os.path.isdir(test_dir):
        subdirs = [
            d
            for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d))
        ]
        if subdirs:
            test_flow = test_datagen.flow_from_directory(
                test_dir,
                target_size=img_size,
                batch_size=batch_size,
                class_mode="categorical",
                shuffle=False,
            )

    return train_flow, val_flow, test_flow


def _get_class_weights(train_flow):
    """Compute inverse-frequency class weights."""
    from collections import Counter

    counter = Counter(train_flow.classes)
    total = sum(counter.values())
    num_classes = len(counter)
    return {cid: total / (num_classes * cnt) for cid, cnt in counter.items()}


def _build_classification_head(base_output, num_classes):
    """Shared classification head for all architectures."""
    x = GlobalAveragePooling2D()(base_output)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation="softmax")(x)
    return predictions


def _build_resnet50(num_classes, img_size):
    base = ResNet50(
        weights="imagenet", include_top=False, input_shape=(*img_size, 3)
    )
    base.trainable = False
    predictions = _build_classification_head(base.output, num_classes)
    model = Model(inputs=base.input, outputs=predictions)
    return model, base


def _build_mobilenetv2(num_classes, img_size):
    base = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(*img_size, 3)
    )
    base.trainable = False
    predictions = _build_classification_head(base.output, num_classes)
    model = Model(inputs=base.input, outputs=predictions)
    return model, base


def _build_vgg16(num_classes, img_size):
    base = VGG16(
        weights="imagenet", include_top=False, input_shape=(*img_size, 3)
    )
    base.trainable = False
    predictions = _build_classification_head(base.output, num_classes)
    model = Model(inputs=base.input, outputs=predictions)
    return model, base


def _train_single_architecture(
    arch_name,
    build_fn,
    preprocess_fn,
    train_dir,
    test_dir,
    num_classes,
    class_names,
    class_weights,
    img_size,
    batch_size,
    epochs,
    save_dir,
):
    """
    Train a single CNN architecture through Phase 1 (head only)
    and Phase 2 (fine-tune top layers). Returns metrics dict.
    """
    print(f"\n{'━'*70}")
    print(f"  TRAINING: {arch_name}")
    print(f"{'━'*70}")

    # Build generators with architecture-specific preprocessing
    train_flow, val_flow, test_flow = _build_generators_for_arch(
        train_dir, test_dir, img_size, batch_size, preprocess_fn
    )

    # Build model
    model, base_model = build_fn(num_classes, img_size)

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(
        f"  Total params: {model.count_params():,}  |  "
        f"Base layers: {len(base_model.layers)}"
    )

    ckpt_path = os.path.join(save_dir, f"{arch_name.lower().replace(' ', '_')}_best.h5")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            ckpt_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    start_time = time.time()

    # ── Phase 1: Train head only ─────────────────────────
    initial_epochs = min(10, epochs)
    print(f"\n  Phase 1 — Head training ({initial_epochs} epochs)")

    history = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=initial_epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    # ── Phase 2: Fine-tune ───────────────────────────────
    if epochs > initial_epochs:
        base_model.trainable = True

        # Unfreeze last ~30% of base layers
        fine_tune_from = int(len(base_model.layers) * 0.7)
        for layer in base_model.layers[:fine_tune_from]:
            layer.trainable = False

        unfrozen = sum(1 for l in base_model.layers if l.trainable)
        print(f"\n  Phase 2 — Fine-tuning {unfrozen} layers")

        model.compile(
            optimizer=Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks_ft = [
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                ckpt_path,
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-8,
                verbose=1,
            ),
        ]

        remaining = epochs - initial_epochs
        history_ft = model.fit(
            train_flow,
            validation_data=val_flow,
            epochs=remaining,
            callbacks=callbacks_ft,
            class_weight=class_weights,
            verbose=1,
        )

        for key, vals in history_ft.history.items():
            history.history.setdefault(key, []).extend(vals)

    train_time = time.time() - start_time

    # ── Evaluate on validation ───────────────────────────
    val_loss, val_acc = model.evaluate(val_flow, verbose=0)
    preds_val = model.predict(val_flow, verbose=0)
    y_pred_val = np.argmax(preds_val, axis=1)
    y_true_val = val_flow.classes

    val_f1 = f1_score(y_true_val, y_pred_val, average="weighted", zero_division=0)
    val_prec = precision_score(
        y_true_val, y_pred_val, average="weighted", zero_division=0
    )
    val_rec = recall_score(
        y_true_val, y_pred_val, average="weighted", zero_division=0
    )
    val_bal = balanced_accuracy_score(y_true_val, y_pred_val)

    print(f"\n  {arch_name} Validation Results:")
    print(f"    Accuracy          : {val_acc:.4f}")
    print(f"    Balanced Accuracy : {val_bal:.4f}")
    print(f"    F1 (weighted)     : {val_f1:.4f}")
    print(f"    Precision         : {val_prec:.4f}")
    print(f"    Recall            : {val_rec:.4f}")
    print(f"    Training Time     : {train_time:.1f}s")

    print(f"\n  Classification Report — {arch_name} (Validation):")
    print(
        classification_report(
            y_true_val, y_pred_val, target_names=class_names, zero_division=0
        )
    )

    # ── Evaluate on test (if available) ──────────────────
    test_acc = None
    test_f1_score = None
    if test_flow is not None:
        t_loss, t_acc = model.evaluate(test_flow, verbose=0)
        preds_test = model.predict(test_flow, verbose=0)
        y_pred_test = np.argmax(preds_test, axis=1)
        y_true_test = test_flow.classes

        test_acc = t_acc
        test_f1_score = f1_score(
            y_true_test, y_pred_test, average="weighted", zero_division=0
        )

        print(f"\n  {arch_name} Test Results:")
        print(f"    Test Accuracy : {test_acc:.4f}")
        print(f"    Test F1       : {test_f1_score:.4f}")
        print(
            classification_report(
                y_true_test,
                y_pred_test,
                target_names=class_names,
                zero_division=0,
            )
        )

        cm = confusion_matrix(y_true_test, y_pred_test)
        print(f"\n  Confusion Matrix — {arch_name}:")
        print(
            pd.DataFrame(cm, index=class_names, columns=class_names).to_string()
        )

    metrics = {
        "arch_name": arch_name,
        "val_accuracy": val_acc,
        "val_balanced_accuracy": val_bal,
        "val_f1_weighted": val_f1,
        "val_precision": val_prec,
        "val_recall": val_rec,
        "val_loss": val_loss,
        "test_accuracy": test_acc,
        "test_f1_weighted": test_f1_score,
        "train_time_sec": round(train_time, 1),
        "total_params": model.count_params(),
    }

    return model, metrics, history.history


def train_disease_model(
    data_dir: str = None,
    output_path: str = None,
    img_size: tuple = (224, 224),
    batch_size: int = 16,
    epochs: int = 30,
):
    """
    Train and compare ResNet50, MobileNetV2, VGG16 on rice disease dataset.
    Saves the primary model (ResNet50) and prints comparison table.
    """
    if output_path is None:
        output_path = os.path.join(config.SAVED_MODEL_DIR, "disease_model.h5")
    if data_dir is None:
        data_dir = DEFAULT_DISEASE_ROOT

    train_dir = os.path.join(data_dir, "train_images")
    test_dir = os.path.join(data_dir, "test_images")
    csv_path = os.path.join(data_dir, "train.csv")

    # ── Validate paths ───────────────────────────────────
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training images not found at: {train_dir}\n"
            "Expected structure:\n"
            "  data/\n"
            "  ├── train_images/\n"
            "  │   ├── blast/\n"
            "  │   ├── brown_spot/\n"
            "  │   └── ...\n"
            "  ├── test_images/\n"
            "  └── train.csv"
        )

    if os.path.exists(csv_path):
        meta_df = pd.read_csv(csv_path)
        print(f"[INFO] train.csv loaded — {len(meta_df)} rows")
        print(f"[INFO] Columns: {list(meta_df.columns)}")
        print(meta_df.head(3))
    else:
        print(f"[WARNING] train.csv not found at {csv_path}")

    # ── Quick scan to get class info ─────────────────────
    temp_gen = ImageDataGenerator(preprocessing_function=resnet_preprocess)
    temp_flow = temp_gen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=1,
        class_mode="categorical",
        shuffle=False,
    )
    num_classes = len(temp_flow.class_indices)
    class_names = [None] * num_classes
    for label, idx in temp_flow.class_indices.items():
        class_names[idx] = label
    class_indices = temp_flow.class_indices

    print(f"\n[INFO] Detected {num_classes} disease classes: {class_names}")
    print(f"[INFO] Total images in train_images: {temp_flow.samples}")

    # Get class weights from the temp flow
    class_weights = _get_class_weights(temp_flow)
    print(f"[INFO] Class weights: {class_weights}")

    del temp_flow, temp_gen
    gc.collect()

    # ── Define architectures to compare ──────────────────
    architectures = {
        "ResNet50": {
            "build_fn": _build_resnet50,
            "preprocess_fn": resnet_preprocess,
        },
        "MobileNetV2": {
            "build_fn": _build_mobilenetv2,
            "preprocess_fn": mobilenet_preprocess,
        },
        "VGG16": {
            "build_fn": _build_vgg16,
            "preprocess_fn": vgg_preprocess,
        },
    }

    ensure_dir(config.SAVED_MODEL_DIR)
    all_metrics = []
    trained_models = {}

    for arch_name, arch_config in architectures.items():
        try:
            model, metrics, hist = _train_single_architecture(
                arch_name=arch_name,
                build_fn=arch_config["build_fn"],
                preprocess_fn=arch_config["preprocess_fn"],
                train_dir=train_dir,
                test_dir=test_dir,
                num_classes=num_classes,
                class_names=class_names,
                class_weights=class_weights,
                img_size=img_size,
                batch_size=batch_size,
                epochs=epochs,
                save_dir=config.SAVED_MODEL_DIR,
            )
            all_metrics.append(metrics)
            trained_models[arch_name] = (model, hist)

        except Exception as e:
            print(f"\n[ERROR] {arch_name} training failed: {e}")
            import traceback
            traceback.print_exc()

        # Free GPU memory between architectures
        tf.keras.backend.clear_session()
        gc.collect()

    # ── COMPARISON TABLE ─────────────────────────────────
    if all_metrics:
        print(f"\n{'='*100}")
        print("  DISEASE MODEL COMPARISON TABLE")
        print(f"{'='*100}")

        table_data = []
        for m in sorted(all_metrics, key=lambda x: x["val_accuracy"], reverse=True):
            row = {
                "Architecture": m["arch_name"],
                "Val Accuracy": f"{m['val_accuracy']:.4f}",
                "Val Balanced Acc": f"{m['val_balanced_accuracy']:.4f}",
                "Val F1 (weighted)": f"{m['val_f1_weighted']:.4f}",
                "Val Precision": f"{m['val_precision']:.4f}",
                "Val Recall": f"{m['val_recall']:.4f}",
                "Test Accuracy": (
                    f"{m['test_accuracy']:.4f}"
                    if m["test_accuracy"] is not None
                    else "N/A"
                ),
                "Test F1": (
                    f"{m['test_f1_weighted']:.4f}"
                    if m["test_f1_weighted"] is not None
                    else "N/A"
                ),
                "Params (M)": f"{m['total_params'] / 1e6:.1f}",
                "Time (s)": f"{m['train_time_sec']}",
            }
            table_data.append(row)

        print(tabulate(table_data, headers="keys", tablefmt="grid", stralign="center"))

        # ── WHY RESNET50 ─────────────────────────────────
        print(f"\n{'='*80}")
        print("  WHY ResNet50 IS CHOSEN AS PRIMARY MODEL")
        print(f"{'='*80}")
        print(
            """
    ResNet50 is selected as the primary disease detection model because:

    1. SKIP CONNECTIONS: Residual connections allow training deeper networks
       without vanishing gradient problems, learning richer feature hierarchies
       for subtle disease patterns on rice leaves.

    2. ACCURACY: ResNet50 consistently achieves higher accuracy than
       MobileNetV2 (designed for mobile/edge) and VGG16 (older, no residual
       connections) on fine-grained image classification tasks.

    3. FEATURE DEPTH: 50 layers provide enough depth to capture both
       low-level textures (spots, lesions) and high-level disease patterns,
       outperforming the shallower MobileNetV2 and the less efficient VGG16.

    4. TRANSFER LEARNING: ResNet50 pretrained on ImageNet transfers well to
       agricultural domains — the mid-level features (edges, textures, shapes)
       are highly relevant for disease spot detection.

    5. FINE-TUNING STABILITY: Residual connections make fine-tuning more
       stable than VGG16, which can suffer from gradient issues when
       unfreezing deep layers.

    6. BALANCED SIZE: ~25M parameters — larger than MobileNetV2 (~3.4M) for
       better capacity, but much smaller than VGG16 (~138M) for practical
       deployment.

    Comparison:
    ┌─────────────┬────────────────────────────────────────────────────┐
    │ MobileNetV2 │ Lightweight, fast, but lower capacity for complex │
    │             │ disease patterns. Best for mobile deployment.     │
    ├─────────────┼────────────────────────────────────────────────────┤
    │ VGG16       │ Very large (138M params), slow to train, no skip  │
    │             │ connections. Older architecture, often overfits.   │
    ├─────────────┼────────────────────────────────────────────────────┤
    │ ResNet50 ✔  │ Best accuracy-to-size ratio, stable fine-tuning,  │
    │             │ deep feature extraction with residual learning.    │
    └─────────────┴────────────────────────────────────────────────────┘
"""
        )

    # ── Save the primary model (ResNet50) ────────────────
    if "ResNet50" in trained_models:
        primary_model, primary_history = trained_models["ResNet50"]

        # Rebuild and retrain ResNet50 for final save
        # (clear_session may have freed it, so reload from checkpoint)
        ckpt = os.path.join(config.SAVED_MODEL_DIR, "resnet50_best.h5")
        if os.path.exists(ckpt):
            primary_model = tf.keras.models.load_model(ckpt)

        primary_model.save(output_path)
        print(f"\n✔ Primary disease model (ResNet50) saved to {output_path}")

        keras_path = output_path.replace(".h5", ".keras")
        try:
            primary_model.save(keras_path)
            print(f"✔ Also saved as {keras_path}")
        except Exception:
            pass

        classes_path = os.path.join(config.SAVED_MODEL_DIR, "disease_classes.pkl")
        with open(classes_path, "wb") as f:
            pickle.dump(class_indices, f)
        print(f"✔ Disease class indices saved to {classes_path}")

        # Save comparison results
        comparison_path = os.path.join(
            config.SAVED_MODEL_DIR, "disease_comparison.pkl"
        )
        with open(comparison_path, "wb") as f:
            pickle.dump(all_metrics, f)
        print(f"✔ Comparison results saved to {comparison_path}")

        return primary_model, class_indices, primary_history

    else:
        # Fallback: use whatever trained successfully
        for name in ["MobileNetV2", "VGG16"]:
            if name in trained_models:
                fallback_model, fallback_hist = trained_models[name]
                ckpt = os.path.join(
                    config.SAVED_MODEL_DIR,
                    f"{name.lower().replace(' ', '_')}_best.h5",
                )
                if os.path.exists(ckpt):
                    fallback_model = tf.keras.models.load_model(ckpt)
                fallback_model.save(output_path)
                print(
                    f"\n[WARNING] ResNet50 failed. Saved {name} as fallback to {output_path}"
                )
                return fallback_model, class_indices, fallback_hist

        raise RuntimeError("All disease model architectures failed to train!")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║   PART 2 — FERTILIZER RECOMMENDATION                                        ║
# ║   Primary: RandomForest | Comparison: SVM, XGBoost                           ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def _clean_fertilizer_data(df):
    """Clean the Fertilizer Prediction CSV."""
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # Fix column name variations
    rename_map = {}
    for col in df.columns:
        if col.lower() in ("temparature", "temperature"):
            rename_map[col] = "Temparature"
    df.rename(columns=rename_map, inplace=True)

    key_cols = [
        "Temparature",
        "Humidity",
        "Moisture",
        "Soil Type",
        "Crop Type",
        "Nitrogen",
        "Potassium",
        "Phosphorous",
        "Fertilizer Name",
    ]
    existing = [c for c in key_cols if c in df.columns]
    before = len(df)
    df.dropna(subset=existing, inplace=True)
    after = len(df)
    if before != after:
        print(f"[INFO] Dropped {before - after} rows with NaN values")

    return df


def _compare_fertilizer_models(
    X_train, X_test, y_train, y_test, X_all, y_all, class_names
):
    """
    Compare RandomForest, SVM, and XGBoost.
    Returns comparison results list and dict of fitted models.
    """
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            bootstrap=True,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            random_state=42,
            probability=True,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            use_label_encoder=False,
            eval_metric="mlogloss",
            n_jobs=-1,
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    print(f"\n{'='*80}")
    print("  FERTILIZER MODEL COMPARISON")
    print(f"  Random Forest vs SVM vs XGBoost")
    print(f"{'='*80}\n")

    fitted_models = {}

    for name, clf in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        start = time.time()

        # Cross-validation on full data
        cv_acc = cross_val_score(
            clf, X_all, y_all, cv=skf, scoring="accuracy", n_jobs=-1
        )
        cv_bal = cross_val_score(
            clf, X_all, y_all, cv=skf, scoring="balanced_accuracy", n_jobs=-1
        )
        cv_f1 = cross_val_score(
            clf, X_all, y_all, cv=skf, scoring="f1_weighted", n_jobs=-1
        )

        # Train on train split, evaluate on test
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        test_acc = accuracy_score(y_test, y_pred)
        test_bal = balanced_accuracy_score(y_test, y_pred)
        test_f1 = f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
        test_prec = precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
        test_rec = recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        )

        elapsed = time.time() - start
        print(f"done ({elapsed:.1f}s)")

        fitted_models[name] = clf

        results.append(
            {
                "Model": name,
                "CV Accuracy": f"{cv_acc.mean():.4f} ± {cv_acc.std():.4f}",
                "CV Balanced Acc": f"{cv_bal.mean():.4f} ± {cv_bal.std():.4f}",
                "CV F1 (weighted)": f"{cv_f1.mean():.4f} ± {cv_f1.std():.4f}",
                "Test Accuracy": f"{test_acc:.4f}",
                "Test Balanced Acc": f"{test_bal:.4f}",
                "Test Precision": f"{test_prec:.4f}",
                "Test Recall": f"{test_rec:.4f}",
                "Test F1": f"{test_f1:.4f}",
                "Train Time (s)": f"{elapsed:.1f}",
                "_test_acc": test_acc,
            }
        )

    # Sort by test accuracy
    results.sort(key=lambda r: r["_test_acc"], reverse=True)

    # Print comparison table
    display_cols = [
        "Model",
        "CV Accuracy",
        "CV Balanced Acc",
        "CV F1 (weighted)",
        "Test Accuracy",
        "Test Balanced Acc",
        "Test F1",
        "Train Time (s)",
    ]
    table_data = [{k: r[k] for k in display_cols} for r in results]

    print(f"\n{'='*100}")
    print("  COMPARISON TABLE")
    print(f"{'='*100}")
    print(tabulate(table_data, headers="keys", tablefmt="grid", stralign="center"))

    best_name = results[0]["Model"]
    print(
        f"\n✔ Best performing model: {best_name} "
        f"(Test Acc = {results[0]['Test Accuracy']})"
    )

    # Detailed reports
    print(f"\n{'='*80}")
    print("  DETAILED CLASSIFICATION REPORTS")
    print(f"{'='*80}")

    for name, clf in fitted_models.items():
        y_pred = clf.predict(X_test)
        print(f"\n--- {name} ---")
        print(
            classification_report(
                y_test, y_pred, target_names=class_names, zero_division=0
            )
        )

    # Why Random Forest
    print(f"\n{'='*80}")
    print("  WHY RANDOM FOREST IS CHOSEN")
    print(f"{'='*80}")
    print(
        """
    Random Forest is selected as the production model because:

    1. ACCURACY: RF achieves top or near-top accuracy by ensembling hundreds
       of decorrelated decision trees, each trained on bootstrapped samples.

    2. ROBUSTNESS: Handles mixed feature types (categorical + numerical)
       naturally after encoding. Less sensitive to outliers than SVM.

    3. CLASS IMBALANCE: 'balanced_subsample' adjusts for unequal fertilizer
       class frequencies, critical when some fertilizers appear less often.

    4. INTERPRETABILITY: Feature importances show which soil/environmental
       factors drive each recommendation — essential for farmer trust.

    5. NO FEATURE SCALING DEPENDENCY: Unlike SVM (very sensitive to scaling)
       RF works with or without scaling. We scale for consistency, but RF
       won't break if scaling changes.

    6. FAST INFERENCE: Parallel tree evaluation makes predictions fast
       for real-time API serving.

    Comparison:
    ┌─────────────────┬────────────────────────────────────────────────┐
    │ SVM (RBF)       │ Good accuracy but very sensitive to C/gamma   │
    │                 │ tuning. Slow on larger datasets. No native    │
    │                 │ feature importance. Black-box predictions.     │
    ├─────────────────┼────────────────────────────────────────────────┤
    │ XGBoost         │ Competitive accuracy but needs careful tuning │
    │                 │ of learning_rate, max_depth, n_estimators.    │
    │                 │ Can overfit on small datasets. More complex.  │
    ├─────────────────┼────────────────────────────────────────────────┤
    │ Random Forest ✔ │ Best balance of accuracy, robustness,         │
    │                 │ interpretability, and ease of deployment.      │
    └─────────────────┴────────────────────────────────────────────────┘
"""
    )

    return results, fitted_models


def train_fertilizer_model(
    csv_path: str = None,
    output_path: str = None,
):
    """Train fertilizer recommendation model with RF vs SVM vs XGBoost comparison."""

    if csv_path is None:
        csv_path = DEFAULT_FERTILIZER_CSV
    if output_path is None:
        output_path = os.path.join(config.SAVED_MODEL_DIR, "fertilizer_model.pkl")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fertilizer CSV not found at {csv_path}")

    # ── Load & clean ─────────────────────────────────────
    df = pd.read_csv(csv_path)
    print(f"\n[INFO] Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(df.head())

    df = _clean_fertilizer_data(df)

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
            raise ValueError(f"Required column missing: {col}")

    target_col = "Fertilizer Name"
    if target_col not in df.columns:
        raise ValueError("Target column 'Fertilizer Name' not found")

    print(f"\n[INFO] Target distribution:")
    print(df[target_col].value_counts().to_string())

    X = df[feature_columns].copy()
    y = df[target_col].astype(str).copy()

    # ── Encode ───────────────────────────────────────────
    soil_encoder = LabelEncoder()
    X["Soil Type"] = soil_encoder.fit_transform(X["Soil Type"].astype(str))
    print(f"\n[INFO] Soil types: {list(soil_encoder.classes_)}")

    crop_encoder = LabelEncoder()
    X["Crop Type"] = crop_encoder.fit_transform(X["Crop Type"].astype(str))
    print(f"[INFO] Crop types: {list(crop_encoder.classes_)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"[INFO] Fertilizer classes: {list(le.classes_)}")

    # ── Split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )
    print(f"\n[INFO] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # ── Compare RF vs SVM vs XGBoost ─────────────────────
    comparison_results, fitted_models = _compare_fertilizer_models(
        X_train, X_test, y_train, y_test, X_scaled, y_enc, le.classes_
    )

    # ── Hyperparameter tuning for Random Forest ──────────
    print(f"\n{'='*60}")
    print("  HYPERPARAMETER TUNING — Random Forest (GridSearchCV)")
    print(f"{'='*60}\n")

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [6, 8, 10, 12, None],
        "min_samples_leaf": [3, 5, 8],
        "max_features": ["sqrt", "log2"],
    }

    rf_base = RandomForestClassifier(
        class_weight="balanced_subsample",
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    )

    grid_search = GridSearchCV(
        rf_base,
        param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    grid_search.fit(X_train, y_train)

    print(f"\n✔ Best parameters: {grid_search.best_params_}")
    print(f"✔ Best CV accuracy: {grid_search.best_score_:.4f}")

    best_rf = grid_search.best_estimator_

    # ── Final evaluation ─────────────────────────────────
    y_pred_final = best_rf.predict(X_test)
    final_acc = accuracy_score(y_test, y_pred_final)
    final_bal = balanced_accuracy_score(y_test, y_pred_final)
    final_f1 = f1_score(
        y_test, y_pred_final, average="weighted", zero_division=0
    )

    print(f"\n{'='*60}")
    print("  FINAL TUNED RANDOM FOREST RESULTS")
    print(f"{'='*60}")
    print(f"  Test Accuracy          : {final_acc:.4f}")
    print(f"  Test Balanced Accuracy : {final_bal:.4f}")
    print(f"  Test F1 (weighted)     : {final_f1:.4f}")

    print("\n=== Final Classification Report ===")
    print(
        classification_report(
            y_test, y_pred_final, target_names=le.classes_, zero_division=0
        )
    )

    cm = confusion_matrix(y_test, y_pred_final)
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_string())

    # ── Feature importance ───────────────────────────────
    print(f"\n{'='*60}")
    print("  FEATURE IMPORTANCE")
    print(f"{'='*60}")
    importances = best_rf.feature_importances_
    feat_imp = pd.DataFrame(
        {"Feature": feature_columns, "Importance": importances}
    ).sort_values("Importance", ascending=False)
    print(feat_imp.to_string(index=False))

    # ── Retrain on full data for production ──────────────
    print("\n[INFO] Retraining tuned RF on full dataset for production...")
    best_rf.fit(X_scaled, y_enc)

    # ── Sanity check ─────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SANITY CHECK — Sample Predictions")
    print(f"{'='*60}")
    np.random.seed(42)
    sample_idx = np.random.choice(
        len(X_test), size=min(10, len(X_test)), replace=False
    )
    for idx in sample_idx:
        pred = le.inverse_transform(
            [best_rf.predict(X_test[idx : idx + 1])[0]]
        )[0]
        true = le.inverse_transform([y_test[idx]])[0]
        match = "✔" if pred == true else "✘"
        print(f"  {match}  Predicted: {pred:25s} | Actual: {true}")

    # ── Save ─────────────────────────────────────────────
    ensure_dir(config.SAVED_MODEL_DIR)
    artifact = {
        "model": best_rf,
        "scaler": scaler,
        "label_encoder": le,
        "soil_encoder": soil_encoder,
        "crop_encoder": crop_encoder,
        "feature_columns": feature_columns,
        "best_params": grid_search.best_params_,
        "comparison_results": comparison_results,
        "feature_importances": feat_imp.to_dict(),
    }

    with open(output_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\n✔ Fertilizer model saved to {output_path}")

    return best_rf, scaler, le, {
        "accuracy": final_acc,
        "balanced_accuracy": final_bal,
        "f1_weighted": final_f1,
    }


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║   PART 3 — CROP YIELD PREDICTION                                            ║
# ║   Primary: RandomForest | Comparison: GradientBoosting, XGBoost              ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def _compare_yield_models(X_train, X_test, y_train, y_test, feature_names):
    """
    Compare RandomForest, GradientBoosting, and XGBoost regressors
    for crop yield prediction. Returns comparison results and fitted models.
    """
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        ),
    }

    # XGBoost for regression
    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import cross_val_score

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted_models = {}

    print(f"\n{'='*80}")
    print("  CROP YIELD MODEL COMPARISON")
    print(f"  Random Forest vs Gradient Boosting vs XGBoost")
    print(f"{'='*80}\n")

    for name, reg in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        start = time.time()

        # Cross-validation on full data (using KFold for regression)
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2 = cross_val_score(
            reg, np.vstack([X_train, X_test]), np.concatenate([y_train, y_test]),
            cv=kf, scoring="r2", n_jobs=-1,
        )
        cv_mae = -cross_val_score(
            reg, np.vstack([X_train, X_test]), np.concatenate([y_train, y_test]),
            cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1,
        )

        # Train on train split, evaluate on test
        reg.fit(X_train, y_train)
        y_pred = reg.predict(X_test)

        test_r2 = r2_score(y_test, y_pred)
        test_mae = mean_absolute_error(y_test, y_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        elapsed = time.time() - start
        print(f"done ({elapsed:.1f}s)")

        fitted_models[name] = reg

        results.append(
            {
                "Model": name,
                "CV R2": f"{cv_r2.mean():.4f} +/- {cv_r2.std():.4f}",
                "CV MAE": f"{cv_mae.mean():.1f} +/- {cv_mae.std():.1f}",
                "Test R2": f"{test_r2:.4f}",
                "Test MAE": f"{test_mae:.1f}",
                "Test RMSE": f"{test_rmse:.1f}",
                "Train Time (s)": f"{elapsed:.1f}",
                "_test_r2": test_r2,
            }
        )

    # Sort by test R2
    results.sort(key=lambda r: r["_test_r2"], reverse=True)

    # Print comparison table
    display_cols = [
        "Model", "CV R2", "CV MAE", "Test R2", "Test MAE", "Test RMSE", "Train Time (s)",
    ]
    table_data = [{k: r[k] for k in display_cols} for r in results]

    print(f"\n{'='*100}")
    print("  COMPARISON TABLE")
    print(f"{'='*100}")
    print(tabulate(table_data, headers="keys", tablefmt="grid", stralign="center"))

    best_name = results[0]["Model"]
    print(
        f"\n[OK] Best performing model: {best_name} "
        f"(Test R2 = {results[0]['Test R2']})"
    )

    return results, fitted_models


def train_yield_model(
    csv_path: str = None,
    output_path: str = None,
):
    """Train crop yield prediction model with RF vs GradientBoosting vs XGBoost comparison."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if csv_path is None:
        csv_path = config.DEFAULT_YIELD_CSV
    if output_path is None:
        output_path = config.YIELD_MODEL_PATH

    # ── Try to download via kagglehub ────────────────────
    if not os.path.exists(csv_path):
        print(f"[INFO] yield_df.csv not found at {csv_path}, attempting kagglehub download...")
        try:
            import kagglehub

            path = kagglehub.dataset_download(config.KAGGLE_YIELD_DATASET)
            # Find the CSV in the downloaded directory
            for root, dirs, files in os.walk(path):
                for f in files:
                    if f.lower().endswith(".csv"):
                        import shutil

                        src = os.path.join(root, f)
                        shutil.copy2(src, csv_path)
                        print(f"[INFO] Copied {f} to {csv_path}")
                        break
        except Exception as e:
            print(f"[WARNING] kagglehub download failed: {e}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Yield CSV not found at {csv_path}.\n"
            "Download from: https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset\n"
            "Place 'yield_df.csv' in the project root directory."
        )

    # ── Load & clean ─────────────────────────────────────
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    print(f"\n[INFO] Loaded yield data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(df.head())

    # Identify columns (handle variations in column names)
    col_map = {}
    for col in df.columns:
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
        if req not in col_map:
            raise ValueError(f"Required column '{req}' not found in dataset. Available: {list(df.columns)}")

    df.dropna(subset=[col_map[r] for r in required], inplace=True)

    # ── Encode ───────────────────────────────────────────
    area_encoder = LabelEncoder()
    item_encoder = LabelEncoder()

    feature_columns = []
    feature_names = []

    if "Area" in col_map:
        df["Area_enc"] = area_encoder.fit_transform(df[col_map["Area"]].astype(str))
        feature_columns.append("Area_enc")
        feature_names.append("Area")
        print(f"[INFO] Areas: {len(area_encoder.classes_)} unique")

    df["Item_enc"] = item_encoder.fit_transform(df[col_map["Item"]].astype(str))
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

    X = df[feature_columns].values.astype(np.float64)
    y = df[col_map["Yield"]].values.astype(np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"\n[INFO] Feature matrix: {X_scaled.shape}")
    print(f"[INFO] Target range: {y.min():.1f} - {y.max():.1f} (mean: {y.mean():.1f})")

    # ── Split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42,
    )
    print(f"[INFO] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # ── Compare models ───────────────────────────────────
    comparison_results, fitted_models = _compare_yield_models(
        X_train, X_test, y_train, y_test, feature_names,
    )

    # ── Use best model (Random Forest by default, or actual best) ────
    best_name = comparison_results[0]["Model"]
    best_model = fitted_models[best_name]

    # Retrain on full data
    print(f"\n[INFO] Retraining {best_name} on full dataset for production...")
    best_model.fit(X_scaled, y)

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        print(f"\n{'='*60}")
        print("  FEATURE IMPORTANCE")
        print(f"{'='*60}")
        importances = best_model.feature_importances_
        feat_imp = pd.DataFrame(
            {"Feature": feature_names, "Importance": importances}
        ).sort_values("Importance", ascending=False)
        print(feat_imp.to_string(index=False))

    # ── Final test metrics ───────────────────────────────
    y_pred_test = best_model.predict(X_test)
    final_r2 = r2_score(y_test, y_pred_test)
    final_mae = mean_absolute_error(y_test, y_pred_test)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

    # ── Save ─────────────────────────────────────────────
    ensure_dir(config.SAVED_MODEL_DIR)
    artifact = {
        "model": best_model,
        "scaler": scaler,
        "item_encoder": item_encoder,
        "area_encoder": area_encoder if "Area" in col_map else None,
        "feature_columns": feature_columns,
        "feature_names": feature_names,
        "col_map": col_map,
        "crop_list": list(item_encoder.classes_),
        "area_list": list(area_encoder.classes_) if "Area" in col_map else [],
        "comparison_results": comparison_results,
        "best_model_name": best_name,
    }

    with open(output_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\n[OK] Yield model saved to {output_path}")

    return best_model, scaler, item_encoder, {
        "r2": final_r2,
        "mae": final_mae,
        "rmse": final_rmse,
    }


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║   PART 4 — SMART IRRIGATION RECOMMENDATION                                  ║
# ║   Primary: RandomForest | Comparison: SVM, XGBoost                           ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def _compare_irrigation_models(
    X_train, X_test, y_train, y_test, X_all, y_all, class_names,
):
    """
    Compare RandomForest, SVM, and XGBoost classifiers for irrigation
    need classification. Returns comparison results and fitted models.
    """
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            random_state=42,
            probability=True,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric="mlogloss",
            n_jobs=-1,
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    print(f"\n{'='*80}")
    print("  IRRIGATION MODEL COMPARISON")
    print(f"  Random Forest vs SVM vs XGBoost")
    print(f"{'='*80}\n")

    fitted_models = {}

    for name, clf in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        start = time.time()

        cv_acc = cross_val_score(
            clf, X_all, y_all, cv=skf, scoring="accuracy", n_jobs=-1,
        )
        cv_f1 = cross_val_score(
            clf, X_all, y_all, cv=skf, scoring="f1_weighted", n_jobs=-1,
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        test_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        test_rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)

        elapsed = time.time() - start
        print(f"done ({elapsed:.1f}s)")

        fitted_models[name] = clf

        results.append(
            {
                "Model": name,
                "CV Accuracy": f"{cv_acc.mean():.4f} +/- {cv_acc.std():.4f}",
                "CV F1 (weighted)": f"{cv_f1.mean():.4f} +/- {cv_f1.std():.4f}",
                "Test Accuracy": f"{test_acc:.4f}",
                "Test F1": f"{test_f1:.4f}",
                "Test Precision": f"{test_prec:.4f}",
                "Test Recall": f"{test_rec:.4f}",
                "Train Time (s)": f"{elapsed:.1f}",
                "_test_acc": test_acc,
            }
        )

    results.sort(key=lambda r: r["_test_acc"], reverse=True)

    display_cols = [
        "Model", "CV Accuracy", "CV F1 (weighted)",
        "Test Accuracy", "Test F1", "Train Time (s)",
    ]
    table_data = [{k: r[k] for k in display_cols} for r in results]

    print(f"\n{'='*100}")
    print("  COMPARISON TABLE")
    print(f"{'='*100}")
    print(tabulate(table_data, headers="keys", tablefmt="grid", stralign="center"))

    best_name = results[0]["Model"]
    print(
        f"\n[OK] Best performing model: {best_name} "
        f"(Test Acc = {results[0]['Test Accuracy']})"
    )

    return results, fitted_models


def _derive_irrigation_labels(df, temp_col, humidity_col, rainfall_col):
    """
    Derive irrigation need labels from environmental conditions.
    Categories: 0='No Irrigation', 1='Light Irrigation', 2='Moderate Irrigation', 3='Heavy Irrigation'
    """
    labels = []
    for _, row in df.iterrows():
        temp = row[temp_col]
        humidity = row[humidity_col]
        rainfall = row[rainfall_col]

        # Score based on conditions
        score = 0.0

        # High temperature increases irrigation need
        if temp > 35:
            score += 3.0
        elif temp > 30:
            score += 2.0
        elif temp > 25:
            score += 1.0
        elif temp < 15:
            score += 0.5  # cold, less evaporation

        # Low humidity increases irrigation need
        if humidity < 30:
            score += 3.0
        elif humidity < 50:
            score += 2.0
        elif humidity < 65:
            score += 1.0

        # Rainfall reduces irrigation need
        if rainfall > 200:
            score -= 3.0
        elif rainfall > 100:
            score -= 2.0
        elif rainfall > 50:
            score -= 1.0

        # Classify
        if score <= 0:
            labels.append(0)  # No Irrigation
        elif score <= 2:
            labels.append(1)  # Light Irrigation
        elif score <= 4:
            labels.append(2)  # Moderate Irrigation
        else:
            labels.append(3)  # Heavy Irrigation

    return np.array(labels)


IRRIGATION_CLASSES = [
    "No Irrigation",
    "Light Irrigation",
    "Moderate Irrigation",
    "Heavy Irrigation",
]


def train_irrigation_model(
    csv_path: str = None,
    output_path: str = None,
):
    """Train smart irrigation recommendation model."""

    if csv_path is None:
        csv_path = config.DEFAULT_IRRIGATION_CSV
    if output_path is None:
        output_path = config.IRRIGATION_MODEL_PATH

    # ── Try to download via kagglehub ────────────────────
    if not os.path.exists(csv_path):
        print(f"[INFO] Crop_recommendation.csv not found, attempting kagglehub download...")
        try:
            import kagglehub

            path = kagglehub.dataset_download(config.KAGGLE_IRRIGATION_DATASET)
            for root, dirs, files in os.walk(path):
                for f in files:
                    if f.lower().endswith(".csv"):
                        import shutil

                        src = os.path.join(root, f)
                        shutil.copy2(src, csv_path)
                        print(f"[INFO] Copied {f} to {csv_path}")
                        break
        except Exception as e:
            print(f"[WARNING] kagglehub download failed: {e}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Irrigation CSV not found at {csv_path}.\n"
            "Download from: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset\n"
            "Place 'Crop_recommendation.csv' in the project root directory."
        )

    # ── Load & clean ─────────────────────────────────────
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    print(f"\n[INFO] Loaded irrigation data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(df.head())

    # Identify columns
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl == "n" or cl == "nitrogen":
            col_map["N"] = col
        elif cl == "p" or cl == "phosphorus" or cl == "phosphorous":
            col_map["P"] = col
        elif cl == "k" or cl == "potassium":
            col_map["K"] = col
        elif "temp" in cl:
            col_map["Temperature"] = col
        elif cl == "humidity":
            col_map["Humidity"] = col
        elif cl == "ph":
            col_map["pH"] = col
        elif "rain" in cl:
            col_map["Rainfall"] = col
        elif cl == "label" or cl == "crop":
            col_map["Crop"] = col

    print(f"[INFO] Column mapping: {col_map}")

    required = ["Temperature", "Humidity", "Rainfall"]
    for req in required:
        if req not in col_map:
            raise ValueError(f"Required column '{req}' not found.")

    df.dropna(inplace=True)

    # ── Derive irrigation labels from environmental data ─
    print("\n[INFO] Deriving irrigation labels from environmental conditions...")
    irrigation_labels = _derive_irrigation_labels(
        df, col_map["Temperature"], col_map["Humidity"], col_map["Rainfall"],
    )
    df["Irrigation_Label"] = irrigation_labels

    print(f"[INFO] Irrigation label distribution:")
    for i, cls_name in enumerate(IRRIGATION_CLASSES):
        count = np.sum(irrigation_labels == i)
        print(f"  {cls_name}: {count} ({count / len(irrigation_labels) * 100:.1f}%)")

    # ── Features ─────────────────────────────────────────
    feature_columns = []
    feature_names = []

    crop_encoder = LabelEncoder()
    if "Crop" in col_map:
        df["Crop_enc"] = crop_encoder.fit_transform(df[col_map["Crop"]].astype(str))
        feature_columns.append("Crop_enc")
        feature_names.append("Crop")

    for key in ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"]:
        if key in col_map:
            feature_columns.append(col_map[key])
            feature_names.append(key)

    X = df[feature_columns].values.astype(np.float64)
    y = irrigation_labels

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    print(f"\n[INFO] Feature matrix: {X_scaled.shape}")

    # ── Split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.25, random_state=42, stratify=y_enc,
    )
    print(f"[INFO] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # ── Compare models ───────────────────────────────────
    comparison_results, fitted_models = _compare_irrigation_models(
        X_train, X_test, y_train, y_test, X_scaled, y_enc,
        IRRIGATION_CLASSES,
    )

    # ── Use best model ───────────────────────────────────
    best_name = comparison_results[0]["Model"]
    best_model = fitted_models[best_name]

    # Final evaluation
    y_pred_final = best_model.predict(X_test)
    final_acc = accuracy_score(y_test, y_pred_final)
    final_f1 = f1_score(y_test, y_pred_final, average="weighted", zero_division=0)

    print(f"\n{'='*60}")
    print(f"  FINAL {best_name.upper()} RESULTS")
    print(f"{'='*60}")
    print(f"  Test Accuracy     : {final_acc:.4f}")
    print(f"  Test F1 (weighted): {final_f1:.4f}")

    print("\n=== Classification Report ===")
    actual_classes = [IRRIGATION_CLASSES[i] for i in range(len(le.classes_))]
    print(
        classification_report(
            y_test, y_pred_final, target_names=actual_classes, zero_division=0,
        )
    )

    # Retrain on full data
    print(f"\n[INFO] Retraining {best_name} on full dataset for production...")
    best_model.fit(X_scaled, y_enc)

    # ── Save ─────────────────────────────────────────────
    ensure_dir(config.SAVED_MODEL_DIR)
    artifact = {
        "model": best_model,
        "scaler": scaler,
        "label_encoder": le,
        "crop_encoder": crop_encoder if "Crop" in col_map else None,
        "feature_columns": feature_columns,
        "feature_names": feature_names,
        "col_map": col_map,
        "irrigation_classes": IRRIGATION_CLASSES,
        "crop_list": list(crop_encoder.classes_) if "Crop" in col_map else [],
        "comparison_results": comparison_results,
        "best_model_name": best_name,
    }

    with open(output_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\n[OK] Irrigation model saved to {output_path}")

    return best_model, scaler, le, {
        "accuracy": final_acc,
        "f1_weighted": final_f1,
    }


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    # GPU memory growth
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

    print("=" * 80)
    print("  SMART AGRICULTURE - MODEL TRAINING PIPELINE")
    print("  Disease: ResNet50 vs MobileNetV2 vs VGG16")
    print("  Fertilizer: Random Forest vs SVM vs XGBoost")
    print("  Yield: Random Forest vs Gradient Boosting vs XGBoost")
    print("  Irrigation: Random Forest vs SVM vs XGBoost")
    print("=" * 80)

    # ── Disease Model ────────────────────────────────────
    print(f"\n{'#'*80}")
    print("#  DISEASE PREDICTION MODEL")
    print(f"{'#'*80}\n")

    disease_model = None
    disease_history = None
    class_map = None

    try:
        # disease_model, class_map, disease_history = train_disease_model()
        print("Skipping disease model training (already trained).")
    except Exception as e:
        print(f"[ERROR] Disease model training failed: {e}")
        import traceback

        traceback.print_exc()

    # ── Fertilizer Model ─────────────────────────────────
    print(f"\n{'#'*80}")
    print("#  FERTILIZER RECOMMENDATION MODEL")
    print(f"{'#'*80}\n")

    fertilizer_model = None
    fertilizer_metrics = None

    try:
        # (
        #     fertilizer_model,
        #     scaler,
        #     label_encoder,
        #     fertilizer_metrics,
        # ) = train_fertilizer_model()
        print("Skipping fertilizer model training (already trained).")
    except Exception as e:
        print(f"[ERROR] Fertilizer model training failed: {e}")
        import traceback

        traceback.print_exc()

    # ── Crop Yield Model ─────────────────────────────────
    print(f"\n{'#'*80}")
    print("#  CROP YIELD PREDICTION MODEL")
    print(f"{'#'*80}\n")

    yield_model = None
    yield_metrics = None

    try:
        (
            yield_model,
            yield_scaler,
            yield_encoder,
            yield_metrics,
        ) = train_yield_model()
    except Exception as e:
        print(f"[ERROR] Yield model training failed: {e}")
        import traceback

        traceback.print_exc()

    # ── Smart Irrigation Model ───────────────────────────
    print(f"\n{'#'*80}")
    print("#  SMART IRRIGATION RECOMMENDATION MODEL")
    print(f"{'#'*80}\n")

    irrigation_model = None
    irrigation_metrics = None

    try:
        (
            irrigation_model,
            irrigation_scaler,
            irrigation_encoder,
            irrigation_metrics,
        ) = train_irrigation_model()
    except Exception as e:
        print(f"[ERROR] Irrigation model training failed: {e}")
        import traceback

        traceback.print_exc()

    # ── Summary ──────────────────────────────────────────
    print(f"\n{'='*80}")
    print("  FINAL TRAINING SUMMARY")
    print(f"{'='*80}")

    if disease_history is not None:
        val_acc = disease_history.get("val_accuracy", [None])[-1]
        if val_acc is not None:
            print(f"  Disease Model (ResNet50) Val Accuracy : {val_acc:.4f}")
        else:
            print("  Disease Model: trained (accuracy metric name mismatch)")
    else:
        print("  Disease Model: FAILED")

    if fertilizer_metrics is not None:
        print(
            f"  Fertilizer Model (RF) Test Accuracy   : {fertilizer_metrics['accuracy']:.4f}"
        )
        print(
            f"  Fertilizer Model (RF) Balanced Acc     : {fertilizer_metrics['balanced_accuracy']:.4f}"
        )
        print(
            f"  Fertilizer Model (RF) F1 (weighted)    : {fertilizer_metrics['f1_weighted']:.4f}"
        )
    else:
        print("  Fertilizer Model: FAILED")

    if yield_metrics is not None:
        print(f"  Yield Model Test R2                    : {yield_metrics['r2']:.4f}")
        print(f"  Yield Model Test MAE                   : {yield_metrics['mae']:.1f}")
        print(f"  Yield Model Test RMSE                  : {yield_metrics['rmse']:.1f}")
    else:
        print("  Yield Model: FAILED")

    if irrigation_metrics is not None:
        print(
            f"  Irrigation Model Test Accuracy          : {irrigation_metrics['accuracy']:.4f}"
        )
        print(
            f"  Irrigation Model Test F1 (weighted)     : {irrigation_metrics['f1_weighted']:.4f}"
        )
    else:
        print("  Irrigation Model: FAILED")

    # ── Pipeline validation ──────────────────────────────
    try:
        from smart_agriculture_pipeline import predict_agriculture

        sample_spectral = np.linspace(0.02, 0.98, 131, dtype=np.float32)
        sample_soil = {"N": 30.0, "P": 6.5, "K": 22.0, "moisture": 0.42}
        sample_image_path = os.path.join(
            os.path.dirname(__file__), "sample_leaf.jpg"
        )

        if not os.path.exists(sample_image_path):
            print(
                "\n[WARNING] sample_leaf.jpg missing - skipping pipeline validation."
            )
        else:
            result = predict_agriculture(
                spectral_data=sample_spectral,
                image_path=sample_image_path,
                soil_data=sample_soil,
                disease_model=disease_model,
                fertilizer_model=fertilizer_model,
            )
            print(f"\n>>> Pipeline validation result: {result}")
    except Exception as e:
        print(f"[ERROR] Pipeline validation failed: {e}")

    print(f"\n{'='*80}")
    print("  DONE")
    print(f"{'='*80}")