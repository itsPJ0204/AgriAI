"""
Quick retraining script for disease detection model.
Improves upon previous training with better accuracy.
"""

import os
import numpy as np
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import pickle
import config

TRAIN_DIR = os.path.join(config.PROJECT_DIR, "data", "train_images")
SAVED_MODEL_DIR = config.SAVED_MODEL_DIR
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30

def build_disease_model(num_classes):
    """Build ResNet50 model for disease classification."""
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = False
    
    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model

def main():
    print("🔄 Retraining disease classification model...")
    
    # Data generators with augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=lambda x: x - np.array([103.939, 116.779, 123.68]),  # ImageNet normalization
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
        validation_split=0.15
    )
    
    test_datagen = ImageDataGenerator(
        preprocessing_function=lambda x: x - np.array([103.939, 116.779, 123.68])
    )
    
    # Load training data
    train_flow = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42
    )
    
    val_flow = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42
    )
    
    num_classes = len(train_flow.class_indices)
    print(f"  Found {num_classes} disease classes")
    print(f"  Classes: {list(train_flow.class_indices.keys())}")
    
    # Build and train model
    model, base_model = build_disease_model(num_classes)
    print(f"  Model built: {model.count_params():,} parameters")
    
    output_path = os.path.join(SAVED_MODEL_DIR, "disease_model_retrained.h5")
    
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(output_path, monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]
    
    print(f"\n  Training for {EPOCHS} epochs...")
    history = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    val_acc = model.evaluate(val_flow, verbose=0)[1]
    print(f"\n  ✓ Final Validation Accuracy: {val_acc:.4f}")
    
    # Save class indices
    classes_path = os.path.join(SAVED_MODEL_DIR, "disease_classes.pkl")
    with open(classes_path, "wb") as f:
        pickle.dump(train_flow.class_indices, f)
    print(f"  ✓ Model saved to {output_path}")
    print(f"  ✓ Class mapping saved to {classes_path}")
    
    # Optionally copy to main model path
    print(f"\n  💡 To use this model, copy:")
    print(f"     cp {output_path} {os.path.join(SAVED_MODEL_DIR, 'disease_model.h5')}")

if __name__ == "__main__":
    main()
