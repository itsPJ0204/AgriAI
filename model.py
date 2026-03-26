"""
model.py
--------
Multi-task 3D CNN for hyperspectral crop classification and health
detection using the Keras Functional API.

Architecture (v2 - with L2 regularisation & separate task heads)
----------------------------------------------------------------
Input (1, 1, num_bands, 1)
  -> Conv3D(32, k=7)  -> BatchNorm -> ReLU
  -> Conv3D(64, k=5)  -> BatchNorm -> ReLU
  -> Conv3D(128, k=3) -> BatchNorm -> ReLU -> MaxPool3D
  -> Flatten -> Dense(256) -> Dropout(0.5)
  |-> Dense(128) -> Dropout(0.4) -> Dense(num_classes, softmax)  [crop_output]
  |-> Dense(64)  -> Dropout(0.4) -> Dense(1, sigmoid)            [health_output]
"""

from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Conv3D,
    MaxPooling3D,
    BatchNormalization,
    Activation,
    Flatten,
    Dense,
    Dropout,
    GaussianNoise,
)
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.regularizers import l2

import config


def build_model(num_bands: int, num_classes: int) -> Model:
    """
    Build and return the compiled multi-task 3D CNN.

    Parameters
    ----------
    num_bands   : int - number of spectral bands (depth of the 3D input).
    num_classes : int - number of crop-type classes.

    Returns
    -------
    model : tensorflow.keras.Model
    """
    reg = l2(config.L2_REGULARIZATION)

    inp = Input(
        shape=(config.PATCH_HEIGHT, config.PATCH_WIDTH, num_bands, 1),
        name="spectral_input",
    )

    # ── Input noise for regularisation ───────────────────────────────
    x = GaussianNoise(0.05, name="input_noise")(inp)

    # ── Block 1 ──────────────────────────────────────────────────────
    x = Conv3D(
        filters=32,
        kernel_size=(1, 1, 7),
        padding="same",
        kernel_regularizer=reg,
        name="conv3d_1",
    )(x)
    x = BatchNormalization(name="bn_1")(x)
    x = Activation("relu")(x)

    # ── Block 2 ──────────────────────────────────────────────────────
    x = Conv3D(
        filters=64,
        kernel_size=(1, 1, 5),
        padding="same",
        kernel_regularizer=reg,
        name="conv3d_2",
    )(x)
    x = BatchNormalization(name="bn_2")(x)
    x = Activation("relu")(x)

    # ── Block 3 ──────────────────────────────────────────────────────
    x = Conv3D(
        filters=128,
        kernel_size=(1, 1, 3),
        padding="same",
        kernel_regularizer=reg,
        name="conv3d_3",
    )(x)
    x = BatchNormalization(name="bn_3")(x)
    x = Activation("relu")(x)

    # Pool along spectral axis only
    x = MaxPooling3D(pool_size=(1, 1, 2), name="maxpool3d")(x)

    # ── Shared trunk ─────────────────────────────────────────────────
    x = Flatten(name="flatten")(x)
    x = Dense(256, activation="relu", kernel_regularizer=reg, name="fc_shared")(x)
    x = Dropout(0.5, name="dropout_shared")(x)

    # ── Crop-specific head ───────────────────────────────────────────
    crop_x = Dense(128, activation="relu", kernel_regularizer=reg, name="fc_crop")(x)
    crop_x = Dropout(0.4, name="dropout_crop")(crop_x)
    crop_output = Dense(
        num_classes, activation="softmax", name="crop_output"
    )(crop_x)

    # ── Health-specific head (separate branch) ───────────────────────
    health_x = Dense(64, activation="relu", kernel_regularizer=reg, name="fc_health")(x)
    health_x = Dropout(0.4, name="dropout_health")(health_x)
    health_output = Dense(
        1, activation="sigmoid", name="health_output"
    )(health_x)

    # ── Compile ──────────────────────────────────────────────────────
    model = Model(inputs=inp, outputs=[crop_output, health_output])

    model.compile(
        optimizer="adam",
        loss={
            "crop_output": "categorical_crossentropy",
            "health_output": BinaryCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
        },
        loss_weights={
            "crop_output": 1.0,
            "health_output": 1.0,   # equal weight now that health is non-trivial
        },
        metrics={
            "crop_output": ["accuracy"],
            "health_output": ["accuracy"],
        },
    )

    return model
