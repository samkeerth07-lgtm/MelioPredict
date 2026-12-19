"""
Model architectures for Melioidosis Skin Lesion Image Classification.
Supports:
  1. Custom Convolutional Neural Network (CNN)
  2. ResNet50 (Transfer Learning)
  3. EfficientNetB0 (Transfer Learning)
"""

from typing import Tuple

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50, EfficientNetB0
except ImportError:
    tf = None
    layers = None
    models = None
    ResNet50 = None
    EfficientNetB0 = None


def _check_tf():
    if tf is None:
        raise ImportError(
            "TensorFlow is not installed in the current environment. "
            "Please install it using 'pip install tensorflow>=2.15.0'."
        )


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.4,
) -> "tf.keras.Model":
    """
    Builds a baseline custom Convolutional Neural Network (CNN) with
    Batch Normalization, MaxPooling, and Dropout for skin-lesion classification.
    """
    _check_tf()

    inputs = layers.Input(shape=input_shape, name="image_input")

    # Rescaling pixels to [0, 1]
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(inputs)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool4")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Melioidosis_Custom_CNN")
    return model


def build_resnet50(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    weights: str = "imagenet",
    freeze_base: bool = True,
    dropout_rate: float = 0.4,
) -> "tf.keras.Model":
    """
    Builds a Transfer Learning model using ResNet50 as the feature extractor.
    """
    _check_tf()

    inputs = layers.Input(shape=input_shape, name="image_input")
    # ResNet50 specific preprocessing (zero-centering with ImageNet mean)
    x = tf.keras.applications.resnet50.preprocess_input(inputs)

    base_model = ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        pooling=None,
    )

    if freeze_base:
        base_model.trainable = False

    x = base_model(x, training=not freeze_base)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="dense_features")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Melioidosis_ResNet50")
    return model


def build_efficientnet_b0(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    weights: str = "imagenet",
    freeze_base: bool = True,
    dropout_rate: float = 0.3,
) -> "tf.keras.Model":
    """
    Builds a Transfer Learning model using EfficientNetB0.
    EfficientNetB0 offers state-of-the-art accuracy with significantly fewer
    parameters, making it ideal for medical skin lesion classification.
    """
    _check_tf()

    inputs = layers.Input(shape=input_shape, name="image_input")
    # EfficientNet expects pixel inputs in range [0, 255] and handles normalization internally

    base_model = EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        pooling=None,
    )

    if freeze_base:
        base_model.trainable = False

    x = base_model(inputs, training=not freeze_base)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dense(256, activation="relu", name="dense_features")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Melioidosis_EfficientNetB0")
    return model


def get_model(
    model_type: str = "efficientnetb0",
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    freeze_base: bool = True,
    dropout_rate: float = 0.3,
) -> "tf.keras.Model":
    """
    Factory function to retrieve the requested model architecture.
    Supported types: 'cnn', 'resnet50', 'efficientnetb0'.
    """
    model_type = model_type.lower()
    if model_type == "cnn":
        return build_custom_cnn(input_shape=input_shape, num_classes=num_classes, dropout_rate=dropout_rate)
    elif model_type == "resnet50":
        return build_resnet50(
            input_shape=input_shape,
            num_classes=num_classes,
            freeze_base=freeze_base,
            dropout_rate=dropout_rate,
        )
    elif model_type == "efficientnetb0":
        return build_efficientnet_b0(
            input_shape=input_shape,
            num_classes=num_classes,
            freeze_base=freeze_base,
            dropout_rate=dropout_rate,
        )
    else:
        raise ValueError(
            f"Unsupported model type '{model_type}'. Choose from: 'cnn', 'resnet50', 'efficientnetb0'."
        )
