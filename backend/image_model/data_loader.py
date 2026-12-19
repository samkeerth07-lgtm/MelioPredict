"""
Data loading and preprocessing module for Melioidosis skin lesion image classification.
Supports directory structures with train/validation/test splits,
data augmentation, batching, and dataset integrity verification.
"""

import os
from typing import Tuple, Dict, Any, Optional

try:
    import tensorflow as tf
    from tensorflow.keras import layers
except ImportError:
    tf = None
    layers = None


def _check_tf():
    if tf is None:
        raise ImportError(
            "TensorFlow is not installed in the current environment. "
            "Please install it using 'pip install tensorflow>=2.15.0'."
        )


def build_augmentation_layer() -> "tf.keras.Sequential":
    """
    Builds data augmentation layers to improve generalization on clinical skin lesions.
    Includes random rotations, flips, zoom, and slight translation.
    """
    _check_tf()
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", name="aug_flip"),
            layers.RandomRotation(0.15, name="aug_rotation"),
            layers.RandomZoom(0.15, name="aug_zoom"),
            layers.RandomTranslation(0.1, 0.1, name="aug_translation"),
        ],
        name="melioidosis_data_augmentation",
    )


def inspect_dataset_directory(dataset_dir: str) -> Dict[str, Any]:
    """
    Inspects the dataset directory and counts images per split and class.
    Ensures that empty directories or missing classes are clearly flagged.
    """
    splits = ["train", "validation", "test"]
    stats = {}
    total_images = 0

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for split in splits:
        split_path = os.path.join(dataset_dir, split)
        stats[split] = {}
        if not os.path.isdir(split_path):
            stats[split]["error"] = f"Directory '{split_path}' does not exist."
            continue

        class_dirs = [
            d for d in os.listdir(split_path)
            if os.path.isdir(os.path.join(split_path, d))
        ]

        if not class_dirs:
            stats[split]["error"] = f"No class subfolders found inside '{split_path}'."
            continue

        for cls in sorted(class_dirs):
            cls_path = os.path.join(split_path, cls)
            count = sum(
                1
                for f in os.listdir(cls_path)
                if os.path.splitext(f.lower())[1] in valid_extensions
            )
            stats[split][cls] = count
            total_images += count

    stats["total_images"] = total_images
    return stats


def load_dataset_split(
    directory: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    shuffle: bool = True,
    label_mode: str = "categorical",
) -> Optional["tf.data.Dataset"]:
    """
    Loads an image dataset from a directory split.
    """
    _check_tf()

    if not os.path.isdir(directory):
        return None

    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=shuffle,
        label_mode=label_mode,
        seed=42 if shuffle else None,
    )
    return dataset


def prepare_datasets(
    dataset_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment_training: bool = True,
) -> Tuple[Optional["tf.data.Dataset"], Optional["tf.data.Dataset"], Optional["tf.data.Dataset"], list]:
    """
    Loads train, validation, and test datasets with caching, augmentation, and prefetching.
    Returns (train_ds, val_ds, test_ds, class_names).
    """
    _check_tf()

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")
    test_dir = os.path.join(dataset_dir, "test")

    train_ds = load_dataset_split(train_dir, img_size=img_size, batch_size=batch_size, shuffle=True)
    if train_ds is None:
        return None, None, None, []

    class_names = train_ds.class_names

    val_ds = load_dataset_split(val_dir, img_size=img_size, batch_size=batch_size, shuffle=False)
    test_ds = load_dataset_split(test_dir, img_size=img_size, batch_size=batch_size, shuffle=False)

    autotune = tf.data.AUTOTUNE

    if augment_training:
        aug_layer = build_augmentation_layer()
        train_ds = train_ds.map(lambda x, y: (aug_layer(x, training=True), y), num_parallel_calls=autotune)

    train_ds = train_ds.prefetch(buffer_size=autotune)
    if val_ds is not None:
        val_ds = val_ds.prefetch(buffer_size=autotune)
    if test_ds is not None:
        test_ds = test_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds, class_names
