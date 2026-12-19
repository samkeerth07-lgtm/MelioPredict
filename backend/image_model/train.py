"""
Training script for Skin Lesion Deep Learning Classifier (Suspicious Lesion vs. Normal Skin).
Supports:
  - Custom CNN
  - Transfer Learning with ResNet50 (2-stage: head training + optional top-layer fine-tuning)
  - Transfer Learning with EfficientNetB0 (2-stage: head training + optional top-layer fine-tuning)

Saves best checkpoint weights to 'melioidosis_classifier.keras' and training history to 'training_history.json'.
Strictly adheres to data integrity: exits with diagnostic instructions if real data is absent.
"""

import argparse
import json
import os
import sys

# Ensure backend root is in python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def _configure_keras_home():
    default_keras_cfg = os.path.join(os.path.expanduser("~"), ".keras", "keras.json")
    try:
        if os.path.exists(default_keras_cfg):
            with open(default_keras_cfg, "r"):
                pass
    except PermissionError:
        cache_dir = os.path.join(BACKEND_DIR, ".keras_cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ.setdefault("KERAS_HOME", cache_dir)


_configure_keras_home()

from image_model.data_loader import inspect_dataset_directory, prepare_datasets
from image_model.model import get_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train Skin Lesion Classifier")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=os.path.join(os.path.dirname(BACKEND_DIR), "dataset"),
        help="Path to dataset directory containing train/validation/test splits",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="efficientnetb0",
        choices=["cnn", "resnet50", "efficientnetb0"],
        help="Architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Stage-1 training epochs")
    parser.add_argument("--fine_tune_epochs", type=int, default=15, help="Stage-2 fine-tuning epochs (0 to skip)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--img_size", type=int, default=224, help="Input square image resolution")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Stage-1 Adam learning rate")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5, help="Stage-2 fine-tuning Adam learning rate")
    parser.add_argument(
        "--output_model",
        type=str,
        default=os.path.join(BACKEND_DIR, "melioidosis_classifier.keras"),
        help="Path to save trained Keras model",
    )
    parser.add_argument(
        "--history_file",
        type=str,
        default=os.path.join(BACKEND_DIR, "training_history.json"),
        help="Path to save training metrics history",
    )
    return parser.parse_args()


def _compute_class_weights(train_stats: dict, class_names: list) -> dict:
    """Computes balanced inverse-frequency class weights from training split counts."""
    counts = [train_stats.get(cls, 0) for cls in class_names]
    total = sum(counts)
    if total == 0 or any(c == 0 for c in counts):
        return None
    n_classes = len(class_names)
    return {idx: total / (n_classes * count) for idx, count in enumerate(counts)}


def _unfreeze_top_layers(model, model_type: str, tf):
    """Unfreezes top backbone layers for Stage-2 fine-tuning while keeping BatchNorm frozen."""
    unfreeze_count = 20 if model_type == "efficientnetb0" else 10
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            layer.trainable = True
            for sub in layer.layers[:-unfreeze_count]:
                sub.trainable = False
            for sub in layer.layers[-unfreeze_count:]:
                # Keep BatchNormalization layers frozen for transfer-learning stability
                if isinstance(sub, tf.keras.layers.BatchNormalization):
                    sub.trainable = False
                else:
                    sub.trainable = True


def main():
    args = parse_args()

    print("=" * 60)
    print("SKIN LESION DEEP LEARNING MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"Dataset Directory : {args.dataset_dir}")
    print(f"Selected Model    : {args.model_type.upper()}")
    print(f"Image Resolution  : {args.img_size}x{args.img_size}")
    print(f"Batch Size        : {args.batch_size}")
    print(f"Stage-1 Epochs    : {args.epochs}")
    print(f"Stage-2 Epochs    : {args.fine_tune_epochs}")
    print(f"Output Model Path : {args.output_model}")
    print("=" * 60)

    # 1. Dataset Verification
    stats = inspect_dataset_directory(args.dataset_dir)
    print("\nDataset Inspection Report:")
    for split, details in stats.items():
        if split == "total_images":
            continue
        print(f"  [{split.upper()}] : {details}")
    print(f"Total Images Found: {stats.get('total_images', 0)}")

    if stats.get("total_images", 0) == 0:
        print("\n" + "!" * 60)
        print("DATASET REQUIRED NOTICE:")
        print("No skin-lesion images were found in the dataset directory.")
        print(f"Please populate '{args.dataset_dir}' with verified images:")
        print(f"  - {os.path.join(args.dataset_dir, 'train', 'normal_skin')}")
        print(f"  - {os.path.join(args.dataset_dir, 'train', 'suspicious_lesion')}")
        print(f"  - {os.path.join(args.dataset_dir, 'validation', 'normal_skin')}")
        print(f"  - {os.path.join(args.dataset_dir, 'validation', 'suspicious_lesion')}")
        print(f"  - {os.path.join(args.dataset_dir, 'test', 'normal_skin')}")
        print(f"  - {os.path.join(args.dataset_dir, 'test', 'suspicious_lesion')}")
        print("\nIn adherence to research ethics, training will not proceed with fabricated data.")
        print("!" * 60 + "\n")
        sys.exit(0)

    # 2. Import TensorFlow
    try:
        import tensorflow as tf
    except ImportError:
        print("Error: TensorFlow is required. Run 'pip install tensorflow>=2.15.0'.")
        sys.exit(1)

    # 3. Load Data
    train_ds, val_ds, test_ds, class_names = prepare_datasets(
        args.dataset_dir,
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        augment_training=True,
    )

    if train_ds is None:
        print("Error: Could not load training dataset.")
        sys.exit(1)

    print(f"\nDetected Classes ({len(class_names)}): {class_names}")
    class_weights = _compute_class_weights(stats.get("train", {}), class_names)
    if class_weights:
        print(f"Using balanced class weights: {class_weights}")

    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)

    # 4. Build & Compile Model (Stage 1: Frozen backbone)
    model = get_model(
        model_type=args.model_type,
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=len(class_names),
        freeze_base=True,
    )

    def _compile(lr: float):
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

    _compile(args.learning_rate)

    monitor_metric = "val_loss" if val_ds is not None else "loss"
    ckpt_metric = "val_accuracy" if val_ds is not None else "accuracy"

    def _make_callbacks():
        return [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=7,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.2,
                patience=3,
                min_lr=1e-7,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=args.output_model,
                monitor=ckpt_metric,
                save_best_only=True,
                verbose=1,
            ),
        ]

    # 5. Stage 1 Training
    print("\nStarting Stage-1 Training (classification head)...")
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=_make_callbacks(),
        class_weight=class_weights,
        verbose=1,
    )

    combined_history = {k: [float(v) for v in vals] for k, vals in hist1.history.items()}

    # 6. Stage 2 Fine-tuning (for Transfer Learning models)
    if args.model_type in ("efficientnetb0", "resnet50") and args.fine_tune_epochs > 0:
        print(f"\nStarting Stage-2 Fine-Tuning (unfreezing top layers, lr={args.fine_tune_lr})...")
        if os.path.isfile(args.output_model):
            model = tf.keras.models.load_model(args.output_model)
        _unfreeze_top_layers(model, args.model_type, tf)
        _compile(args.fine_tune_lr)

        total_epochs = len(combined_history.get("loss", [])) + args.fine_tune_epochs
        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=len(combined_history.get("loss", [])),
            epochs=total_epochs,
            callbacks=_make_callbacks(),
            class_weight=class_weights,
            verbose=1,
        )
        for k, vals in hist2.history.items():
            combined_history.setdefault(k, []).extend([float(v) for v in vals])

    # Ensure best checkpoint exists (do NOT overwrite best ModelCheckpoint weights!)
    if not os.path.isfile(args.output_model):
        model.save(args.output_model)
    print(f"\n[OK] Best model saved to: {args.output_model}")

    # Save class names metadata alongside the model
    meta_path = os.path.splitext(args.output_model)[0] + "_classes.json"
    with open(meta_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[OK] Class metadata saved to: {meta_path}")

    with open(args.history_file, "w") as f:
        json.dump(combined_history, f, indent=2)
    print(f"[OK] Training history saved to: {args.history_file}")


if __name__ == "__main__":
    main()
