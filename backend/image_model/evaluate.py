"""
Evaluation and visualization script for trained Melioidosis Skin Lesion Classifier.
Computes:
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix
  - ROC-AUC Curve
  - Training and Validation Loss / Accuracy Visualizations
"""

import argparse
import json
import os
import sys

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

from image_model.data_loader import inspect_dataset_directory, load_dataset_split


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Melioidosis Classifier")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=os.path.join(os.path.dirname(BACKEND_DIR), "dataset"),
        help="Path to dataset directory containing test split",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(BACKEND_DIR, "melioidosis_classifier.keras"),
        help="Path to trained Keras model",
    )
    parser.add_argument(
        "--history_file",
        type=str,
        default=os.path.join(BACKEND_DIR, "training_history.json"),
        help="Path to training history JSON file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(BACKEND_DIR, "evaluation_plots"),
        help="Directory to save evaluation charts and metrics report",
    )
    parser.add_argument("--img_size", type=int, default=224, help="Input image size")
    return parser.parse_args()


def plot_training_history(history_file: str, output_dir: str):
    """
    Plots training vs validation accuracy and loss curves.
    """
    if not os.path.isfile(history_file):
        print(f"Notice: Training history file '{history_file}' not found. Skipping loss/accuracy plots.")
        return

    import matplotlib.pyplot as plt

    with open(history_file, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history.get("loss", [])) + 1)
    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    ax1.plot(epochs, history.get("loss", []), "o-", label="Train Loss", color="#d9534f")
    if "val_loss" in history:
        ax1.plot(epochs, history.get("val_loss", []), "s--", label="Val Loss", color="#0275d8")
    ax1.set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Accuracy plot
    ax2.plot(epochs, history.get("accuracy", []), "o-", label="Train Accuracy", color="#5cb85c")
    if "val_accuracy" in history:
        ax2.plot(epochs, history.get("val_accuracy", []), "s--", label="Val Accuracy", color="#f0ad4e")
    ax2.set_title("Training and Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[OK] Training curves plot saved to: {plot_path}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("MELIOIDOSIS CLASSIFIER EVALUATION & METRICS GENERATOR")
    print("=" * 60)

    # 1. Check if model exists
    if not os.path.isfile(args.model_path):
        print(f"\nNotice: Model artifact '{args.model_path}' does not exist.")
        print("Please train a model using 'train.py' before running evaluation.")
        print("Adhering to integrity rules: no metrics will be fabricated.")
        sys.exit(0)

    # 2. Check if test dataset exists
    test_dir = os.path.join(args.dataset_dir, "test")
    stats = inspect_dataset_directory(args.dataset_dir)
    test_counts = stats.get("test", {})
    total_test_images = sum(v for v in test_counts.values() if isinstance(v, int))

    if total_test_images == 0:
        print(f"\nNotice: No test images found inside '{test_dir}'.")
        print("Please populate the test set with verified images to compute genuine evaluation metrics.")
        sys.exit(0)

    # 3. Load Dependencies
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        import tensorflow as tf
        from sklearn.metrics import (
            classification_report,
            confusion_matrix,
            roc_auc_score,
            roc_curve,
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
        )
    except ImportError as e:
        print(f"Missing dependency: {e}. Please ensure numpy, matplotlib, scikit-learn, and tensorflow are installed.")
        sys.exit(1)

    # 4. Load Model and Test Set
    print(f"\nLoading model from: {args.model_path}...")
    model = tf.keras.models.load_model(args.model_path)

    test_ds = load_dataset_split(
        test_dir,
        img_size=(args.img_size, args.img_size),
        batch_size=32,
        shuffle=False,
    )

    class_names = test_ds.class_names
    print(f"Test Class Names: {class_names}")

    # Gather true labels and predictions
    y_true_list = []
    y_pred_probs_list = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs_list.append(preds)
        y_true_list.append(labels.numpy())

    y_true_one_hot = np.concatenate(y_true_list, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs_list, axis=0)

    y_true = np.argmax(y_true_one_hot, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 5. Compute Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "=" * 40)
    print("TEST SET EVALUATION METRICS")
    print("=" * 40)
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")

    # ROC-AUC if binary
    auc_val = None
    if len(class_names) == 2:
        try:
            auc_val = roc_auc_score(y_true, y_pred_probs[:, 1])
            print(f"ROC-AUC   : {auc_val:.4f}")
        except Exception as e:
            print(f"Could not compute ROC-AUC: {e}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    print("\nConfusion Matrix:")
    print(cm)

    # 6. Generate and Save Confusion Matrix Visualization
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix - Melioidosis Classification", fontsize=12, fontweight="bold")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\n[OK] Confusion matrix plot saved to: {cm_path}")

    # 7. Generate and Save ROC Curve (if binary)
    if len(class_names) == 2 and auc_val is not None:
        fpr, tpr, _ = roc_curve(y_true, y_pred_probs[:, 1])
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="#0275d8", lw=2, label=f"ROC Curve (AUC = {auc_val:.3f})")
        plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        roc_path = os.path.join(args.output_dir, "roc_curve.png")
        plt.savefig(roc_path, dpi=300)
        plt.close()
        print(f"[OK] ROC curve plot saved to: {roc_path}")

    # 8. Plot Training History if available
    plot_training_history(args.history_file, args.output_dir)

    # 9. Save JSON metrics summary
    metrics_summary = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(auc_val) if auc_val is not None else None,
        "confusion_matrix": cm.tolist(),
        "classes": class_names,
    }
    summary_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"[OK] Evaluation summary JSON saved to: {summary_path}")


if __name__ == "__main__":
    main()
