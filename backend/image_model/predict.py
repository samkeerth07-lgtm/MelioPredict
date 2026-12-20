"""
Prediction module for Skin Lesion Image Anomaly / Suspicion Classification.
Loads a lightweight TFLite (LiteRT) model when available—or falls back to
TensorFlow/Keras—preprocesses user images, and returns classification results
("Suspicious Skin Lesion" vs. "Normal / Non-Suspicious Skin") with calibrated
lesion probability for multimodal fusion with clinical symptoms.
"""

import io
import json
import os
import threading
from typing import Dict, Any, Union, Optional
from PIL import Image
import numpy as np

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_tflite_interpreter_cls():
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter
    except ImportError:
        pass

    try:
        import tensorflow as tf

        return tf.lite.Interpreter
    except ImportError:
        return None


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


def _is_positive_lesion_label(label: str) -> bool:
    low = label.lower().strip()
    if (
        low.startswith("non")
        or "normal" in low
        or "healthy" in low
        or "benign" in low
        or "other" in low
    ):
        return False
    return any(tok in low for tok in ("suspicious", "abnormal", "lesion", "ulcer", "melioidosis", "infected"))


class MelioidosisImageClassifier:
    """
    Singleton / Cached image classifier for skin lesion screening.
    """
    _instance: Optional["MelioidosisImageClassifier"] = None

    def __init__(self, model_path: Optional[str] = None):
        self.backend_dir = BACKEND_DIR
        if model_path:
            self.model_path = model_path
        else:
            tflite_default = os.path.join(self.backend_dir, "melioidosis_classifier.tflite")
            keras_default = os.path.join(self.backend_dir, "melioidosis_classifier.keras")
            self.model_path = tflite_default if os.path.isfile(tflite_default) else keras_default

        self.classes_path = os.path.splitext(self.model_path)[0] + "_classes.json"

        self.model = None
        self.interpreter = None
        self._input_details = None
        self._output_details = None
        self._infer_lock = threading.Lock()
        self.class_names = ["normal_skin", "suspicious_lesion"]
        self.img_size = (224, 224)
        self.is_loaded = False

        self._load_classes()
        self._load_model()

    @classmethod
    def get_instance(cls, model_path: Optional[str] = None) -> "MelioidosisImageClassifier":
        if cls._instance is None:
            cls._instance = cls(model_path=model_path)
        return cls._instance

    def _load_classes(self):
        if os.path.isfile(self.classes_path):
            try:
                with open(self.classes_path, "r") as f:
                    self.class_names = json.load(f)
            except Exception as e:
                print(f"Warning: Could not load class names from '{self.classes_path}': {e}")

    def _load_model(self):
        if not os.path.isfile(self.model_path):
            stem = os.path.splitext(self.model_path)[0]
            for ext in (".tflite", ".keras", ".h5"):
                candidate = stem + ext
                if os.path.isfile(candidate):
                    self.model_path = candidate
                    break
            else:
                self.is_loaded = False
                return

        if self.model_path.endswith(".tflite"):
            interpreter_cls = _get_tflite_interpreter_cls()
            if interpreter_cls is None:
                print("Notice: Neither ai-edge-litert nor TensorFlow is installed for TFLite.")
                self.is_loaded = False
                return
            try:
                print(f"Loading TFLite model from: {self.model_path}...")
                self.interpreter = interpreter_cls(model_path=self.model_path)
                self.interpreter.allocate_tensors()
                self._input_details = self.interpreter.get_input_details()
                self._output_details = self.interpreter.get_output_details()
                shape = self._input_details[0].get("shape")
                if shape is not None and len(shape) == 4 and shape[1] > 0 and shape[2] > 0:
                    self.img_size = (int(shape[1]), int(shape[2]))
                self.is_loaded = True
                print("TFLite model loaded successfully.")
                return
            except Exception as e:
                print(f"Error loading TFLite model from '{self.model_path}': {e}")
                self.is_loaded = False
                return

        _configure_keras_home()
        try:
            import tensorflow as tf
        except ImportError:
            print("Notice: TensorFlow not installed. Keras image classifier model cannot be loaded.")
            self.is_loaded = False
            return

        try:
            print(f"Loading Deep Learning model from: {self.model_path}...")
            self.model = tf.keras.models.load_model(self.model_path)
            self.is_loaded = True
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model from '{self.model_path}': {e}")
            self.is_loaded = False

    def preprocess_image(self, image_input: Union[str, bytes, io.BytesIO]) -> np.ndarray:
        """
        Validates, converts, resizes, and preprocesses input image into a 4D batch array.
        """
        should_close = False
        if isinstance(image_input, (bytes, bytearray)):
            image_stream = io.BytesIO(image_input)
        elif isinstance(image_input, str):
            image_stream = open(image_input, "rb")
            should_close = True
        else:
            image_stream = image_input

        try:
            with Image.open(image_stream) as img:
                img = img.convert("RGB")
                img = img.resize(self.img_size, Image.Resampling.LANCZOS)
                arr = np.array(img, dtype=np.float32)
        except Exception as e:
            raise ValueError(f"Corrupted or invalid image file: {str(e)}")
        finally:
            if should_close:
                image_stream.close()

        return np.expand_dims(arr, axis=0)

    def predict(self, image_input: Union[str, bytes, io.BytesIO]) -> Dict[str, Any]:
        """
        Executes prediction on an input skin-lesion image.
        Returns predicted class, confidence percentage, lesion probability,
        and per-class probability distribution.
        """
        if not self.is_loaded or (self.interpreter is None and self.model is None):
            return {
                "success": False,
                "error": "MODEL_NOT_AVAILABLE",
                "message": (
                    "The Deep Learning skin-lesion model is not yet trained or loaded. "
                    "Train it using 'python backend/image_model/train.py' or the Colab notebook "
                    "with skin-lesion vs. normal-skin images."
                ),
                "disclaimer": (
                    "Experimental visual skin-lesion detector. Cannot confirm melioidosis alone; "
                    "results are combined with clinical symptoms and require laboratory confirmation."
                ),
            }

        batch = self.preprocess_image(image_input)
        if self.interpreter is not None:
            with self._infer_lock:
                self.interpreter.set_tensor(self._input_details[0]["index"], batch)
                self.interpreter.invoke()
                raw_preds = self.interpreter.get_tensor(self._output_details[0]["index"])[0]
        else:
            raw_preds = self.model.predict(batch, verbose=0)[0]

        pred_idx = int(np.argmax(raw_preds))
        confidence = float(raw_preds[pred_idx])

        raw_label = self.class_names[pred_idx] if pred_idx < len(self.class_names) else f"Class_{pred_idx}"
        is_suspicious = _is_positive_lesion_label(raw_label)

        display_name = "Suspicious Skin Lesion" if is_suspicious else "Normal / Non-Suspicious Skin"

        probabilities: Dict[str, float] = {}
        lesion_prob = 0.0
        for idx, prob in enumerate(raw_preds):
            name = self.class_names[idx] if idx < len(self.class_names) else f"class_{idx}"
            pct = round(float(prob) * 100, 2)
            probabilities[name] = pct
            if _is_positive_lesion_label(name):
                lesion_prob = max(lesion_prob, pct)

        return {
            "success": True,
            "prediction": display_name,
            "raw_class": raw_label,
            "confidence": round(confidence * 100, 2),
            "lesion_probability": lesion_prob,
            "probabilities": probabilities,
            "is_suspicious_lesion": is_suspicious,
            "disclaimer": (
                "Experimental visual skin-lesion detector. Identifies abnormal/suspicious skin lesions "
                "to assist clinical risk screening; laboratory culture/PCR is required to confirm melioidosis."
            ),
        }


def predict_image(image_input: Union[str, bytes, io.BytesIO]) -> Dict[str, Any]:
    """Helper functional API to predict using default singleton classifier."""
    classifier = MelioidosisImageClassifier.get_instance()
    return classifier.predict(image_input)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classify skin lesion image")
    parser.add_argument("image_path", type=str, help="Path to skin lesion image")
    args = parser.parse_args()

    result = predict_image(args.image_path)
    print(json.dumps(result, indent=2))
