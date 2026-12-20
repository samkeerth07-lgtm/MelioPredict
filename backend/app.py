import json
import os
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

# Ensure backend directory is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from image_model.predict import MelioidosisImageClassifier

app = FastAPI(
    title="Melioidosis Risk & Skin Lesion Detection API",
    description=(
        "Multimodal screening system integrating Clinical Risk assessment "
        "and Deep Learning Skin-Lesion Anomaly Detection."
    ),
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Safe path for tabular clinical model
TABULAR_MODEL_PATH = os.path.join(CURRENT_DIR, "model.pkl")
DATASET_PATH = os.path.join(CURRENT_DIR, "dataset.csv")
tabular_model = None
tabular_model_error: Optional[str] = None


def _load_or_train_tabular_model():
    """Load model.pkl, falling back to training from dataset.csv on version mismatch."""
    global tabular_model_error
    load_error: Optional[str] = None

    if os.path.isfile(TABULAR_MODEL_PATH):
        try:
            return joblib.load(TABULAR_MODEL_PATH)
        except Exception as e:
            load_error = f"Failed to load model.pkl: {e}"
            print(f"Warning: {load_error}")

    if os.path.isfile(DATASET_PATH):
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split

            df = pd.read_csv(DATASET_PATH)
            X = df.drop("risk", axis=1)
            y = df["risk"]
            X_train, _, y_train, _ = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
            )
            clf.fit(X_train, y_train)
            try:
                joblib.dump(clf, TABULAR_MODEL_PATH)
            except Exception as save_err:
                print(f"Warning: Could not cache retrained model to {TABULAR_MODEL_PATH}: {save_err}")
            print("Loaded tabular model by training from dataset.csv.")
            return clf
        except Exception as train_err:
            tabular_model_error = (
                f"{load_error}; fallback training failed: {train_err}"
                if load_error
                else f"Fallback training failed: {train_err}"
            )
            print(f"Warning: {tabular_model_error}")
            return None

    tabular_model_error = load_error or f"Neither {TABULAR_MODEL_PATH} nor {DATASET_PATH} found."
    return None


tabular_model = _load_or_train_tabular_model()

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

CLINICAL_WEIGHT = 0.65
VISION_WEIGHT = 0.35


class Patient(BaseModel):
    fever: int = Field(..., ge=0, le=1)
    weakness: int = Field(..., ge=0, le=1)
    skin_redness: int = Field(..., ge=0, le=1)
    skin_swelling: int = Field(..., ge=0, le=1)
    skin_ulcer: int = Field(..., ge=0, le=1)
    joint_pain: int = Field(..., ge=0, le=1)
    difficulty_moving: int = Field(..., ge=0, le=1)
    persistent_cough: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    kidney_disease: int = Field(..., ge=0, le=1)
    lung_disease: int = Field(..., ge=0, le=1)
    immune_disorder: int = Field(..., ge=0, le=1)
    soil_contact: int = Field(..., ge=0, le=1)
    flood_water: int = Field(..., ge=0, le=1)
    farming_activity: int = Field(..., ge=0, le=1)
    open_wound: int = Field(..., ge=0, le=1)
    rain_exposure: int = Field(..., ge=0, le=1)
    age: int = Field(..., ge=0, le=120)
    gender: int = Field(..., ge=0, le=1)


def _predict_tabular(data: Patient) -> Dict[str, Any]:
    if tabular_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Tabular risk model is not available. Ensure model.pkl is present.",
        )

    features = pd.DataFrame([data.model_dump()])
    proba = tabular_model.predict_proba(features)[0]
    prediction = int(tabular_model.predict(features)[0])
    risk_probability = round(float(proba[1]) * 100, 2)
    confidence = round(float(proba[prediction]) * 100, 2)

    return {
        "prediction": "High Risk" if prediction == 1 else "Low Risk",
        "probability": confidence,
        "risk_probability": risk_probability,
    }


def _read_and_validate_image(file: UploadFile) -> bytes:
    content_type = (file.content_type or "").lower()
    filename = (file.filename or "").lower()
    valid_ext = filename.endswith(ALLOWED_EXTENSIONS)

    if content_type not in ALLOWED_IMAGE_TYPES and not valid_ext:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{file.content_type}'. "
                "Please upload a valid JPEG, PNG, WEBP, or BMP image."
            ),
        )

    try:
        contents = file.file.read(MAX_IMAGE_SIZE_BYTES + 1)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(contents) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail="Uploaded image exceeds the 10 MB size limit.",
        )

    return contents


def compute_multimodal_score(
    clinical_risk_pct: float,
    image_result: Optional[Dict[str, Any]],
    has_skin_ulcer: bool = False,
) -> Dict[str, Any]:
    """
    Combines melioidosis clinical risk probability with skin-lesion visual probability.
    Clinical symptoms & exposure carry primary weight (65%); visual skin lesion
    detection adds supporting weight (35%) with a low-clinical-risk safety cap.
    """
    if image_result and image_result.get("success"):
        if "lesion_probability" in image_result:
            lesion_prob = float(image_result["lesion_probability"])
        elif image_result.get("is_suspicious_lesion") or image_result.get("is_melioidosis"):
            lesion_prob = float(image_result.get("confidence", 0.0))
        else:
            lesion_prob = max(0.0, 100.0 - float(image_result.get("confidence", 100.0)))

        raw_score = CLINICAL_WEIGHT * clinical_risk_pct + VISION_WEIGHT * lesion_prob
        gated = False
        if clinical_risk_pct < 20.0 and not has_skin_ulcer and raw_score > 45.0:
            final_score = 45.0
            gated = True
        else:
            final_score = raw_score

        return {
            "final_score": round(final_score, 2),
            "final_prediction": "High Risk" if final_score >= 50.0 else "Low Risk",
            "clinical_risk_score": round(clinical_risk_pct, 2),
            "lesion_risk_score": round(lesion_prob, 2),
            "weights": {"clinical": CLINICAL_WEIGHT, "vision": VISION_WEIGHT},
            "fusion_mode": "multimodal_weighted",
            "clinical_gated": gated,
        }

    final_score = round(clinical_risk_pct, 2)
    return {
        "final_score": final_score,
        "final_prediction": "High Risk" if final_score >= 50.0 else "Low Risk",
        "clinical_risk_score": final_score,
        "lesion_risk_score": None,
        "weights": {"clinical": 1.0, "vision": 0.0},
        "fusion_mode": "clinical_only",
        "clinical_gated": False,
    }


@app.api_route("/", methods=["GET", "HEAD"])
def home():
    image_classifier = MelioidosisImageClassifier.get_instance()
    return {
        "message": "Melioidosis Risk & Lesion Detection API is running",
        "tabular_model_loaded": tabular_model is not None,
        "image_model_loaded": image_classifier.is_loaded,
        "version": "2.1.0",
    }


@app.get("/model-status")
def model_status():
    image_classifier = MelioidosisImageClassifier.get_instance()
    return {
        "tabular_model": {
            "loaded": tabular_model is not None,
            "path": TABULAR_MODEL_PATH,
            "error": tabular_model_error,
        },
        "deep_learning_image_model": {
            "loaded": image_classifier.is_loaded,
            "path": image_classifier.model_path,
            "classes": image_classifier.class_names,
        },
        "research_disclaimer": (
            "Experimental research screening system. Visual model evaluates skin-lesion "
            "abnormality to support clinical risk triage; not a clinically validated diagnostic tool."
        ),
    }


@app.post("/predict")
def predict(data: Patient):
    """
    Evaluates patient clinical symptoms, history, and environmental exposure
    using the Random Forest tabular model.
    """
    return _predict_tabular(data)


@app.post("/predict-image")
def predict_image_endpoint(file: UploadFile = File(...)):
    """
    Deep Learning Endpoint: Classifies uploaded skin image as Suspicious Skin Lesion
    or Normal / Non-Suspicious Skin.
    """
    contents = _read_and_validate_image(file)
    image_classifier = MelioidosisImageClassifier.get_instance()

    try:
        return image_classifier.predict(contents)
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image prediction failed: {str(err)}",
        )


@app.post("/predict-multimodal")
def predict_multimodal_endpoint(
    patient_json: str = Form(...),
    file: Optional[UploadFile] = File(None),
):
    """
    Unified Multimodal Endpoint: Evaluates tabular clinical symptoms/exposure and
    optional skin-lesion image, returning both sub-results and the fused final score.
    """
    try:
        patient_data = Patient.model_validate_json(patient_json)
    except (ValidationError, json.JSONDecodeError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid patient_json payload: {str(e)}",
        )

    clinical_result = _predict_tabular(patient_data)

    image_result: Optional[Dict[str, Any]] = None
    if file is not None and (file.filename or file.content_type):
        contents = _read_and_validate_image(file)
        image_classifier = MelioidosisImageClassifier.get_instance()
        try:
            image_result = image_classifier.predict(contents)
        except ValueError as val_err:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
        except Exception as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Image prediction failed: {str(err)}",
            )

    multimodal = compute_multimodal_score(
        clinical_risk_pct=clinical_result["risk_probability"],
        image_result=image_result,
        has_skin_ulcer=bool(patient_data.skin_ulcer),
    )

    return {
        "clinical_result": clinical_result,
        "image_result": image_result,
        "multimodal": multimodal,
    }
