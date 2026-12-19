import io
import json
import os
import sys
import unittest
from PIL import Image
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.datastructures import UploadFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import (
    MAX_IMAGE_SIZE_BYTES,
    Patient,
    compute_multimodal_score,
    home,
    model_status,
    predict,
    predict_image_endpoint,
    predict_multimodal_endpoint,
)


def _make_patient(**overrides) -> Patient:
    base = {
        "fever": 0,
        "weakness": 0,
        "skin_redness": 0,
        "skin_swelling": 0,
        "skin_ulcer": 0,
        "joint_pain": 0,
        "difficulty_moving": 0,
        "persistent_cough": 0,
        "diabetes": 0,
        "kidney_disease": 0,
        "lung_disease": 0,
        "immune_disorder": 0,
        "soil_contact": 0,
        "flood_water": 0,
        "farming_activity": 0,
        "open_wound": 0,
        "rain_exposure": 0,
        "age": 32,
        "gender": 1,
    }
    base.update(overrides)
    return Patient(**base)


def _make_jpeg_upload(filename: str = "test_lesion.jpg", content_type: str = "image/jpeg") -> UploadFile:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(200, 100, 100)).save(buf, format="JPEG")
    buf.seek(0)
    return UploadFile(filename=filename, file=buf, headers={"content-type": content_type})


class TestMelioPredictAPI(unittest.TestCase):
    def test_health_and_status(self):
        h = home()
        self.assertTrue(h["tabular_model_loaded"])
        ms = model_status()
        self.assertIn("tabular_model", ms)
        self.assertIn("deep_learning_image_model", ms)

    def test_tabular_risk_ordering(self):
        healthy = predict(_make_patient())
        high_risk = predict(
            _make_patient(
                fever=1,
                skin_ulcer=1,
                diabetes=1,
                soil_contact=1,
                flood_water=1,
                open_wound=1,
                age=58,
            )
        )
        self.assertEqual(healthy["prediction"], "Low Risk")
        self.assertLess(healthy["risk_probability"], 20.0)
        self.assertEqual(high_risk["prediction"], "High Risk")
        self.assertGreater(high_risk["risk_probability"], 60.0)

    def test_patient_validation_bounds(self):
        with self.assertRaises(ValidationError):
            _make_patient(age=-1)
        with self.assertRaises(ValidationError):
            _make_patient(age=150)
        with self.assertRaises(ValidationError):
            _make_patient(fever=2)

    def test_image_endpoint_and_validation(self):
        # Valid image check (adapts cleanly whether .keras weights are present or absent)
        res = predict_image_endpoint(_make_jpeg_upload())
        if home()["image_model_loaded"]:
            self.assertTrue(res["success"])
            self.assertIn("lesion_probability", res)
            self.assertGreaterEqual(res["lesion_probability"], 0.0)
            self.assertLessEqual(res["lesion_probability"], 100.0)
        else:
            self.assertFalse(res["success"])
            self.assertEqual(res["error"], "MODEL_NOT_AVAILABLE")

        # Empty file rejected
        empty_upload = UploadFile(
            filename="empty.jpg",
            file=io.BytesIO(b""),
            headers={"content-type": "image/jpeg"},
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_image_endpoint(empty_upload)
        self.assertEqual(ctx.exception.status_code, 400)

        # Unsupported file type rejected
        bad_upload = UploadFile(
            filename="notes.txt",
            file=io.BytesIO(b"hello"),
            headers={"content-type": "text/plain"},
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_image_endpoint(bad_upload)
        self.assertEqual(ctx.exception.status_code, 400)

        # Oversized upload rejected
        big_upload = UploadFile(
            filename="huge.jpg",
            file=io.BytesIO(b"0" * (MAX_IMAGE_SIZE_BYTES + 10)),
            headers={"content-type": "image/jpeg"},
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_image_endpoint(big_upload)
        self.assertEqual(ctx.exception.status_code, 413)

    def test_multimodal_fusion_logic(self):
        # 1. Clinical only
        clinical_only = compute_multimodal_score(42.0, None, has_skin_ulcer=False)
        self.assertEqual(clinical_only["fusion_mode"], "clinical_only")
        self.assertEqual(clinical_only["final_score"], 42.0)
        self.assertEqual(clinical_only["final_prediction"], "Low Risk")

        # 2. Moderate clinical + suspicious skin lesion pushes into High Risk
        boosted = compute_multimodal_score(
            42.0,
            {"success": True, "is_suspicious_lesion": True, "lesion_probability": 88.0, "confidence": 88.0},
            has_skin_ulcer=True,
        )
        self.assertEqual(boosted["fusion_mode"], "multimodal_weighted")
        self.assertAlmostEqual(boosted["final_score"], round(0.65 * 42.0 + 0.35 * 88.0, 2))
        self.assertEqual(boosted["final_prediction"], "High Risk")
        self.assertFalse(boosted["clinical_gated"])

        # 3. Low clinical risk + suspicious skin photo without ulcer triggers safety gate (<= 45%)
        gated = compute_multimodal_score(
            10.0,
            {"success": True, "is_suspicious_lesion": True, "lesion_probability": 98.0, "confidence": 98.0},
            has_skin_ulcer=False,
        )
        # Raw = 6.5 + 34.3 = 40.8 (< 45), test with 18% clinical + 98% vision => raw = 46.0 -> capped at 45.0
        gated2 = compute_multimodal_score(
            18.0,
            {"success": True, "is_suspicious_lesion": True, "lesion_probability": 98.0, "confidence": 98.0},
            has_skin_ulcer=False,
        )
        self.assertFalse(gated["clinical_gated"])
        self.assertTrue(gated2["clinical_gated"])
        self.assertEqual(gated2["final_score"], 45.0)
        self.assertEqual(gated2["final_prediction"], "Low Risk")

    def test_multimodal_endpoint(self):
        payload = json.dumps(_make_patient(fever=1, skin_ulcer=1, diabetes=1, soil_contact=1).model_dump())
        resp = predict_multimodal_endpoint(patient_json=payload, file=_make_jpeg_upload())
        self.assertIn("clinical_result", resp)
        self.assertIn("image_result", resp)
        self.assertIn("multimodal", resp)
        expected_mode = "multimodal_weighted" if home()["image_model_loaded"] else "clinical_only"
        self.assertEqual(resp["multimodal"]["fusion_mode"], expected_mode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
