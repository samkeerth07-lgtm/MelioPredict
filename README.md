# MelioPredict: Multimodal Melioidosis Risk & Skin-Lesion Screening

An integrated multimodal screening prototype combining **Clinical Melioidosis Risk Assessment** (`RandomForestClassifier` on symptoms, medical history, and environmental exposure) with **Deep Learning Skin-Lesion Anomaly Detection** (`EfficientNetB0` / `ResNet50` / Custom CNN classifying *Suspicious Skin Lesion* vs. *Normal / Non-Suspicious Skin*).

> [!NOTE]
> Because large-scale, laboratory-confirmed *Burkholderia pseudomallei* skin-lesion datasets are not publicly available, the vision model is intentionally designed as a **general skin-lesion suspicion detector** (ulcers, abscesses, pustules vs. normal skin). Final risk scoring combines the melioidosis-specific clinical questionnaire (**65% weight**) with the visual skin-lesion score (**35% weight**).

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React 19 + TypeScript + Vite)"]
        UI_Tabular["Clinical Risk Questionnaire"]
        UI_Image["Skin Lesion Upload & Preview"]
        UI_Results["Final Multimodal Risk Score & Guidance"]
    end

    subgraph API["Backend API (FastAPI)"]
        EP_MM["POST /predict-multimodal"]
        EP_Tabular["POST /predict"]
        EP_Image["POST /predict-image"]
        EP_Status["GET /model-status"]
    end

    subgraph Models["Machine Learning & Fusion"]
        TabularModel["RandomForestClassifier (model.pkl)"]
        VisionModel["EfficientNetB0 / ResNet50 / CNN (melioidosis_classifier.keras)"]
        Fusion["Weighted Fusion (0.65 Clinical + 0.35 Visual + Safety Gate)"]
    end

    UI_Tabular --> EP_MM
    UI_Image --> EP_MM
    EP_MM --> TabularModel
    EP_MM --> VisionModel
    TabularModel --> Fusion
    VisionModel --> Fusion
    Fusion --> UI_Results
```

---

## 2. Multimodal Risk Fusion Formula

- **When a skin-lesion image is analyzed:**
  $$\text{Final Score} = 0.65 \times P_{\text{clinical}} + 0.35 \times P_{\text{lesion}}$$
  - **Low-Clinical Safety Gate:** If clinical melioidosis risk is `< 20%` and no skin ulcer is reported, the combined score is capped at `45%` so isolated minor skin blemishes do not falsely trigger High Melioidosis Risk.
- **When no image is uploaded (or vision weights are not yet loaded):**
  $$\text{Final Score} = P_{\text{clinical}}$$

---

## 3. Clinical Tabular Dataset & Model

- **`backend/generate_clinical_dataset.py`**: Generates a 2,500-row, epidemiology-weighted **synthetic** clinical dataset (`backend/dataset.csv`) covering all 19 input features (comorbidities such as diabetes, kidney/lung/immune disorders; exposures such as soil contact, flood water, farming, open wounds, rain; and symptoms).
- **`backend/train_model.py`**: Trains a regularized `RandomForestClassifier` (`class_weight="balanced"`, `max_depth=12`, `min_samples_leaf=4`) and saves `backend/model.pkl`.
- *Note: `dataset.csv` is synthetic for academic prototyping and not derived from real hospital patient records.*

---

## 4. Deep Learning Vision Pipeline (`backend/image_model/`)

Populate `dataset/` with two classes of real skin photos (e.g., from DermNet NZ / public ulcer & skin-infection datasets vs. healthy/normal skin):

```
dataset/
├── train/
│   ├── normal_skin/
│   └── suspicious_lesion/
├── validation/
│   ├── normal_skin/
│   └── suspicious_lesion/
└── test/
    ├── normal_skin/
    └── suspicious_lesion/
```

### Training & Evaluation Commands
```bash
# Train EfficientNetB0 (Stage-1 head + Stage-2 fine-tuning with balanced class weights)
python backend/image_model/train.py --dataset_dir dataset --model_type efficientnetb0 --epochs 25 --fine_tune_epochs 15 --batch_size 16

# Evaluate on the isolated test/ split (generates confusion_matrix.png, roc_curve.png, training_curves.png)
python backend/image_model/evaluate.py --dataset_dir dataset --model_path backend/melioidosis_classifier.keras
```

You can also run the complete GPU training and evaluation workflow in Google Colab using `MelioPredict_EfficientNetB0_Evaluation.ipynb`.

---

## 5. API Endpoints

- `GET /` & `GET /model-status`: Health check and model availability status.
- `POST /predict`: Evaluates the 19-feature clinical JSON payload (`0/1` flags, `age` `0–120`) and returns `prediction`, `probability`, and `risk_probability`.
- `POST /predict-image`: Validates and classifies an uploaded skin image (`<= 10 MB`). Returns `MODEL_NOT_AVAILABLE` gracefully if `.keras`/`.h5` weights are not present.
- `POST /predict-multimodal`: Unified `multipart/form-data` endpoint (`patient_json` + optional `file`) returning `clinical_result`, `image_result`, and `multimodal`.

---

## 6. Installation, Testing & Running

### Backend
```bash
cd backend
python -m pip install -r requirements.txt
python test_api.py
uvicorn app:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run build
npm run dev
```

---

## 7. Research & Clinical Disclaimer

> [!WARNING]
> This system is developed for academic and experimental research evaluation only. It is **not** a clinically validated diagnostic device or prescription tool. Clinical decisions must always be confirmed through certified laboratory diagnostics (*Burkholderia pseudomallei* culture or PCR) by licensed healthcare professionals.
