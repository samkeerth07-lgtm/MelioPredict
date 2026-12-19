import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(CURRENT_DIR, "dataset.csv")
MODEL_PATH = os.path.join(CURRENT_DIR, "model.pkl")

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Features and Target
X = df.drop("risk", axis=1)
y = df["risk"]

# Split dataset with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Train regularized Random Forest Model for calibrated probabilities across all 19 features
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("=" * 40)
print("TABULAR MODEL PERFORMANCE")
print("=" * 40)
print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall   : {recall_score(y_test, y_pred):.3f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.3f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.3f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Save Model
joblib.dump(model, MODEL_PATH)

print(f"\n[OK] Model saved successfully as {MODEL_PATH}")
