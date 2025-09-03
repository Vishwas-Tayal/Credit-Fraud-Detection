import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from .preprocess import load_data, make_preprocessor, TARGET_COL, FEATURE_COLS
from .utils import save_confusion_matrix

REPORT_DIR = "reports"
MODEL_PATH = "models/pipeline.pkl"

def train(random_state: int = 42):
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = load_data()
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Train/test split BEFORE SMOTE to avoid leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    preprocessor = make_preprocessor()

    # Build an imbalanced-learn Pipeline so SMOTE is applied only during fit
    pipe = ImbPipeline(steps=[
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=random_state)),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=random_state
        ))
    ])

    pipe.fit(X_train, y_train)

    # Evaluate
    y_pred = pipe.predict(X_test)
    # Need proba for ROC-AUC. If model lacks predict_proba, fall back to decision_function if present.
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]
    else:
        # For safety; RandomForest has predict_proba.
        y_scores = pipe.decision_function(X_test)  # type: ignore
        y_proba = (y_scores - y_scores.min()) / (y_scores.max() - y_scores.min())

    report = classification_report(y_test, y_pred, digits=4)
    auc = roc_auc_score(y_test, y_proba)

    # Save metrics
    with open(os.path.join(REPORT_DIR, "classification_report.txt"), "w") as f:
        f.write(report + f"\nROC-AUC: {auc:.4f}\n")

    # Save confusion matrix plot
    save_confusion_matrix(y_test, y_pred, os.path.join(REPORT_DIR, "confusion_matrix.png"))

    # Save pipeline
    joblib.dump(pipe, MODEL_PATH)

    print("== Training complete ==")
    print(report)
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Saved: {MODEL_PATH}")
    print(f"Reports in: {REPORT_DIR}/")

if __name__ == "__main__":
    train()
