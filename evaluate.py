import argparse
import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score

from .preprocess import TARGET_COL, FEATURE_COLS

def evaluate(model_path: str, csv_path: str):
    pipe = joblib.load(model_path)
    df = pd.read_csv(csv_path)

    missing = set([TARGET_COL] + FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    y_pred = pipe.predict(X)
    y_proba = pipe.predict_proba(X)[:, 1]
    report = classification_report(y, y_pred, digits=4)
    auc = roc_auc_score(y, y_proba)
    print(report)
    print(f"ROC-AUC: {auc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/pipeline.pkl")
    parser.add_argument("--csv", required=True, help="Path to CSV with true labels")
    args = parser.parse_args()
    evaluate(args.model, args.csv)
