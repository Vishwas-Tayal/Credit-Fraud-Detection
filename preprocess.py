from dataclasses import dataclass
from typing import List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

TARGET_COL = "Class"
AMOUNT_TIME = ["Time", "Amount"]

# All feature columns in the Kaggle dataset: Time, V1..V28, Amount
FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

def load_data(path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the Kaggle dataset. Expects a column named 'Class' (0/1)."""
    df = pd.read_csv(path)
    # Safety: ensure expected columns exist
    missing = set(["Class"] + FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    return df

def make_preprocessor() -> ColumnTransformer:
    """Scale Time and Amount; pass through PCA features untouched."""
    ct = ColumnTransformer(
        transformers=[
            ("scale_num", StandardScaler(), AMOUNT_TIME),
        ],
        remainder="passthrough",
    )
    return ct
