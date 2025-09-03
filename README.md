# 💳 Credit Card Fraud Detection

End‑to‑end ML project to detect fraudulent credit‑card transactions using the well‑known Kaggle dataset.

## ✨ Features
- Clean, modular **src/** code with preprocessing, training, and evaluation
- Proper handling of **class imbalance** using **SMOTE** (train split only)
- **Pipeline** saved (scaler + model) → consistent training/inference
- Metrics: **Precision, Recall, F1, ROC‑AUC**, confusion matrix plot
- Simple **Streamlit** app for interactive predictions

## 📂 Project Structure
```
credit-card-fraud-detection/
│── data/
│   └── creditcard.csv            # Put the Kaggle dataset here
│
│── notebooks/
│   └── EDA.md                    # Notes & EDA checklist (you can add a .ipynb)
│
│── src/
│   ├── preprocess.py             # Loading + column names + preprocessor
│   ├── train.py                  # Train pipeline with SMOTE, evaluate, save
│   ├── evaluate.py               # Load pipeline and evaluate on a CSV
│   ├── utils.py                  # Plotting helpers
│   └── __init__.py
│
│── models/
│   └── pipeline.pkl              # Saved trained pipeline (created after training)
│
│── reports/
│   ├── classification_report.txt
│   └── confusion_matrix.png
│
│── app.py                        # Streamlit app (loads pipeline.pkl)
│── requirements.txt
│── README.md
│── .gitignore
```

## 🚀 Quickstart
1) Download dataset from Kaggle (mlg-ulb/creditcardfraud) and place as `data/creditcard.csv`  
2) Install deps and train:
```bash
pip install -r requirements.txt
python -m src.train
```
This will save `models/pipeline.pkl` and metrics under `reports/`.

3) Run the app:
```bash
streamlit run app.py
```

## 🧪 Repro note
- **SMOTE is applied only on the training split** to avoid leakage.
- `Time` and `Amount` are scaled; V1..V28 are passed through.
- Default model: **RandomForest**, easily swappable to LogisticRegression/XGBoost in `src/train.py`.
