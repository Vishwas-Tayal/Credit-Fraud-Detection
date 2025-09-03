import streamlit as st
import joblib
import pandas as pd

# Columns in the same order used during training
FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

@st.cache_resource
def load_pipeline(path: str = "models/pipeline.pkl"):
    return joblib.load(path)

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")
st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details and predict whether it's **fraudulent (1)** or **legitimate (0)**.")

pipe = load_pipeline()

with st.form("fraud_form"):
    time = st.number_input("Time", value=0.0)
    amount = st.number_input("Amount", value=0.0, min_value=0.0)
    st.markdown("### PCA Features (V1..V28)")
    v_vals = []
    for i in range(1, 29):
        v_vals.append(st.number_input(f"V{i}", value=0.0, key=f'V{i}'))
    submitted = st.form_submit_button("Predict")

if submitted:
    row = [time] + v_vals + [amount]
    X = pd.DataFrame([row], columns=FEATURE_COLS)
    pred = int(pipe.predict(X)[0])
    proba = float(pipe.predict_proba(X)[0, 1])
    if pred == 1:
        st.error(f"⚠️ Fraudulent transaction likely. (prob={proba:.3f})")
    else:
        st.success(f"✅ Legitimate transaction. (fraud prob={proba:.3f})")

st.caption("Model: pipeline with scaling for Time/Amount + SMOTE (train only) + RandomForest.")
