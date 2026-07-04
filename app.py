from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
DATA_PATH = BASE_DIR / "Advertising.csv"


def remove_outliers_iqr(df, column):
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return df[(df[column] >= lower) & (df[column] <= upper)]


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not SCALER_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        clean_data = data.copy()
        for col in ["TV", "radio", "newspaper"]:
            clean_data = remove_outliers_iqr(clean_data, col)

        scaler = StandardScaler()
        scaler.fit(clean_data[["TV", "radio", "newspaper"]])

        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


model, scaler = load_artifacts()

# Page Configuration
st.set_page_config(
    page_title="Advertising Sales Prediction",
    page_icon="📈",
    layout="centered"
)

# Title
st.title("📈 Advertising Sales Prediction")
st.write(
    "Predict product sales based on advertising budgets spent on TV, Radio, and Newspaper."
)

st.markdown("---")

# User Inputs
tv = st.number_input(
    "TV Advertising Budget",
    min_value=0.0,
    value=100.0,
    step=1.0
)

radio = st.number_input(
    "Radio Advertising Budget",
    min_value=0.0,
    value=20.0,
    step=1.0
)

newspaper = st.number_input(
    "Newspaper Advertising Budget",
    min_value=0.0,
    value=10.0,
    step=1.0
)

# Prediction Button
if st.button("Predict Sales"):
    input_data = pd.DataFrame({
        "TV": [tv],
        "radio": [radio],
        "newspaper": [newspaper]
    })

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]

    st.success(f"Predicted Sales: {prediction:.2f}")

    st.metric(
        label="Estimated Sales",
        value=f"{prediction:.2f}"
    )

st.markdown("---")
st.caption("Built using Streamlit and Scikit-Learn Linear Regression")