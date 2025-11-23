import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import backend.model.predictor_lstm as predmod
import backend.model.utils as utilsmod
import joblib
import altair as alt
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "backend" / "data"
MODEL_DIR = ROOT / "backend" / "model"

st.set_page_config(page_title="Forex LSTM Predictor", layout="wide")

st.title("Forex LSTM Predictor - Multi-pair")

pair = st.text_input("Currency pair (e.g. EURUSD, GBPUSD)", value="EURUSD").upper()
interval = st.selectbox("Interval", ["1d"], index=0)
window = st.number_input("Window (days)", value=30, min_value=1)
if st.button("Load data"):
    path = DATA_DIR / f"{pair}_{interval}.csv"
    if not path.exists():
        st.error("Data not found. Run fetch_data.py to download data.")
    else:
        df = pd.read_csv(path, parse_dates=["Date"])
        st.write(df.tail(10))
        st.line_chart(df.set_index("Date")["Close"])

st.sidebar.header("Prediction & Model")
if st.sidebar.button("Predict next close"):
    recent_path = DATA_DIR / f"{pair}_{interval}.csv"
    if not recent_path.exists():
        st.sidebar.error("Fetch data first.")
    else:
        df = pd.read_csv(recent_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
        closes = df["Close"].values[-window:]
        try:
            pred = predmod.predict_next(pair, closes)
            st.sidebar.success(f"Predicted next close: {pred:.6f}")
        except Exception as e:
            st.sidebar.error(str(e))

st.sidebar.markdown("---")
st.sidebar.markdown("To retrain model, run backend/model/train_lstm.py from terminal.")
