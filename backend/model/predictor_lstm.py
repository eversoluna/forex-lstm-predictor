"""
Load saved LSTM model and scaler to make predictions given the last 'window' closes.
Example usage:
 - prepare recent window of closes, scale with saved scaler, call predict_next(window_array)
"""
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "model"

def load_model_and_scaler(pair):
    path = MODEL_DIR / f"{pair.upper()}_lstm"
    if not path.exists():
        raise FileNotFoundError("Model not found. Train first.")
    model = tf.keras.models.load_model(path / "final_model")
    scaler = joblib.load(path / "scaler.save")
    return model, scaler

def predict_next(pair, recent_window):  # recent_window: array-like shape (window,)
    model, scaler = load_model_and_scaler(pair)
    arr = np.array(recent_window).reshape(-1,1)
    scaled = scaler.transform(arr)
    X = scaled.reshape(1, scaled.shape[0], scaled.shape[1])
    pred_scaled = model.predict(X)[0,0]
    pred = scaler.inverse_transform([[pred_scaled]])[0,0]
    return float(pred)
