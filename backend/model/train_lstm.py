#!/usr/bin/env python3
"""
Train an LSTM model for forex prediction.
Saves a TensorFlow SavedModel to backend/model/{pair}_lstm/
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_data(pair, interval="1d"):
    path = DATA_DIR / f"{pair.upper()}_{interval}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run fetch_data.py")
    # Read CSV and be resilient to an extra metadata/header row (some Yahoo CSVs have a second header)
    df = pd.read_csv(path, header=0, parse_dates=["Date"])
    # Drop rows where Date failed to parse (e.g. an extra header row or blank line)
    if df["Date"].isna().any():
        df = df[df["Date"].notna()]
    # Ensure Close is numeric and drop rows where it's not
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"]) 
    df = df.sort_values("Date").reset_index(drop=True)
    return df

def create_sequences(values, window):
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i:i+window])
        y.append(values[i+window])
    return np.array(X), np.array(y)

def build_model(input_shape, units=64, dropout=0.2):
    model = Sequential()
    model.add(LSTM(units, input_shape=input_shape, return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model

def main(pair="EURUSD", interval="1d", window=30, epochs=20, batch_size=32):
    df = load_data(pair, interval)
    prices = df["Close"].values.reshape(-1,1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices)
    X, y = create_sequences(scaled, window)
    if X.size == 0:
        raise ValueError(f"Not enough data to create sequences: {len(scaled)} rows, window={window}. Need at least {window+1} rows.")
    # train / val split (no shuffle)
    split = int(len(X)*0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    model = build_model((X_train.shape[1], X_train.shape[2]))
    model_path = MODEL_DIR / f"{pair.upper()}_lstm"
    model_path.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(str(model_path / "best.h5"), save_best_only=True, monitor="val_loss")
    early = EarlyStopping(patience=5, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=batch_size, callbacks=[checkpoint, early])
    # save scaler and model
    import joblib
    joblib.dump(scaler, model_path / "scaler.save")
    # Save as native Keras format (.keras) to avoid Keras filepath-extension errors
    model.save(str(model_path / "final_model.keras"))
    print("Saved model to", model_path)
    # save history
    import json
    (model_path / "history.json").write_text(json.dumps({k: [float(x) for x in v] for k,v in history.history.items()}))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=str, default="EURUSD")
    parser.add_argument("--interval", type=str, default="1d")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args.pair, args.interval, args.window, args.epochs, args.batch_size)
