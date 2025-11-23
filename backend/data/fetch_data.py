#!/usr/bin/env python3
"""
Fetch historical forex data using yfinance.
Usage: python fetch_data.py --pair EURUSD --period 5y --interval 1d
Saves CSV to backend/data/{pair}_{interval}.csv
"""
import yfinance as yf
import argparse
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def fetch(pair="EURUSD", period="5y", interval="1d"):
    symbol = f"{pair.upper()}=X"
    print("Fetching", symbol)
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if df.empty:
        raise RuntimeError("No data downloaded. Check pair symbol or period/interval.")
    df = df.reset_index()[["Date", "Close", "Open", "High", "Low", "Volume"]]
    out = DATA_DIR / f"{pair.upper()}_{interval}.csv"
    df.to_csv(out, index=False)
    print("Saved to", out)
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=str, default="EURUSD", help="Currency pair, e.g. EURUSD, GBPUSD")
    parser.add_argument("--period", type=str, default="5y", help="yfinance period (e.g. 1y, 5y, max)")
    parser.add_argument("--interval", type=str, default="1d", help="yfinance interval (1d, 1h, 1m - depending on period)")
    args = parser.parse_args()
    fetch(args.pair, args.period, args.interval)
