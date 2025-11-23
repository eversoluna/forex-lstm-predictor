#!/usr/bin/env python3
"""
Backtrader-based backtesting for trained Forex LSTM model.
Simulates trading on predictions: if model predicts next close > current close, go long; otherwise short.
Computes performance metrics and plots equity curve.
"""
import backtrader as bt
import pandas as pd
import numpy as np
from pathlib import Path
import backend.model.predictor_lstm as predictor

class LSTMPredictStrategy(bt.Strategy):
    params = (("pair", "EURUSD"), ("window", 30),)

    def __init__(self):
        self.data_close = self.datas[0].close
        self.order = None
        self.model_pair = self.p.pair

    def next(self):
        if len(self) <= self.p.window:
            return
        closes = np.array([self.data_close[-i] for i in range(self.p.window, 0, -1)])
        pred = predictor.predict_next(self.model_pair, closes)
        if self.position:
            if (self.position.size > 0 and pred < self.data_close[0]) or (self.position.size < 0 and pred > self.data_close[0]):
                self.close()
        else:
            if pred > self.data_close[0]:
                self.buy()
            elif pred < self.data_close[0]:
                self.sell()

def run_backtest(pair="EURUSD", cash=10000.0, window=30):
    ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = ROOT / "data"
    csv_path = DATA_DIR / f"{pair}_{'1d'}.csv"
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df.set_index("Date", inplace=True)
    data = bt.feeds.PandasData(dataname=df)

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.broker.set_cash(cash)
    cerebro.addstrategy(LSTMPredictStrategy, pair=pair, window=window)

    print(f"Starting Portfolio Value: {cerebro.broker.getvalue():.2f}")
    cerebro.run()
    print(f"Final Portfolio Value: {cerebro.broker.getvalue():.2f}")
    cerebro.plot()

if __name__ == "__main__":
    run_backtest("EURUSD")
