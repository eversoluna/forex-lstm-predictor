
backend/
 - data/fetch_data.py  # fetches pair data via yfinance
 - data/{pair}_{interval}.csv  # stored data
 - model/train_lstm.py  # train LSTM for a pair
 - model/predictor_lstm.py  # inference helper
 - notebooks/forex_backtest.ipynb  # demo walk-forward backtest
