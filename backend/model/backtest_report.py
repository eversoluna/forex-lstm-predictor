#!/usr/bin/env python3
"""
Backtrader backtest with automated performance reporting (CSV + HTML with charts).
Saves reports to reports/ directory.
"""
import backtrader as bt
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
import backend.model.predictor_lstm as predictor
import matplotlib.pyplot as plt
import math
import datetime as dt

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT.parents[1] / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

class LSTMPredictStrategy(bt.Strategy):
    params = (("pair", "EURUSD"), ("window", 30),)

    def __init__(self):
        self.data_close = self.datas[0].close
        self.order = None
        self.model_pair = self.p.pair
        self.equity_curve = []
        self.dates = []
        self.trades = []  # list of dicts: entry_dt, exit_dt, size, pnl, price_entry, price_exit

        # track current open trade info
        self._trade_entry_dt = None
        self._trade_entry_price = None
        self._trade_size = 0

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        # Completed
        if order.status in [order.Completed]:
            if order.isbuy():
                # record entry
                self._trade_entry_dt = self.datas[0].datetime.date(0)
                self._trade_entry_price = order.executed.price
                self._trade_size = order.executed.size
            elif order.issell():
                self._trade_entry_dt = self.datas[0].datetime.date(0)
                self._trade_entry_price = order.executed.price
                self._trade_size = order.executed.size

    def notify_trade(self, trade):
        if trade.isclosed:
            # trade.pnl and trade.pnlcomm are available
            entry_dt = self._trade_entry_dt
            exit_dt = self.datas[0].datetime.date(0)
            entry_price = self._trade_entry_price
            exit_price = trade.price if hasattr(trade, 'price') else float(self.data_close[0])
            size = self._trade_size
            pnl = trade.pnl
            self.trades.append({"entry_dt": str(entry_dt), "exit_dt": str(exit_dt),
                                "size": float(size), "pnl": float(pnl),
                                "entry_price": float(entry_price) if entry_price is not None else None,
                                "exit_price": float(exit_price)})
            # reset entry placeholders
            self._trade_entry_dt = None
            self._trade_entry_price = None
            self._trade_size = 0

    def next(self):
        # record equity and date
        try:
            cur_dt = self.datas[0].datetime.date(0)
        except Exception:
            cur_dt = bt.num2date(self.datas[0].datetime[0])
        self.dates.append(cur_dt)
        self.equity_curve.append(self.broker.getvalue())

        if len(self) <= self.p.window:
            return
        # prepare recent closes (most recent last)
        closes = np.array([self.data_close[-i] for i in range(self.p.window, 0, -1)])
        try:
            pred = predictor.predict_next(self.model_pair, closes)
        except Exception as e:
            # prediction error; skip
            return
        cur_price = float(self.data_close[0])
        if self.position:
            # if in position and prediction reverses, close
            if (self.position.size > 0 and pred < cur_price) or (self.position.size < 0 and pred > cur_price):
                self.close()
        else:
            if pred > cur_price:
                self.buy()
            elif pred < cur_price:
                # open short
                self.sell()

def analyze_metrics(trades, equity_series, dates):
    # trades: list of dicts with 'entry_dt','exit_dt','pnl'
    df_trades = pd.DataFrame(trades)
    total_return = (equity_series[-1] / equity_series[0] - 1.0) if len(equity_series)>1 else 0.0
    # annualized return approximate based on days
    days = (pd.to_datetime(dates[-1]) - pd.to_datetime(dates[0])).days if len(dates)>1 else 1
    ann_return = (1+total_return)**(365.0/days)-1 if days>0 else 0.0
    # equity daily returns
    eq = pd.Series(equity_series, index=pd.to_datetime(dates))
    returns = eq.pct_change().fillna(0)
    # Sharpe ratio (annualized) - assume 0% risk-free
    if returns.std() != 0:
        sharpe = (returns.mean() / returns.std()) * math.sqrt(252)
    else:
        sharpe = float('nan')
    # max drawdown
    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    max_dd = drawdown.min()
    # trades metrics
    win_trades = [t for t in trades if t["pnl"]>0] if len(trades)>0 else []
    loss_trades = [t for t in trades if t["pnl"]<=0] if len(trades)>0 else []
    win_rate = len(win_trades)/len(trades) if len(trades)>0 else float('nan')
    avg_win = (sum(t["pnl"] for t in win_trades)/len(win_trades)) if len(win_trades)>0 else 0.0
    avg_loss = (sum(t["pnl"] for t in loss_trades)/len(loss_trades)) if len(loss_trades)>0 else 0.0
    avg_win_loss = (abs(avg_win)/abs(avg_loss)) if avg_loss!=0 else float('nan')
    num_trades = len(trades)
    metrics = {
        "total_return": float(total_return),
        "annualized_return": float(ann_return),
        "sharpe_annual": float(sharpe) if not pd.isna(sharpe) else None,
        "max_drawdown": float(max_dd),
        "win_rate": float(win_rate) if not pd.isna(win_rate) else None,
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "avg_win_loss": float(avg_win_loss) if not pd.isna(avg_win_loss) else None,
        "num_trades": int(num_trades)
    }
    return metrics, eq, drawdown

def plot_and_save(eq, drawdown, out_prefix):
    plt.figure(figsize=(10,6))
    plt.plot(eq.index, eq.values)
    plt.title("Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    eq_path = Path(out_prefix + "_equity.png")
    plt.savefig(eq_path, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10,4))
    plt.plot(drawdown.index, drawdown.values)
    plt.title("Drawdown")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    dd_path = Path(out_prefix + "_drawdown.png")
    plt.savefig(dd_path, bbox_inches="tight")
    plt.close()
    return eq_path, dd_path

def run_report(pair="EURUSD", cash=10000.0, window=30):
    csv_path = DATA_DIR / f"{pair}_{'1d'}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f\"Data file missing: {csv_path}. Run fetch_data.py to download pair data.\")
    df = pd.read_csv(csv_path, parse_dates=[\"Date\"]).sort_values(\"Date\").set_index(\"Date\")
    data = bt.feeds.PandasData(dataname=df)

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(data)
    cerebro.broker.setcash(cash)
    cerebro.addstrategy(LSTMPredictStrategy, pair=pair, window=window)

    # run
    strat = cerebro.run()[0]
    eq = strat.equity_curve
    dates = strat.dates
    trades = strat.trades

    # analyze
    metrics, eq_series, drawdown = analyze_metrics(trades, eq, dates)

    # prepare report files
    ts = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_prefix = REPORTS_DIR / f\"{pair}_report_{ts}\"
    # save metrics to json and csv
    (out_prefix.with_suffix('.json')).write_text(pd.Series(metrics).to_json())
    pd.Series(metrics).to_csv(out_prefix.with_suffix('.metrics.csv'))
    # trades CSV
    if len(trades)>0:
        pd.DataFrame(trades).to_csv(out_prefix.with_suffix('.trades.csv'), index=False)
    else:
        pd.DataFrame([], columns=['entry_dt','exit_dt','size','pnl','entry_price','exit_price']).to_csv(out_prefix.with_suffix('.trades.csv'), index=False)

    # plot equity and drawdown
    eq_path, dd_path = plot_and_save(eq_series, drawdown, str(out_prefix))

    # generate simple HTML report
    html = f\"\"\"<html><head><title>Backtest Report - {pair}</title></head><body>
    <h1>Backtest Report - {pair}</h1>
    <h2>Metrics</h2>
    <pre>{pd.Series(metrics).to_string()}</pre>
    <h2>Equity Curve</h2>
    <img src='{eq_path.name}' style='max-width:100%;height:auto'/>
    <h2>Drawdown</h2>
    <img src='{dd_path.name}' style='max-width:100%;height:auto'/>
    <h2>Trades</h2>
    <p>Download CSV: <a href='{out_prefix.name}.trades.csv'>trades.csv</a></p>
    </body></html>\"\"\"
    html_path = out_prefix.with_suffix('.html')
    html_path.write_text(html)

    # copy images next to html
    shutil.copy(eq_path, html_path.parent / eq_path.name)
    shutil.copy(dd_path, html_path.parent / dd_path.name)

    print('Report saved to:', str(html_path))
    return {"html": str(html_path), "metrics": metrics, "trades_csv": str(out_prefix.with_suffix('.trades.csv'))}

if __name__ == '__main__':
    import argparse, shutil
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=str, default="EURUSD")
    parser.add_argument("--cash", type=float, default=10000.0)
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()
    res = run_report(args.pair, args.cash, args.window)
    print(res)
