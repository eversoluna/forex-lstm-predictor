from pathlib import Path
import pandas as pd

def load_pair_data(pair, interval="1d", data_dir=None):
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
    path = Path(data_dir) / f"{pair.upper()}_{interval}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=["Date"])
    return df
