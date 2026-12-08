"""Download, cache and clean price data."""
import os
import numpy as np
import pandas as pd
import config as C


def download():
    import yfinance as yf
    os.makedirs(C.DATA_DIR, exist_ok=True)
    px = yf.download(C.TICKERS, start=C.START, end=C.END, auto_adjust=True, progress=False)
    px["Close"].to_csv(f"{C.DATA_DIR}/close.csv")
    px["Volume"].to_csv(f"{C.DATA_DIR}/volume.csv")
    b = yf.download(C.BENCH, start=C.START, end=C.END, auto_adjust=True, progress=False)["Close"]
    b = b.squeeze()
    b.to_csv(f"{C.DATA_DIR}/bench.csv", header=True)


def synthetic(n_days=2750, n_stocks=40, seed=7):
    """Random-walk data ONLY for testing that the code runs. Results are meaningless."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, n_days)
    rets = mkt[:, None] + rng.normal(0.0001, 0.015, (n_days, n_stocks))
    cols = [f"S{i}.NS" for i in range(n_stocks)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, 0)), idx, cols)
    vol = pd.DataFrame(rng.lognormal(13, 0.4, (n_days, n_stocks)), idx, cols)
    bench = pd.Series(10000 * np.exp(np.cumsum(mkt)), idx, name="bench")
    return close, vol, bench


def load(use_synthetic=False):
    if use_synthetic:
        close, vol, bench = synthetic()
    else:
        if not os.path.exists(f"{C.DATA_DIR}/close.csv"):
            print("Downloading data from Yahoo Finance...")
            download()
        rd = lambda f: pd.read_csv(f"{C.DATA_DIR}/{f}.csv", index_col=0, parse_dates=True)
        close, vol = rd("close"), rd("volume")
        bench = rd("bench").iloc[:, 0]
    # cleaning: drop stocks with too many gaps, fill only short gaps
    keep = close.columns[close.isna().mean() <= C.MAX_MISSING]
    dropped = sorted(set(close.columns) - set(keep))
    if dropped:
        print(f"Dropped for missing data: {dropped}")
    close, vol = close[keep].ffill(limit=5), vol[keep].fillna(0)
    close = close.dropna(how="all")
    vol = vol.reindex(close.index)
    bench = bench.reindex(close.index).ffill()
    print(f"Universe: {close.shape[1]} stocks, {close.index[0].date()} to {close.index[-1].date()}")
    return close, vol, bench
