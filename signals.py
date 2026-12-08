"""Alpha signals. Each returns a DataFrame (dates x stocks); higher = expected to outperform.
Every signal at date t uses only data up to and including t."""
import numpy as np
import pandas as pd


def zscore(df):
    """Cross-sectional z-score each day (comparable across signals)."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def momentum(close, lookback=252, skip=21):
    """12-1 momentum. Rationale: winners keep winning (investor under-reaction, herding).
    Skipping the last month avoids the short-term reversal effect."""
    return zscore(close.shift(skip) / close.shift(lookback) - 1)


def mean_reversion(close, window=20):
    """Short-term reversal. Rationale: temporary price pressure / liquidity demands
    push prices away from fair value and they snap back."""
    m, s = close.rolling(window).mean(), close.rolling(window).std()
    return zscore(-(close - m) / s)


def volume_signal(close, vol, ret_window=5, vol_window=20):
    """Fade recent moves that came on unusually high volume. Rationale: high-volume
    moves often reflect liquidity-driven / noise trading that later reverses."""
    ret = close.pct_change(fill_method=None)
    rel_vol = vol / vol.rolling(vol_window).mean().replace(0, np.nan)
    return zscore(-ret.rolling(ret_window).sum() * rel_vol)


def combine(*sigs):
    """Equal-weight average of z-scored signals."""
    return zscore(sum(sigs) / len(sigs))


def smooth(sig, n):
    """Average the signal over the last n days (past data only) to cut day-to-day churn."""
    return sig if n <= 1 else zscore(sig.rolling(n, min_periods=n).mean())
