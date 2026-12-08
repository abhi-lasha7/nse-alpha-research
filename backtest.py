"""Vectorised backtester with explicit next-day execution and transaction costs."""
import numpy as np
import pandas as pd


def long_short_weights(sig):
    """Dollar-neutral: weights proportional to demeaned signal, gross exposure = 1."""
    z = sig.sub(sig.mean(axis=1), axis=0)
    return z.div(z.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def long_only_weights(sig, q=0.2):
    """Equal-weight the top-q fraction of stocks. Realistic for Indian cash equities."""
    r = sig.rank(axis=1, pct=True)
    sel = (r >= 1 - q).astype(float).where(sig.notna(), 0.0)
    return sel.div(sel.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def run(weights, ret, lag=2, cost_bps=10):
    """weights[t] is decided with data up to close t.
    lag=2 -> trade at close t+1, position earns the day t+2 return (no lookahead).
    Cost = turnover * cost_bps, charged on the day the trade happens."""
    w = weights.shift(lag).fillna(0.0)
    gross = (w * ret.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover * cost_bps / 1e4
    return net, gross, turnover


def rebalance(weights, every):
    """Update target weights only every `every` days and hold them in between."""
    if every <= 1:
        return weights
    return weights.iloc[::every].reindex(weights.index).ffill().fillna(0.0)
