import numpy as np
import pandas as pd

ANN = 252


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(ANN) if r.std() > 0 else np.nan


def cagr(r):
    return (1 + r).prod() ** (ANN / max(len(r), 1)) - 1


def max_drawdown(r):
    c = (1 + r).cumprod()
    return (c / c.cummax() - 1).min()


def drawdown_series(r):
    c = (1 + r).cumprod()
    return c / c.cummax() - 1


def information_coefficient(sig, ret, lag=2):
    """Daily cross-sectional Spearman corr between signal(t) and the return it would earn."""
    fwd = ret.shift(-lag)
    mask = sig.notna() & fwd.notna()
    s, f = sig.where(mask), fwd.where(mask)
    ic = s.rank(axis=1).corrwith(f.rank(axis=1), axis=1).dropna()
    return ic


def summarize(net, turnover, ic=None):
    out = {
        "Sharpe": sharpe(net),
        "CAGR %": cagr(net) * 100,
        "Vol % (ann)": net.std() * np.sqrt(ANN) * 100,
        "MaxDD %": max_drawdown(net) * 100,
        "Turnover (ann, x)": turnover.mean() * ANN,
    }
    if ic is not None and len(ic):
        out["IC mean"] = ic.mean()
        out["IC t-stat"] = ic.mean() / ic.std() * np.sqrt(len(ic)) if ic.std() > 0 else np.nan
    return out


def newey_west_t(x, lags=None):
    """t-stat of the mean with Newey-West (Bartlett kernel) standard errors.
    Daily ICs overlap and are autocorrelated, so the naive t-stat is too optimistic."""
    x = pd.Series(x).dropna().values
    n = len(x)
    if n < 30:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    xm = x - x.mean()
    var = xm @ xm / n
    for l in range(1, lags + 1):
        var += 2 * (1 - l / (lags + 1)) * (xm[l:] @ xm[:-l]) / n
    return x.mean() / np.sqrt(var / n)
