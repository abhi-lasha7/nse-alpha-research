"""Sanity tests for the backtest. Run:  python tests.py
Uses synthetic data, so no internet is needed. Every test should print PASS."""
import numpy as np
import pandas as pd
import config as C
import data, signals as S, backtest as B, metrics as M

close, vol, bench = data.synthetic()
ret = close.pct_change(fill_method=None)
LAG = C.EXEC_LAG
results = []


def check(name, cond, detail=""):
    results.append(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))


# 1. Signals must be causal: changing FUTURE prices must not change PAST signal values.
T = 2000
c2, v2 = close.copy(), vol.copy()
c2.iloc[T + 1:] *= 3.0                      # wreck the future
v2.iloc[T + 1:] *= 5.0
for name, f1, f2 in [
    ("momentum", S.momentum(close), S.momentum(c2)),
    ("mean reversion", S.mean_reversion(close), S.mean_reversion(c2)),
    ("volume signal", S.volume_signal(close, vol), S.volume_signal(c2, v2)),
    ("smoothed combined", S.smooth(S.combine(S.momentum(close), S.mean_reversion(close)), 5),
     S.smooth(S.combine(S.momentum(c2), S.mean_reversion(c2)), 5)),
]:
    same = np.allclose(f1.iloc[:T + 1].fillna(0).values, f2.iloc[:T + 1].fillna(0).values)
    check(f"{name}: past values unaffected by future data", same)

# 2. Alignment check: a signal that KNOWS the return it will earn must show IC ~ 1,
#    while a signal that knows the return one day earlier must show IC ~ 0 (execution delay works).
cheat_exact = ret.shift(-LAG)               # exactly the return a lag-2 position earns
cheat_early = ret.shift(-1)                 # the return that happens BEFORE we can trade
ic_exact = M.information_coefficient(cheat_exact, ret, LAG).mean()
ic_early = M.information_coefficient(cheat_early, ret, LAG).mean()
check("perfect-foresight signal gives IC close to 1", ic_exact > 0.95, f"IC={ic_exact:.3f}")
check("signal known only before the delay gives IC close to 0", abs(ic_early) < 0.05, f"IC={ic_early:.3f}")

# 3. The cheating signal must make money in the backtest, the early one must not.
net_exact, _, _ = B.run(B.long_short_weights(cheat_exact), ret, LAG, 0)
net_early, _, _ = B.run(B.long_short_weights(cheat_early), ret, LAG, 0)
check("backtest profits from true foresight (Sharpe > 5)", M.sharpe(net_exact) > 5, f"Sharpe={M.sharpe(net_exact):.1f}")
check("backtest does NOT profit from stale information (|Sharpe| < 1)", abs(M.sharpe(net_early)) < 1,
      f"Sharpe={M.sharpe(net_early):.2f}")

# 4. Random signal must give no edge.
rng = np.random.default_rng(0)
rand = pd.DataFrame(rng.normal(size=ret.shape), ret.index, ret.columns)
net_r, _, _ = B.run(B.long_short_weights(rand), ret, LAG, 0)
check("random signal: IC near 0", abs(M.information_coefficient(rand, ret, LAG).mean()) < 0.01)
check("random signal: |Sharpe| < 1 before costs", abs(M.sharpe(net_r)) < 1, f"Sharpe={M.sharpe(net_r):.2f}")

# 5. Weight construction.
sig = S.momentum(close)
ls = B.long_short_weights(sig).dropna(how="all")
live = ls[ls.abs().sum(axis=1) > 0]
check("long-short weights sum to 0 (dollar neutral)", np.allclose(live.sum(axis=1), 0, atol=1e-9))
check("long-short gross exposure = 1", np.allclose(live.abs().sum(axis=1), 1, atol=1e-9))
lo = B.long_only_weights(sig, 0.2)
live_lo = lo[lo.sum(axis=1) > 0]
check("long-only weights sum to 1", np.allclose(live_lo.sum(axis=1), 1, atol=1e-9))
check("long-only has no negative weights", (lo >= 0).all().all())
check("long-only holds about the top 20%", abs((live_lo > 0).sum(axis=1).mean() / ret.shape[1] - 0.2) < 0.03)

# 6. Costs and turnover.
const = pd.DataFrame(1 / ret.shape[1], ret.index, ret.columns)
net_c, gross_c, turn_c = B.run(const, ret, LAG, 10)
check("constant weights: turnover only on the first trade", turn_c.iloc[5:].abs().sum() < 1e-9)
flip = const.copy()
flip.iloc[::2] *= -1                         # flip every day: turnover 2.0 per day
net_f, gross_f, turn_f = B.run(flip, ret, LAG, 10)
check("full flip each day: turnover = 2 per day", abs(turn_f.iloc[10:-10].mean() - 2) < 1e-9)
check("net = gross - turnover x cost", np.allclose(net_f, gross_f - turn_f * 10 / 1e4))

# 7. Rebalancing holds weights between rebalance days.
rb = B.rebalance(B.long_short_weights(sig), 5)
changes = (rb.diff().abs().sum(axis=1) > 1e-12)
changes.iloc[0] = False
check("rebalance(5): weights change only every 5th day", changes.iloc[1:].to_numpy().nonzero()[0].size == 0 or
      set(np.where(changes.values)[0] % 5) <= {0})

# 8. Metrics on known numbers.
r = pd.Series([0.10, -0.50, 0.20])
check("max drawdown = -50% on [+10%, -50%, +20%]", abs(M.max_drawdown(r) + 0.5) < 1e-9)
flat = pd.Series([0.001] * 252)
check("CAGR of +0.1%/day over 252 days is about 28.6%", abs(M.cagr(flat) - (1.001 ** 252 - 1)) < 1e-9)
x = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 500))
check("sharpe formula = mean/std*sqrt(252)", abs(M.sharpe(x) - x.mean() / x.std() * np.sqrt(252)) < 1e-9)
iid = pd.Series(np.random.default_rng(2).normal(0.1, 1, 2000))
check("Newey-West t close to naive t for independent data",
      abs(M.newey_west_t(iid) - iid.mean() / iid.std() * np.sqrt(len(iid))) < 0.5)

print(f"\n{sum(results)}/{len(results)} tests passed")
raise SystemExit(0 if all(results) else 1)