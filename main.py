"""Run the full research pipeline.
   python main.py              # real NSE data (needs internet)
   python main.py --synthetic  # smoke test with fake data (results meaningless)"""
import argparse, itertools, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import data, signals as S, backtest as B, metrics as M

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true")
args = ap.parse_args()
os.makedirs(C.RESULTS_DIR, exist_ok=True)

close, vol, bench = data.load(args.synthetic)
ret = close.pct_change(fill_method=None)
bench_ret = bench.pct_change(fill_method=None).fillna(0)
split = pd.Timestamp(C.SPLIT)
train_mask = ret.index < split


def build(name, p):
    if name == "Momentum":
        return S.momentum(close, lookback=p)
    if name == "MeanReversion":
        return S.mean_reversion(close, window=p)
    return S.volume_signal(close, vol, vol_window=p)


# ---- 1. Parameter selection on TRAIN data only -------------------------------------
grids = {"Momentum": [126, 189, 252], "MeanReversion": [10, 20, 40], "Volume": [10, 20, 30]}
best, tuning = {}, []
for name, grid in grids.items():
    for p in grid:
        sig = build(name, p)
        net, _, _ = B.run(B.long_short_weights(sig), ret, C.EXEC_LAG, C.COST_BPS)
        sh = M.sharpe(net[train_mask])
        tuning.append({"Signal": name, "Param": p, "Train Sharpe (L/S, net)": sh})
    sub = [t for t in tuning if t["Signal"] == name]
    best[name] = max(sub, key=lambda t: np.nan_to_num(t["Train Sharpe (L/S, net)"], nan=-9))["Param"]
pd.DataFrame(tuning).to_csv(f"{C.RESULTS_DIR}/tuning_train_only.csv", index=False)
print("\nParameters chosen on TRAIN only:", best)

sigs = {n: build(n, p) for n, p in best.items()}
sigs["Combined"] = S.combine(*[sigs[n] for n in grids])

# ---- 2. Backtest every signal, long-short and long-only ----------------------------
periods = {"Train": ret.index < split, "Test": ret.index >= split,
           "Full": np.ones(len(ret), bool)}
rows, nets = [], {}
for name, sig in sigs.items():
    ic_all = M.information_coefficient(sig, ret, C.EXEC_LAG)
    for style, w in [("Long-Short", B.long_short_weights(sig)),
                     ("Long-Only", B.long_only_weights(sig, C.TOP_Q))]:
        net, gross, turn = B.run(w, ret, C.EXEC_LAG, C.COST_BPS)
        nets[(name, style)] = net
        for pname, m in periods.items():
            ic = ic_all[ic_all.index.isin(ret.index[m])]
            rows.append({"Signal": name, "Style": style, "Period": pname,
                         **M.summarize(net[m], turn[m], ic)})

# benchmarks
ew = ret.mean(axis=1).fillna(0)
for bname, r in [("Nifty 50 (index)", bench_ret), ("Equal-weight universe", ew)]:
    for pname, m in periods.items():
        rows.append({"Signal": bname, "Style": "Buy&Hold", "Period": pname,
                     **M.summarize(r[m], pd.Series(0.0, index=r[m].index))})

res = pd.DataFrame(rows).round(3)
res.to_csv(f"{C.RESULTS_DIR}/results.csv", index=False)
pd.set_option("display.width", 200, "display.max_columns", 20)
print("\n=== RESULTS (net of costs) ===")
print(res[res.Period != "Full"].to_string(index=False))

# ---- 3. Signal correlation (why combining helps) -----------------------------------
ls = pd.DataFrame({n: nets[(n, "Long-Short")] for n in grids})
corr = ls.corr()
corr.round(3).to_csv(f"{C.RESULTS_DIR}/signal_return_correlation.csv")
print("\nCorrelation of long-short daily returns:\n", corr.round(2))

# ---- 4. Plots ----------------------------------------------------------------------
def cum(r): return (1 + r).cumprod()

fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
for n in sigs:
    ax[0].plot(cum(nets[(n, "Long-Short")]), label=n, lw=2 if n == "Combined" else 1)
ax[0].set_title("Long-Short (dollar-neutral), net of costs")
for n in ["Momentum", "Combined"]:
    ax[1].plot(cum(nets[(n, "Long-Only")]), label=f"{n} (top 20%)")
ax[1].plot(cum(bench_ret), "k--", label="Nifty 50")
ax[1].plot(cum(ew), color="gray", ls=":", label="Equal-weight universe")
ax[1].set_title("Long-Only vs benchmarks, net of costs")
for a in ax:
    a.axvline(split, color="red", ls="--", alpha=.6); a.legend(); a.grid(alpha=.3)
    a.text(split, a.get_ylim()[1], " test →", color="red", va="top")
plt.tight_layout(); plt.savefig(f"{C.RESULTS_DIR}/cumulative_returns.png", dpi=140); plt.close()

plt.figure(figsize=(11, 4))
for n in ["Momentum", "MeanReversion", "Volume", "Combined"]:
    plt.plot(M.drawdown_series(nets[(n, "Long-Short")]), label=n)
plt.title("Drawdowns, long-short, net of costs"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{C.RESULTS_DIR}/drawdowns.png", dpi=140); plt.close()

plt.figure(figsize=(4.5, 4))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(3), corr.columns, rotation=45); plt.yticks(range(3), corr.index)
for i in range(3):
    for j in range(3):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
plt.title("Signal return correlation"); plt.tight_layout()
plt.savefig(f"{C.RESULTS_DIR}/correlation.png", dpi=140); plt.close()

# ---- 5. Cost sensitivity (shows robustness) ----------------------------------------
sens = []
w = B.long_short_weights(sigs["Combined"])
for bps in [0, 5, 10, 20, 30]:
    net, _, _ = B.run(w, ret, C.EXEC_LAG, bps)
    sens.append({"Cost (bps)": bps, "Train Sharpe": M.sharpe(net[train_mask]),
                 "Test Sharpe": M.sharpe(net[~train_mask])})
sens = pd.DataFrame(sens).round(3)
sens.to_csv(f"{C.RESULTS_DIR}/cost_sensitivity.csv", index=False)
print("\nCost sensitivity (Combined, long-short):\n", sens.to_string(index=False))
print(f"\nSaved tables and plots in {C.RESULTS_DIR}/")
