"""v2: reduce turnover (signal smoothing + less frequent rebalancing) and use
Newey-West corrected IC t-stats. Settings are chosen on TRAIN data only.
   python main_v2.py              # real data (uses cached data/ from v1)
   python main_v2.py --synthetic  # smoke test only"""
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
OUT = C.RESULTS_DIR + "/v2"
os.makedirs(OUT, exist_ok=True)

close, vol, bench = data.load(args.synthetic)
ret = close.pct_change(fill_method=None)
bench_ret = bench.pct_change(fill_method=None).fillna(0)
split = pd.Timestamp(C.SPLIT)
train_mask = ret.index < split
periods = {"Train": train_mask, "Test": ~train_mask, "Full": np.ones(len(ret), bool)}


def build(name, p):
    if name == "Momentum":
        return S.momentum(close, lookback=p)
    if name == "MeanReversion":
        return S.mean_reversion(close, window=p)
    return S.volume_signal(close, vol, vol_window=p)


# ---- Step 1: same base-parameter selection as v1 (train only) -----------------------
grids = {"Momentum": [126, 189, 252], "MeanReversion": [10, 20, 40], "Volume": [10, 20, 30]}
base = {}
for name, grid in grids.items():
    scores = {}
    for p in grid:
        net, _, _ = B.run(B.long_short_weights(build(name, p)), ret, C.EXEC_LAG, C.COST_BPS)
        scores[p] = np.nan_to_num(M.sharpe(net[train_mask]), nan=-9)
    base[name] = max(scores, key=scores.get)
print("Base parameters (train only):", base)
raw = {n: build(n, p) for n, p in base.items()}


def make_signals(smooth_n):
    s = {n: S.smooth(x, smooth_n) for n, x in raw.items()}
    s["Combined"] = S.combine(*[s[n] for n in grids])
    return s


# ---- Step 2: choose smoothing + rebalance frequency on TRAIN only -------------------
SMOOTH, REBAL = [1, 5, 10], [1, 5, 10]
tune = []
for sm, rb in itertools.product(SMOOTH, REBAL):
    w = B.rebalance(B.long_short_weights(make_signals(sm)["Combined"]), rb)
    net, _, turn = B.run(w, ret, C.EXEC_LAG, C.COST_BPS)
    tune.append({"Smooth (days)": sm, "Rebalance (days)": rb,
                 "Train Sharpe (L/S net)": M.sharpe(net[train_mask]),
                 "Train turnover (x/yr)": turn[train_mask].mean() * M.ANN})
tune = pd.DataFrame(tune)
tune.round(3).to_csv(f"{OUT}/tuning_v2_train_only.csv", index=False)
print("\nTuning grid (TRAIN only, Combined long-short, net):\n", tune.round(3).to_string(index=False))
b = tune.loc[tune["Train Sharpe (L/S net)"].fillna(-9).idxmax()]
SM, RB = int(b["Smooth (days)"]), int(b["Rebalance (days)"])
print(f"\nChosen on train: smooth={SM} days, rebalance every {RB} days")

# ---- Step 3: run v1 (daily, unsmoothed) and v2 side by side -------------------------
configs = {"v1": (1, 1), "v2": (SM, RB)}
rows, nets = [], {}
for ver, (sm, rb) in configs.items():
    sigs = make_signals(sm)
    for name, sig in sigs.items():
        ic_all = M.information_coefficient(sig, ret, C.EXEC_LAG)
        for style, w0 in [("Long-Short", B.long_short_weights(sig)),
                          ("Long-Only", B.long_only_weights(sig, C.TOP_Q))]:
            net, _, turn = B.run(B.rebalance(w0, rb), ret, C.EXEC_LAG, C.COST_BPS)
            nets[(ver, name, style)] = net
            for pname, m in periods.items():
                ic = ic_all[ic_all.index.isin(ret.index[m])]
                r = M.summarize(net[m], turn[m], ic)
                r["IC t (naive)"] = r.pop("IC t-stat", np.nan)
                r["IC t (Newey-West)"] = M.newey_west_t(ic)
                rows.append({"Version": ver, "Signal": name, "Style": style, "Period": pname, **r})
res = pd.DataFrame(rows).round(3)
res.to_csv(f"{OUT}/results_v1_vs_v2.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 20)
print("\n=== TEST PERIOD, net of costs, v1 vs v2 ===")
print(res[res.Period == "Test"].drop(columns="Period").to_string(index=False))

# ---- Step 4: cost sensitivity v1 vs v2 (Combined long-short) ------------------------
sens = []
for ver, (sm, rb) in configs.items():
    w = B.rebalance(B.long_short_weights(make_signals(sm)["Combined"]), rb)
    for bps in [0, 5, 10, 20]:
        net, _, _ = B.run(w, ret, C.EXEC_LAG, bps)
        sens.append({"Version": ver, "Cost (bps)": bps,
                     "Train Sharpe": M.sharpe(net[train_mask]), "Test Sharpe": M.sharpe(net[~train_mask])})
sens = pd.DataFrame(sens).round(3)
sens.to_csv(f"{OUT}/cost_sensitivity_v1_vs_v2.csv", index=False)
print("\nCost sensitivity (Combined long-short):\n", sens.to_string(index=False))

# ---- Step 5: plot ------------------------------------------------------------------
cum = lambda r: (1 + r).cumprod()
fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
for ver in configs:
    ax[0].plot(cum(nets[(ver, "Combined", "Long-Short")]), label=f"Combined L/S {ver}")
    ax[1].plot(cum(nets[(ver, "Combined", "Long-Only")]), label=f"Combined long-only {ver}")
ax[1].plot(cum(bench_ret), "k--", label="Nifty 50")
ax[0].set_title("Long-short, net of costs: v1 vs v2")
ax[1].set_title("Long-only (top 20%), net of costs: v1 vs v2")
for a in ax:
    a.axvline(split, color="red", ls="--", alpha=.6); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/v1_vs_v2.png", dpi=140); plt.close()
print(f"\nSaved to {OUT}/")
