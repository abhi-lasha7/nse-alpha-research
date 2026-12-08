"""Live dashboard for the NSE alpha research project.
Run:  python -m streamlit run app.py"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import config as C
import data, signals as S, backtest as B, metrics as M

st.set_page_config(page_title="NSE Alpha Research", page_icon="📈", layout="wide")

PRESETS = {"v1: daily, no smoothing": dict(mom=189, mr=40, vol=10, sm=1, rb=1),
           "v2: smooth 5d, rebalance 10d": dict(mom=189, mr=40, vol=10, sm=5, rb=10)}
for k, v in dict(mom=189, mr=40, vol=10, sm=5, rb=10, cost=10).items():
    st.session_state.setdefault(k, v)


def apply_preset():
    for k, v in PRESETS.get(st.session_state.preset, {}).items():
        st.session_state[k] = v


@st.cache_data(show_spinner="Loading price data...")
def load(synthetic):
    return data.load(synthetic)


def strategy(close, vol, sel, mom, mr, vw, sm, rb, style, q, cost):
    ret = close.pct_change(fill_method=None)
    base = {}
    if "Momentum" in sel: base["Momentum"] = S.momentum(close, lookback=mom)
    if "Mean reversion" in sel: base["Mean reversion"] = S.mean_reversion(close, window=mr)
    if "Volume" in sel: base["Volume"] = S.volume_signal(close, vol, vol_window=vw)
    sm_sigs = {n: S.smooth(x, sm) for n, x in base.items()}
    vals = list(sm_sigs.values())
    sig = vals[0] if len(vals) == 1 else S.combine(*vals)
    w0 = B.long_short_weights(sig) if style == "Long-Short" else B.long_only_weights(sig, q)
    net, gross, turn = B.run(B.rebalance(w0, rb), ret, C.EXEC_LAG, cost)
    return ret, sig, net, turn, sm_sigs


# ------------------------------- sidebar --------------------------------------------
sb = st.sidebar
sb.title("Controls")
has_real = os.path.exists(f"{C.DATA_DIR}/close.csv")
src = sb.radio("Data", ["Real NSE (Yahoo Finance)", "Synthetic (demo only)"], index=0 if has_real else 1)
synthetic = src.startswith("Synthetic")
sb.selectbox("Preset", ["Custom"] + list(PRESETS), key="preset", on_change=apply_preset)
sel = sb.multiselect("Signals", ["Momentum", "Mean reversion", "Volume"],
                     default=["Momentum", "Mean reversion", "Volume"])
sb.slider("Momentum lookback (days)", 63, 252, step=21, key="mom")
sb.slider("Mean-reversion window (days)", 5, 60, key="mr")
sb.slider("Volume window (days)", 5, 40, key="vol")
sb.slider("Smooth signal over (days)", 1, 20, key="sm")
sb.slider("Rebalance every (days)", 1, 21, key="rb")
sb.slider("Transaction cost (bps)", 0, 30, key="cost")
style = sb.radio("Portfolio", ["Long-Short", "Long-Only"], horizontal=True)
q = sb.slider("Long-only: top share of stocks (%)", 10, 40, 20) / 100
split = pd.Timestamp(sb.date_input("Train / test split", pd.Timestamp(C.SPLIT)))

# ------------------------------- main -----------------------------------------------
st.title("📈 Alpha Research & Backtesting on NSE Equities")
if synthetic:
    st.warning("Synthetic random data: for testing only. Results are meaningless. "
               "Run `python main.py` once to download real NSE data, then reload this page.")
if not sel:
    st.info("Select at least one signal in the sidebar.")
    st.stop()

close, vol, bench = load(synthetic)
p = st.session_state
ret, sig, net, turn, sm_sigs = strategy(close, vol, sel, p.mom, p.mr, p.vol, p.sm, p.rb, style, q, p.cost)
bench_ret = bench.pct_change(fill_method=None).fillna(0)
ew = ret.mean(axis=1).fillna(0)
ic_all = M.information_coefficient(sig, ret, C.EXEC_LAG)
masks = {"Train": ret.index < split, "Test": ret.index >= split, "Full": np.ones(len(ret), bool)}


def row(label, r, t=None, ic=None):
    d = {"Strategy": label}
    d.update(M.summarize(r, t if t is not None else pd.Series(0.0, index=r.index), ic))
    if ic is not None:
        d["IC t (NW)"] = M.newey_west_t(ic)
        d.pop("IC t-stat", None)
    return d


tabs = st.tabs(["Overview", "Costs", "Signals", "Tuning (train only)", "About"])

with tabs[0]:
    test = row("x", net[masks["Test"]], turn[masks["Test"]], ic_all[ic_all.index >= split])
    c = st.columns(5)
    c[0].metric("Test Sharpe (net)", f"{test['Sharpe']:.2f}")
    c[1].metric("Test CAGR", f"{test['CAGR %']:.1f}%")
    c[2].metric("Test max drawdown", f"{test['MaxDD %']:.1f}%")
    c[3].metric("Turnover (×/yr)", f"{test['Turnover (ann, x)']:.0f}")
    c[4].metric("Test IC t (Newey-West)", f"{test['IC t (NW)']:.2f}")

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot((1 + net).cumprod(), label=f"{style} strategy (net)", lw=2)
    ax[0].plot((1 + bench_ret).cumprod(), "k--", label="Nifty 50")
    ax[0].plot((1 + ew).cumprod(), color="gray", ls=":", label="Equal-weight universe")
    dd = lambda r: (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1
    ax[1].plot(dd(net), label="Strategy drawdown"); ax[1].plot(dd(bench_ret), "k--", label="Nifty drawdown")
    for a in ax:
        a.axvline(split, color="red", ls="--", alpha=.6); a.grid(alpha=.3); a.legend()
    ax[0].set_title("Growth of 1 (net of costs). Red line = start of test period")
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    rows = [row(f"Strategy · {k}", net[m], turn[m], ic_all[ic_all.index.isin(ret.index[m])]) for k, m in masks.items()]
    rows += [row(f"Nifty 50 · {k}", bench_ret[m]) for k, m in masks.items() if k != "Full"]
    rows += [row(f"Equal-weight · {k}", ew[m]) for k, m in masks.items() if k != "Full"]
    st.dataframe(pd.DataFrame(rows).set_index("Strategy").round(3), width="stretch")
    st.caption("Tuning sliders while watching the Test numbers makes Test no longer out-of-sample. "
               "Use the Tuning tab (train only) to choose settings.")

with tabs[1]:
    st.subheader("Sharpe vs transaction cost")
    out = []
    for bps in [0, 5, 10, 20, 30]:
        n2 = strategy(close, vol, sel, p.mom, p.mr, p.vol, p.sm, p.rb, style, q, bps)[2]
        out.append({"Cost (bps)": bps, "Train Sharpe": M.sharpe(n2[masks["Train"]]),
                    "Test Sharpe": M.sharpe(n2[masks["Test"]])})
    cs = pd.DataFrame(out).set_index("Cost (bps)")
    st.line_chart(cs)
    st.dataframe(cs.round(3), width="stretch")
    st.caption("An edge that disappears at realistic costs is not tradable. Compare the Daily preset with v2.")

with tabs[2]:
    st.subheader("Each selected signal on its own (same smoothing and rebalancing)")
    rows, lsr = [], {}
    for n, s in sm_sigs.items():
        w0 = B.long_short_weights(s) if style == "Long-Short" else B.long_only_weights(s, q)
        n2, _, t2 = B.run(B.rebalance(w0, p.rb), ret, C.EXEC_LAG, p.cost)
        ic2 = M.information_coefficient(s, ret, C.EXEC_LAG)
        rt = ic2[ic2.index >= split]
        rows.append({"Signal": n, "Test Sharpe": M.sharpe(n2[masks["Test"]]), "Test IC": rt.mean(),
                     "Test IC t (NW)": M.newey_west_t(rt), "Turnover (×/yr)": t2[masks["Test"]].mean() * M.ANN})
        lsr[n] = B.run(B.rebalance(B.long_short_weights(s), p.rb), ret, C.EXEC_LAG, p.cost)[0]
    st.dataframe(pd.DataFrame(rows).set_index("Signal").round(3), width="stretch")
    if len(lsr) > 1:
        st.write("Correlation of long-short daily returns (low = better diversification)")
        st.dataframe(pd.DataFrame(lsr).corr().round(2), width="stretch")
    with st.expander("Economic rationale"):
        st.markdown("- **Momentum (12-1):** winners keep winning (under-reaction, herding); the last month is skipped to avoid short-term reversal.\n"
                    "- **Mean reversion:** temporary liquidity pressure pushes prices from fair value, then they snap back.\n"
                    "- **Volume:** high-volume moves are often noise or liquidity trades that reverse.")

with tabs[3]:
    st.subheader("Choose smoothing and rebalancing on TRAIN data only")
    st.caption("Uses the current signals, portfolio type and cost. Only train-period Sharpe is shown, so test stays untouched.")
    if st.button("Run train-only grid"):
        g = []
        for sm in [1, 5, 10]:
            for rb in [1, 5, 10]:
                _, _, n2, t2, _ = strategy(close, vol, sel, p.mom, p.mr, p.vol, sm, rb, style, q, p.cost)
                g.append({"Smooth (days)": sm, "Rebalance (days)": rb,
                          "Train Sharpe": M.sharpe(n2[masks["Train"]]),
                          "Train turnover (×/yr)": t2[masks["Train"]].mean() * M.ANN})
        g = pd.DataFrame(g).round(3)
        st.dataframe(g, width="stretch", hide_index=True)
        b = g.loc[g["Train Sharpe"].fillna(-9).idxmax()]
        st.success(f"Best on train: smooth {int(b['Smooth (days)'])} days, rebalance every {int(b['Rebalance (days)'])} days")

with tabs[4]:
    st.markdown(f"""
**Pipeline:** download adjusted prices → signals (cross-sectional z-scores) → portfolio weights → backtest → metrics.

- **No lookahead:** signal at close *t*, trade at close *t+1*, earn the day *t+2* return (`EXEC_LAG = {C.EXEC_LAG}`).
- **Costs:** turnover × cost in bps, charged when the trade happens.
- **IC:** daily Spearman correlation of signal and the return it earns; t-stats use Newey-West errors.
- **Limitations:** survivorship bias (today's index members), short test window, flat cost model, no slippage or capacity limits.

Universe: **{close.shape[1]} stocks**, {close.index[0].date()} to {close.index[-1].date()}.
""")