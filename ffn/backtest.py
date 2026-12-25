"""
ffn/backtest.py
---------------
Compare four ways of setting stop-loss / take-profit on the SAME trades, over the
held-out test period (the model never saw it):

  1. Fixed %            the fallback levels in agents/risk_agent.py
                        (BUY: stop -2%, target +4%; SELL: mirrored)
  2. Support/resistance the existing compute_risk(), with trend lines fitted the
                        way agents/trend_agent.py does it (40 bars, OLS)
  3. Vol (persistence)  volatility-scaled using just the recent 10-day average range
  4. Vol (FFN)          volatility-scaled using the FFN forecast (Step 3)

Exit rule: leave at the first stop or target hit within the next `horizon` days
(default 3), otherwise at the close of the last day. If a day touches both levels
we assume the STOP was hit first (the pessimistic choice). If a day opens beyond
a level, the exit happens at the open (gap fill).

Entry directions come from rules that need no LLM, so the exits are compared on
identical trades:
  * "trend":  BUY if the 40-bar trend slope is positive, else SELL
  * "random": a coin flip (seeded). Direction has no edge here, so this checks
              that nothing in the results depends on a lucky direction rule.

No fees, taxes or slippage are included except gap fills.

Run from the repo root (needs ffn/artifacts/vol_model.pt from Step 3):
    python -m ffn.backtest
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from ffn.dataset import DEFAULT_TICKERS
from ffn.features import load_stock
from ffn.model import FFN
from ffn.risk_vol import compute_risk_vol
from ffn.volatility import MODEL_PATH, build_vol_dataset, build_vol_features

sys.path.append("agents")
from risk_agent import compute_risk  # noqa: E402  (the existing S/R logic)

TREND_BARS = 40
METHODS = ["Fixed %", "Support/resistance", "Vol (persistence)", "Vol (FFN)"]


# --------------------------------------------------------------------------- #
# Trade simulation
# --------------------------------------------------------------------------- #
def simulate_trade(direction, entry, stop, target, opens, highs, lows, final_close):
    """Return (percentage return of the trade, outcome) for one trade."""
    buy = direction == "BUY"
    for o, h, l in zip(opens, highs, lows):
        if buy:
            if o <= stop:
                return (o - entry) / entry, "stop"
            if o >= target:
                return (o - entry) / entry, "target"
            if l <= stop:                      # stop first when both are touched
                return (stop - entry) / entry, "stop"
            if h >= target:
                return (target - entry) / entry, "target"
        else:
            if o >= stop:
                return (entry - o) / entry, "stop"
            if o <= target:
                return (entry - o) / entry, "target"
            if h >= stop:
                return (entry - stop) / entry, "stop"
            if l <= target:
                return (entry - target) / entry, "target"
    ret = (final_close - entry) / entry
    return (ret if buy else -ret), "time"


def trend_levels(df, i):
    """Support, resistance and slope from the last TREND_BARS bars up to row i."""
    w = df.iloc[i - TREND_BARS + 1: i + 1]
    x = np.arange(len(w))
    mr, br = np.polyfit(x, w["High"].values, 1)
    ms, bs = np.polyfit(x, w["Low"].values, 1)
    last = len(w) - 1
    support, resistance = float(ms * last + bs), float(mr * last + br)
    # same fallback as agents/trend_agent.py: keep support below and resistance above the price
    price = float(w["Close"].values[-1])
    if support >= price:
        support = float(min(w["Low"].values[-20:].min(), price * 0.98))
    if resistance <= price:
        resistance = float(max(w["High"].values[-20:].max(), price * 1.02))
    return support, resistance, (mr + ms) / 2


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def run_backtest(data_dir="data", horizon=3, model_path=MODEL_PATH):
    ckpt = torch.load(model_path, weights_only=False)
    model = FFN(ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = build_vol_dataset(data_dir, horizon)         # only used to find where TEST begins
    test_start = pd.Timestamp(ds["test"]["dates"].min())
    print(f"Backtest period starts {test_start.date()} (held-out test set)")

    rng = np.random.RandomState(0)
    records = []
    for ticker in DEFAULT_TICKERS:
        if not os.path.exists(os.path.join(data_dir, f"{ticker}_daily.csv")):
            continue
        df = load_stock(ticker, data_dir)
        feats = build_vol_features(df).dropna()
        X = np.clip((feats.values.astype(np.float32) - ckpt["mean"]) / ckpt["std"], -5, 5)
        with torch.no_grad():
            z = model(torch.from_numpy(X.astype(np.float32))).numpy()
        exp_ffn = pd.Series(np.exp(z * ckpt["y_std"] + ckpt["y_mean"]), index=feats.index)
        exp_pers = np.exp(feats["log_range_10"])

        for date in feats.index[feats.index >= test_start]:
            i = df.index.get_loc(date)
            if i < TREND_BARS - 1 or i + horizon >= len(df):
                continue
            entry = float(df["Close"].iloc[i])
            fut = df.iloc[i + 1: i + 1 + horizon]
            support, resistance, slope = trend_levels(df, i)
            coin = "BUY" if rng.rand() < 0.5 else "SELL"
            directions = {"trend": "BUY" if slope > 0 else "SELL", "random": coin}

            for rule, direction in directions.items():
                levels = {
                    "Fixed %": ((entry * 0.98, entry * 1.04) if direction == "BUY"
                                else (entry * 1.02, entry * 0.96)),
                }
                r = compute_risk(entry, direction, support, resistance)
                levels["Support/resistance"] = (r["stop_loss"], r["take_profit"])
                for name, e in (("Vol (persistence)", exp_pers[date]), ("Vol (FFN)", exp_ffn[date])):
                    v = compute_risk_vol(entry, direction, float(e))
                    levels[name] = (v["stop_loss"], v["take_profit"])

                for method, (stop, target) in levels.items():
                    ret, outcome = simulate_trade(
                        direction, entry, stop, target, fut["Open"].values,
                        fut["High"].values, fut["Low"].values, float(fut["Close"].iloc[-1]))
                    records.append({
                        "rule": rule, "method": method, "ticker": ticker, "date": date,
                        "ret": ret, "outcome": outcome,
                        "stop_pct": abs(stop - entry) / entry, "target_pct": abs(target - entry) / entry,
                    })
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def summarize(t: pd.DataFrame) -> dict:
    daily = t.groupby("date")["ret"].mean().sort_index()
    curve = daily.cumsum()
    max_dd = float((curve.cummax() - curve).max())
    return {
        "trades": len(t),
        "stop %": (t["outcome"] == "stop").mean() * 100,
        "target %": (t["outcome"] == "target").mean() * 100,
        "timeout %": (t["outcome"] == "time").mean() * 100,
        "avg stop dist %": t["stop_pct"].mean() * 100,
        "avg ret %": t["ret"].mean() * 100,
        "ret std %": t["ret"].std() * 100,
        "worst trade %": t["ret"].min() * 100,
        "max drawdown (pp)": max_dd * 100,
    }


def report(trades: pd.DataFrame):
    for rule in ("trend", "random"):
        sub = trades[trades["rule"] == rule]
        table = pd.DataFrame({m: summarize(sub[sub["method"] == m]) for m in METHODS})
        print("\n" + "=" * 92)
        print(f"Direction rule: {rule}   ({int(table.loc['trades'].iloc[0])} trades per method, 25 stocks)")
        print("=" * 92)
        print(f"{'':26s}" + "".join(f"{m:>16s}" for m in METHODS))
        for row in table.index[1:]:
            print(f"{row:26s}" + "".join(f"{table.loc[row, m]:16.2f}" for m in METHODS))
    print("\nHow to read this")
    print("  ret std / worst   : size and consistency of outcomes. avg ret is near zero for every method")
    print("                      because direction has no edge; exits cannot create one.")
    print("  See the calibration table below for the real question: do calm and wild stocks get")
    print("  stopped out equally often?")
    print("  Not included: fees, taxes, slippage (other than gap fills).")


def calibration_report(trades: pd.DataFrame, data_dir="data"):
    """
    Split the 25 stocks into calm / middle / wild thirds and compare stop-hit rates.
    A good volatility-scaled stop should hit about equally often for all three groups
    (small wild-minus-calm gap); a fixed % stop hits wild stocks far more often.
    Two ways of ranking the stocks are shown, because the answer depends on it:
      * intraday range (High-Low)/Close : what the FFN forecasts
      * std of close-to-close returns   : also contains overnight gaps, which a
                                          High-Low forecast cannot see
    Both direction rules are pooled. Each group holds only 8-9 stocks, so gaps of a few
    percentage points between methods are within noise.
    """
    start = trades["date"].min()
    stats = {}
    for tk in trades["ticker"].unique():
        d = load_stock(tk, data_dir).loc[start:]
        stats[tk] = {"intraday range": ((d["High"] - d["Low"]) / d["Close"]).mean(),
                     "return std": d["Close"].pct_change().std()}
    stats = pd.DataFrame(stats).T
    t = trades.assign(stop=trades["outcome"] == "stop")
    print("\n" + "=" * 92)
    print("Calibration: stop-hit % for calm / middle / wild stocks (both direction rules pooled)")
    print("=" * 92)
    for key in ("intraday range", "return std"):
        grp = pd.qcut(stats[key].rank(method="first"), 3, labels=["calm", "middle", "wild"])
        g = (t.assign(group=t["ticker"].map(grp)).groupby(["method", "group"], observed=True)["stop"]
             .mean().unstack()[["calm", "middle", "wild"]] * 100)
        g["wild - calm"] = g["wild"] - g["calm"]
        print(f"\nStocks ranked by {key}:")
        print(f"{'':22s}{'calm':>9s}{'middle':>9s}{'wild':>9s}{'wild-calm':>12s}")
        for m in METHODS:
            r = g.loc[m]
            print(f"{m:22s}{r['calm']:9.1f}{r['middle']:9.1f}{r['wild']:9.1f}{r['wild - calm']:12.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--save-csv", default="", help="optional path to save every simulated trade")
    a = p.parse_args()
    trades = run_backtest(a.data_dir, a.horizon)
    report(trades)
    calibration_report(trades, a.data_dir)
    if a.save_csv:
        trades.to_csv(a.save_csv, index=False)
        print(f"Saved all trades to {a.save_csv}")