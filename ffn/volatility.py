"""
ffn/volatility.py
-----------------
Step 3: use the feed-forward network to predict VOLATILITY instead of direction.

Direction turned out to be unpredictable from these indicators (Step 2). Volatility
is different: big-move days cluster, so recent ranges say a lot about the next few
days. A good volatility forecast is directly useful for the Risk Agent (stop-loss
and take-profit distances).

Target (what the model predicts)
    average daily range over the NEXT `horizon` trading days, where
    daily range = (High - Low) / Close.   The model predicts its natural log.

Leakage protections are the same as Steps 1-2: split by date across all stocks,
`horizon`-day embargo at each boundary, normalization from the train set only.

Run from the repo root:
    python -m ffn.volatility
"""

import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from ffn.dataset import DEFAULT_TICKERS, date_splits
from ffn.features import FEATURE_NAMES, build_features, load_stock
from ffn.model import FFN

EPS = 1e-6
EXTRA_FEATURES = [
    "log_range_1",      # log of today's (High-Low)/Close
    "log_range_5",      # log of the 5-day average daily range
    "log_range_10",     # log of the 10-day average daily range
    "log_range_20",     # log of the 20-day average daily range
    "log_vol_20",       # log of the std of daily returns over 20 days
    "range_5_over_20",  # short-term vs longer-term range (is volatility rising?)
]
VOL_FEATURES = FEATURE_NAMES + EXTRA_FEATURES
MODEL_PATH = "ffn/artifacts/vol_model.pt"


# --------------------------------------------------------------------------- #
# Features and target
# --------------------------------------------------------------------------- #
def daily_range(df: pd.DataFrame) -> pd.Series:
    return (df["High"] - df["Low"]) / df["Close"]


def build_vol_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step-1 features plus volatility-specific ones. Row t uses data up to day t only."""
    out = build_features(df)
    rng = daily_range(df).clip(lower=EPS)
    r5, r10, r20 = (rng.rolling(w).mean() for w in (5, 10, 20))
    ret = df["Close"].pct_change()
    out["log_range_1"] = np.log(rng)
    out["log_range_5"] = np.log(r5)
    out["log_range_10"] = np.log(r10)
    out["log_range_20"] = np.log(r20)
    out["log_vol_20"] = np.log(ret.rolling(20).std().clip(lower=EPS))
    out["range_5_over_20"] = r5 / r20
    return out[VOL_FEATURES].replace([np.inf, -np.inf], np.nan)


def make_vol_target(df: pd.DataFrame, horizon: int = 3) -> pd.Series:
    """log of the average daily range over days t+1 ... t+horizon (NaN at the end)."""
    rng = daily_range(df)
    future = sum(rng.shift(-k) for k in range(1, horizon + 1)) / horizon
    return np.log(future.clip(lower=EPS)).rename("target")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def build_vol_dataset(data_dir="data", horizon=3, tickers=None):
    frames = []
    for t in tickers or DEFAULT_TICKERS:
        path = os.path.join(data_dir, f"{t}_daily.csv")
        if not os.path.exists(path):
            print(f"  skipping {t}: not found")
            continue
        df = load_stock(t, data_dir)
        part = build_vol_features(df)
        part["target"] = make_vol_target(df, horizon)
        part["ticker"] = t
        frames.append(part.dropna())
    if not frames:
        raise FileNotFoundError(f"No stock CSVs found in {data_dir!r}")
    pooled = pd.concat(frames).sort_index()

    tr_d, va_d, te_d = date_splits(pooled, horizon)

    def take(dates):
        sub = pooled[pooled.index.isin(dates)]
        return sub[VOL_FEATURES].values.astype(np.float32), sub["target"].values.astype(np.float32), sub.index.values

    raw = {k: take(d) for k, d in [("train", tr_d), ("val", va_d), ("test", te_d)]}
    mean = raw["train"][0].mean(axis=0)
    std = raw["train"][0].std(axis=0) + 1e-8
    y_mean, y_std = float(raw["train"][1].mean()), float(raw["train"][1].std())

    ds = {"horizon": horizon, "mean": mean, "std": std, "y_mean": y_mean, "y_std": y_std}
    for k, (X, y, dates) in raw.items():
        ds[k] = {"X": np.clip((X - mean) / std, -5, 5).astype(np.float32),
                 "y": y, "dates": dates}
    return ds


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def evaluate(y, pred, y_train_mean):
    """R2 is measured against 'always predict the train average', so 0 means no skill."""
    sse = float(((y - pred) ** 2).sum())
    sse_base = float(((y - y_train_mean) ** 2).sum())
    r2 = 1 - sse / sse_base
    corr = float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 0 else float("nan")
    mae = float(np.abs(y - pred).mean())
    return r2, corr, mae


# --------------------------------------------------------------------------- #
# FFN regressor
# --------------------------------------------------------------------------- #
def train_ffn_regressor(ds, seed=0, epochs=300, patience=20, lr=1e-3,
                        weight_decay=1e-3, batch_size=256, dropout=0.2):
    """MSE on the standardized target; early stopping on VALIDATION loss only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FFN(len(VOL_FEATURES), dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    def z(y):
        return torch.from_numpy(((y - ds["y_mean"]) / ds["y_std"]).astype(np.float32))

    Xtr, ytr = torch.from_numpy(ds["train"]["X"]), z(ds["train"]["y"])
    Xva, yva = torch.from_numpy(ds["val"]["X"]), z(ds["val"]["y"])

    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva), yva).item()
        if vloss < best - 1e-5:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, epoch + 1, best


@torch.no_grad()
def ffn_predict_log(model, ds, X):
    model.eval()
    return model(torch.from_numpy(X)).numpy() * ds["y_std"] + ds["y_mean"]


def save_vol_model(model, ds, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_features": len(VOL_FEATURES),
                "feature_names": VOL_FEATURES, "mean": ds["mean"], "std": ds["std"],
                "y_mean": ds["y_mean"], "y_std": ds["y_std"], "horizon": ds["horizon"]}, path)


def predict_next_volatility(df: pd.DataFrame, model_path: str = MODEL_PATH) -> float:
    """
    For the Risk Agent (Step 4). Takes a stock DataFrame (Open/High/Low/Close/Volume,
    as returned by load_stock) and returns the expected AVERAGE DAILY RANGE over the
    next `horizon` days as a fraction of price (0.02 means 2%).
    """
    ckpt = torch.load(model_path, weights_only=False)
    feats = build_vol_features(df).dropna()
    x = (feats.iloc[[-1]].values.astype(np.float32) - ckpt["mean"]) / ckpt["std"]
    x = np.clip(x, -5, 5).astype(np.float32)
    model = FFN(ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        z = model(torch.from_numpy(x)).item()
    return float(np.exp(z * ckpt["y_std"] + ckpt["y_mean"]))


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def main(data_dir="data", horizon=3, n_seeds=5, save=True):
    ds = build_vol_dataset(data_dir, horizon)
    for k in ("train", "val", "test"):
        d = ds[k]
        print(f"  {k:5s}: {len(d['y']):6d} rows  {pd.Timestamp(d['dates'].min()).date()} -> "
              f"{pd.Timestamp(d['dates'].max()).date()}  mean avg-range "
              f"{np.exp(d['y']).mean() * 100:.2f}%")

    ytr, yva, yte = ds["train"]["y"], ds["val"]["y"], ds["test"]["y"]
    ym = float(ytr.mean())
    i10 = VOL_FEATURES.index("log_range_10")
    rows = []

    def add(name, pva, pte):
        rows.append((name, *evaluate(yva, pva, ym), *evaluate(yte, pte, ym)))

    add("Train average (no skill)", np.full_like(yva, ym), np.full_like(yte, ym))

    persist = LinearRegression().fit(ds["train"]["X"][:, [i10]], ytr)
    add("Persistence (10-day range)", persist.predict(ds["val"]["X"][:, [i10]]),
        persist.predict(ds["test"]["X"][:, [i10]]))

    lin = LinearRegression().fit(ds["train"]["X"], ytr)
    add("Linear regression", lin.predict(ds["val"]["X"]), lin.predict(ds["test"]["X"]))

    xgb = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                       verbosity=0, random_state=0).fit(ds["train"]["X"], ytr)
    add("XGBoost", xgb.predict(ds["val"]["X"]), xgb.predict(ds["test"]["X"]))

    models, vlosses, te_r2 = [], [], []
    pva_all, pte_all = [], []
    for seed in range(n_seeds):
        m, n_ep, vloss = train_ffn_regressor(ds, seed=seed)
        pva, pte = ffn_predict_log(m, ds, ds["val"]["X"]), ffn_predict_log(m, ds, ds["test"]["X"])
        r2_te = evaluate(yte, pte, ym)[0]
        print(f"  FFN seed {seed}: {n_ep:3d} epochs | val R2 {evaluate(yva, pva, ym)[0]:.3f} "
              f"| test R2 {r2_te:.3f}")
        models.append(m); vlosses.append(vloss); te_r2.append(r2_te)
        pva_all.append(pva); pte_all.append(pte)
    add(f"FFN (average of {n_seeds} seeds)", np.mean(pva_all, 0), np.mean(pte_all, 0))

    print("\n" + "=" * 84)
    print(f"{'Model':30s} {'Val R2':>8s} {'Val corr':>9s} {'Val MAE':>8s} "
          f"{'Test R2':>8s} {'Test corr':>10s} {'Test MAE':>9s}")
    print("-" * 84)
    for name, vr, vc, vm, tr, tc, tm in rows:
        print(f"{name:30s} {vr:8.3f} {vc:9.3f} {vm:8.3f} {tr:8.3f} {tc:10.3f} {tm:9.3f}")
    print("=" * 84)
    best_mae = min(r[6] for r in rows)
    print(f"R2 is measured against the train average (0 = no skill, 1 = perfect). "
          f"MAE is in log units:\nMAE {best_mae:.2f} means the forecast is typically off by "
          f"a factor of about x{np.exp(best_mae):.2f}.")
    print(f"FFN test R2 std across seeds: {np.std(te_r2):.3f}")

    if save:
        best = int(np.argmin(vlosses))  # chosen on VALIDATION loss, never on test
        save_vol_model(models[best], ds)
        print(f"Saved seed-{best} model (lowest validation loss) to {MODEL_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--no-save", action="store_true")
    a = p.parse_args()
    main(a.data_dir, a.horizon, a.seeds, save=not a.no_save)