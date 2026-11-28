"""
ffn/dataset.py
--------------
Builds the pooled training set for the QuantAgent-India feed-forward network.

Leakage protections:
  * Split is by DATE across all stocks (not per-stock rows), so the model never
    trains on a day that is later than any day it is tested on.
  * An embargo of `horizon` trading days is dropped at each split boundary,
    because a label at day t looks `horizon` days into the future.
  * Normalization statistics (mean/std) come from the TRAIN set only.

Usage (from the repo root):
    python -m ffn.dataset
"""

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ffn.features import FEATURE_NAMES, build_features, load_stock, make_labels

DEFAULT_TICKERS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "WIPRO", "LT",
    "ADANIENT", "KOTAKBANK", "AXISBANK", "HCLTECH", "ITC",
    "SUNPHARMA", "MARUTI", "BAJFINANCE", "TECHM", "TITAN",
    "ULTRACEMCO", "NESTLEIND", "POWERGRID", "ONGC", "NTPC",
]


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    tickers: np.ndarray


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    feature_names: list
    mean: np.ndarray
    std: np.ndarray
    horizon: int
    meta: dict = field(default_factory=dict)


def build_pooled_frame(data_dir="data", tickers=None, horizon=3) -> pd.DataFrame:
    """One row per (date, ticker): features + label. Rows with NaN are dropped."""
    frames = []
    for t in tickers or DEFAULT_TICKERS:
        path = os.path.join(data_dir, f"{t}_daily.csv")
        if not os.path.exists(path):
            print(f"  skipping {t}: {path} not found")
            continue
        df = load_stock(t, data_dir)
        part = build_features(df)
        part["label"] = make_labels(df, horizon)
        part["ticker"] = t
        frames.append(part.dropna())
    if not frames:
        raise FileNotFoundError(f"No stock CSVs found in {data_dir!r}")
    pooled = pd.concat(frames)
    pooled.index.name = "Date"
    return pooled.sort_index()


def _slice(pooled, dates):
    sub = pooled[pooled.index.isin(dates)]
    return sub[FEATURE_NAMES].values.astype(np.float32), \
           sub["label"].values.astype(np.float32), \
           sub.index.values, sub["ticker"].values


def date_splits(pooled, horizon=3, train_frac=0.6, val_frac=0.2):
    """Chronological train/val/test date sets with an embargo at each boundary."""
    dates = np.sort(pooled.index.unique().values)
    n = len(dates)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train = dates[: i_train - horizon]                 # embargo before val
    val = dates[i_train: i_val - horizon]              # embargo before test
    test = dates[i_val:]
    return train, val, test


def build_dataset(data_dir="data", tickers=None, horizon=3,
                  train_frac=0.6, val_frac=0.2) -> Dataset:
    pooled = build_pooled_frame(data_dir, tickers, horizon)
    tr_d, va_d, te_d = date_splits(pooled, horizon, train_frac, val_frac)

    raw = {name: _slice(pooled, d) for name, d in
           [("train", tr_d), ("val", va_d), ("test", te_d)]}

    # Train-only normalization
    mean = raw["train"][0].mean(axis=0)
    std = raw["train"][0].std(axis=0) + 1e-8

    def finish(r):
        X = np.clip((r[0] - mean) / std, -5.0, 5.0).astype(np.float32)
        return Split(X, r[1], r[2], r[3])

    return Dataset(
        train=finish(raw["train"]), val=finish(raw["val"]), test=finish(raw["test"]),
        feature_names=list(FEATURE_NAMES), mean=mean, std=std, horizon=horizon,
        meta={"n_tickers": pooled["ticker"].nunique()},
    )


def expanding_window_folds(pooled, horizon=3, n_folds=4, min_train_frac=0.4):
    """
    Walk-forward folds: train on everything up to a cutoff, test on the next
    block, then move the cutoff forward. Yields (train_dates, test_dates).
    """
    dates = np.sort(pooled.index.unique().values)
    n = len(dates)
    start = int(n * min_train_frac)
    block = (n - start) // n_folds
    for k in range(n_folds):
        cut = start + k * block
        end = n if k == n_folds - 1 else cut + block
        yield dates[: cut - horizon], dates[cut:end]


def describe(ds: Dataset) -> None:
    print(f"Pooled stocks: {ds.meta['n_tickers']} | horizon: {ds.horizon} days | "
          f"features: {len(ds.feature_names)}")
    for name in ("train", "val", "test"):
        s = getattr(ds, name)
        d0, d1 = pd.Timestamp(s.dates.min()).date(), pd.Timestamp(s.dates.max()).date()
        up = s.y.mean()
        majority = max(up, 1 - up)
        print(f"  {name:5s}: {len(s.y):6d} rows  {d0} -> {d1}  "
              f"up-rate {up:.3f}  majority-class accuracy {majority:.3f}")


if __name__ == "__main__":
    describe(build_dataset())