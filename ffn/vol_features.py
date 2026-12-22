"""
ffn/vol_features.py
-------------------
Features for the volatility forecaster. Pure pandas / ta / numpy, deliberately with NO
torch import, so the deployed dashboard can compute them without installing PyTorch.
(Moved here unchanged from ffn/volatility.py, which re-exports every name.)
"""

import numpy as np
import pandas as pd

from ffn.features import FEATURE_NAMES, build_features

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
