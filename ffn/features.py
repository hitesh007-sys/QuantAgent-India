"""
ffn/features.py
---------------
Vectorized feature engineering for the QuantAgent-India feed-forward network.

The existing tools/compute_indicators.py returns only the LAST value of each
indicator (it ends in .iloc[-1]), so it cannot build a training set. This
module computes the same indicators, with the same `ta` settings, for EVERY
row. Every feature at row t uses only data up to and including day t.

Features are scale-free (ratios / percentages / bounded oscillators) so that
all 25 stocks can be pooled into one training set.
"""

import os

import pandas as pd
import ta

FEATURE_NAMES = [
    "RSI",            # RSI(14), 0-100
    "MACD_norm",      # MACD line / close
    "MACD_sig_norm",  # MACD signal / close
    "MACD_hist_norm", # MACD histogram / close
    "ROC",            # rate of change, 12 days, in %
    "Stoch_K",        # stochastic %K, 0-100
    "Stoch_D",        # stochastic %D, 0-100
    "Williams_R",     # Williams %R, -100..0
    "ret_1",          # 1-day return
    "ret_5",          # 5-day return
    "vol_10",         # std of daily returns over 10 days
    "sma20_ratio",    # close / SMA20 - 1
    "vol_ratio",      # volume / 20-day average volume
]


def load_stock(ticker: str, data_dir: str = "data") -> pd.DataFrame:
    """Load data/<TICKER>_daily.csv (yfinance format, with extra header rows)."""
    path = os.path.join(data_dir, f"{ticker}_daily.csv")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "Date"})
    # The 'Ticker' / 'Date' header rows fail date parsing and are dropped here.
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    return df[~df.index.duplicated(keep="last")]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame (same index as df) with one column per FEATURE_NAMES."""
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    out = pd.DataFrame(index=df.index)

    # Same indicator settings as tools/compute_indicators.py
    out["RSI"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    macd = ta.trend.MACD(close)
    out["MACD_norm"] = macd.macd() / close
    out["MACD_sig_norm"] = macd.macd_signal() / close
    out["MACD_hist_norm"] = macd.macd_diff() / close

    out["ROC"] = ta.momentum.ROCIndicator(close, window=12).roc()

    stoch = ta.momentum.StochasticOscillator(high, low, close)
    out["Stoch_K"] = stoch.stoch()
    out["Stoch_D"] = stoch.stoch_signal()

    out["Williams_R"] = ta.momentum.WilliamsRIndicator(high, low, close).williams_r()

    # Extra context features
    ret = close.pct_change()
    out["ret_1"] = ret
    out["ret_5"] = close.pct_change(5)
    out["vol_10"] = ret.rolling(10).std()
    out["sma20_ratio"] = close / close.rolling(20).mean() - 1
    out["vol_ratio"] = vol / vol.rolling(20).mean()

    return out[FEATURE_NAMES]


def make_labels(df: pd.DataFrame, horizon: int = 3) -> pd.Series:
    """
    1 if the close `horizon` trading days ahead is above today's close, else 0.
    BUY / SELL only (no HOLD), matching the Decision Agent. The last `horizon`
    rows have no future price and are NaN.
    """
    close = df["Close"]
    future_ret = close.shift(-horizon) / close - 1
    label = (future_ret > 0).astype(float)
    label[future_ret.isna()] = float("nan")
    return label.rename("label")