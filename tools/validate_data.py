"""
tools/validate_data.py
Check that every data/<TICKER>_daily.csv is usable before it is committed.

    python tools/validate_data.py                  # fails if the newest bar is older than 10 days
    python tools/validate_data.py --max-age-days 9999   # only check the file format
"""
import argparse
import os
import sys
from datetime import datetime

import pandas as pd

TICKERS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "HINDUNILVR", "SBIN",
    "BHARTIARTL", "WIPRO", "LT", "ADANIENT", "KOTAKBANK", "AXISBANK", "HCLTECH",
    "ITC", "SUNPHARMA", "MARUTI", "BAJFINANCE", "TECHM", "TITAN", "ULTRACEMCO",
    "NESTLEIND", "POWERGRID", "ONGC", "NTPC",
]


def check(ticker, data_dir, max_age_days):
    path = os.path.join(data_dir, f"{ticker}_daily.csv")
    if not os.path.exists(path):
        return f"{ticker}: file missing"
    df = pd.read_csv(path)
    df = df[~df.iloc[:, 0].isin(["Price", "Ticker", "Date"])]
    if df.shape[1] != 6:
        return f"{ticker}: expected 6 columns, found {df.shape[1]}"
    df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["Close", "High", "Low", "Open", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    if len(df) < 200:
        return f"{ticker}: only {len(df)} usable rows"
    if (df[["Close", "High", "Low", "Open"]] <= 0).any().any():
        return f"{ticker}: non-positive prices"
    if (df["High"] < df["Low"]).any():
        return f"{ticker}: High below Low"
    age = (datetime.now() - df["Date"].max()).days
    if age > max_age_days:
        return f"{ticker}: newest bar is {age} days old (limit {max_age_days})"
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--max-age-days", type=int, default=10)
    a = p.parse_args()
    problems = [m for t in TICKERS if (m := check(t, a.data_dir, a.max_age_days))]
    if problems:
        print("DATA CHECK FAILED")
        for m in problems:
            print("  -", m)
        sys.exit(1)
    print(f"Data check passed: all {len(TICKERS)} files are valid.")