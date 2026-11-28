"""
ffn/risk_vol.py
---------------
Step 4: volatility-scaled stop-loss / take-profit.

Drop-in alternative to agents/risk_agent.compute_risk(). It returns a dictionary
with the same keys, so the Decision Agent and the dashboard can use either one.
The existing compute_risk() is NOT modified.

How it works
    expected_range = the FFN's forecast of the average daily range (High-Low)/Close
                     over the next 3 days, as a fraction of price (0.02 = 2%)
    stop distance   = k_stop   * expected_range * entry
    target distance = k_target * expected_range * entry
So a calm stock gets tight levels and a wild stock gets wide ones, instead of the
same fixed percentage for everything.
"""

from typing import Optional

import pandas as pd

from ffn.volatility import predict_next_volatility

K_STOP = 1.5     # stop distance, in units of expected daily range
K_TARGET = 2.5   # target distance, in units of expected daily range


def risk_level_from_range(expected_range: float) -> str:
    """Rough label for the dashboard. The thresholds are a judgement call, not fitted."""
    if expected_range < 0.015:
        return "Low"
    if expected_range < 0.025:
        return "Medium"
    return "High"


def compute_risk_vol(entry_price: float, direction: str, expected_range: float,
                     k_stop: float = K_STOP, k_target: float = K_TARGET) -> dict:
    stop_dist = k_stop * expected_range * entry_price
    target_dist = k_target * expected_range * entry_price

    if direction == "BUY":
        stop_loss, take_profit = entry_price - stop_dist, entry_price + target_dist
    else:  # SELL
        stop_loss, take_profit = entry_price + stop_dist, entry_price - target_dist

    stop_loss, take_profit = round(stop_loss, 2), round(take_profit, 2)
    risk, reward = abs(entry_price - stop_loss), abs(take_profit - entry_price)
    rr = round(reward / risk, 2) if risk > 0 else 1.0

    return {
        "direction": direction,
        "entry": round(entry_price, 2),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr_ratio": f"1:{rr}",
        "risk_level": risk_level_from_range(expected_range),
        "potential_profit": round(reward, 2),
        "potential_loss": round(risk, 2),
        "expected_range_pct": round(expected_range * 100, 2),
    }


def compute_risk_for_stock(df: pd.DataFrame, direction: str,
                           model_path: Optional[str] = None) -> dict:
    """Convenience: forecast the volatility from a stock DataFrame, then size the trade."""
    kwargs = {"model_path": model_path} if model_path else {}
    expected = predict_next_volatility(df, **kwargs)
    return compute_risk_vol(float(df["Close"].iloc[-1]), direction, expected)