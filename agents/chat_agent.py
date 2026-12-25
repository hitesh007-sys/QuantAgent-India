"""
agents/chat_agent.py
--------------------
Chat helpers for the "Ask AI" tab: find which stock a message is about, run the
decision agent, and format the answer as a short chat message.
"""
import os
import re

# keyword (lower case) -> ticker
STOCK_MAP = {
    "reliance": "RELIANCE",
    "tcs": "TCS",
    "infosys": "INFY", "infy": "INFY",
    "hdfc": "HDFCBANK", "hdfcbank": "HDFCBANK", "hdfc bank": "HDFCBANK",
    "icici": "ICICIBANK", "icicibank": "ICICIBANK", "icici bank": "ICICIBANK",
    "hindustan": "HINDUNILVR", "hul": "HINDUNILVR", "hindunilvr": "HINDUNILVR",
    "sbi": "SBIN", "sbin": "SBIN",
    "bharti": "BHARTIARTL", "airtel": "BHARTIARTL", "bhartiartl": "BHARTIARTL",
    "wipro": "WIPRO",
    "lt": "LT", "larsen": "LT", "l&t": "LT",
    "adani": "ADANIENT", "adanient": "ADANIENT",
    "kotak": "KOTAKBANK", "kotakbank": "KOTAKBANK",
    "axis": "AXISBANK", "axisbank": "AXISBANK",
    "hcl": "HCLTECH", "hcltech": "HCLTECH",
    "itc": "ITC",
    "sunpharma": "SUNPHARMA", "sun pharma": "SUNPHARMA",
    "maruti": "MARUTI",
    "bajaj": "BAJFINANCE", "bajfinance": "BAJFINANCE", "bajaj finance": "BAJFINANCE",
    "techm": "TECHM", "tech mahindra": "TECHM",
    "titan": "TITAN",
    "ultratech": "ULTRACEMCO", "ultracemco": "ULTRACEMCO",
    "nestle": "NESTLEIND", "nestleind": "NESTLEIND",
    "powergrid": "POWERGRID", "power grid": "POWERGRID",
    "ongc": "ONGC",
    "ntpc": "NTPC",
}

_THIS_STOCK = re.compile(r"\b(this|current|it|that)\b")


def _client():
    from groq import Groq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets["GROQ_API_KEY"]
        except Exception:  # noqa: BLE001
            key = None
    return Groq(api_key=key)


def extract_ticker(message, default_ticker=None):
    """Return the ticker a message is about, or None.

    Whole-word matching (so "result" does not match "lt"), then "this stock" falls back to
    the stock currently open in the dashboard, then the LLM is asked as a last resort.
    """
    text = message.lower()
    # longest keywords first so "hdfc bank" wins over "hdfc"
    for kw in sorted(STOCK_MAP, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", text):
            return STOCK_MAP[kw]

    if default_ticker and _THIS_STOCK.search(text):
        return default_ticker

    prompt = (f'The user said: "{message}"\n\nWhich of these Indian stocks are they asking about? '
              f"{', '.join(sorted(set(STOCK_MAP.values())))}\n"
              "Reply with ONLY the ticker, or NONE if no stock is mentioned.")
    try:
        r = _client().chat.completions.create(
            model="openai/gpt-oss-120b", extra_body={"reasoning_effort": "low"},
            messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=1024)
        t = (r.choices[0].message.content or "").strip().upper()
        return t if t in set(STOCK_MAP.values()) else None
    except Exception:  # noqa: BLE001
        return None


def format_chat_response(result):
    """Turn a decision-agent result dict into a short markdown chat message."""
    emoji = "🟢" if result["decision"] == "BUY" else "🔴"
    conf = {"High": "💪", "Medium": "👍"}.get(result["confidence"], "⚠️")
    risk = {"Low": "✅", "Medium": "⚠️"}.get(result["risk_level"], "🚨")

    range_line = ""
    if result.get("risk_method") == "volatility" and result.get("expected_range_pct"):
        range_line = (f"\n- Expected daily range: {result['expected_range_pct']}% "
                      f"(neural-network forecast, next 3 days)")
    method = "neural-network volatility stops" if result.get("risk_method") == "volatility" else "support / resistance stops"

    return f"""
{emoji} **{result['ticker']}: {result['decision']}** &nbsp; {conf} Confidence: {result['confidence']} &nbsp; {risk} Risk: {result['risk_level']}

{result['reasoning']}

| Trade setup ({method}) | |
|---|---|
| Entry | ₹{result['entry_price']} |
| Stop loss | ₹{result['stop_loss']} |
| Take profit | ₹{result['take_profit']} |
| Reward : risk | {result['risk_reward_ratio']} |
| Potential profit / loss | ₹{result['potential_profit']} / ₹{result['potential_loss']} |

- Trend: {result['trend']}
- Support: ₹{result['support']} · Resistance: ₹{result['resistance']}
- RSI: {result['indicators']['RSI']} · MACD: {result['indicators']['MACD']}{range_line}

*Educational only, not financial advice.*
""".strip()


HELP_TEXT = """
I could not tell which stock you mean.

Try one of these:
- "Should I buy Reliance?"
- "Analyse TCS"
- "What about this stock?" (uses the stock open in the dashboard)
""".strip()

WELCOME = """
👋 **Ask me about any of the 25 stocks.**

I run the same four agents as the **Run AI analysis** button and answer in plain English.
Try: *"Should I buy Reliance today?"*, *"Analyse TCS"* or *"What about this stock?"*
""".strip()