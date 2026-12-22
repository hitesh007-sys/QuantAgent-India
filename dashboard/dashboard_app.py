import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import ta
import yfinance as yf
import requests

from agents.decision_agent import run_decision_agent

st.set_page_config(page_title="QuantAgent India", page_icon="📈", layout="wide")

# =====================
# 🎨 DARK UI
# =====================
st.markdown("""
<style>
body { background-color: #0e1117; color: white; }

.card {
    background-color: #161b22;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 12px;
}
/* explicit colours so the cards stay readable in both light and dark browser themes */
.card h4, .card h2 { color: #ffffff; }
.card .sub { color: #9ca3af; margin: 0; font-size: 14px; }

.buy-box {
    background: linear-gradient(135deg, #16a34a, #22c55e);
    padding: 25px;
    border-radius: 12px;
    text-align: center;
}

.sell-box {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    padding: 25px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# =====================
# HEADER
# =====================
st.markdown("""
<h1>📈 QuantAgent India</h1>
<p style='color: #9ca3af; font-size: 18px;'>
ML Stock Analysis<br>
Submitted by Group-13
</p>
""", unsafe_allow_html=True)

# =====================
# TELEGRAM
# =====================
def send_telegram_alert(message):
    # Credentials come from Streamlit secrets (never from the source code).
    # Alerts stay off unless both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set.
    try:
        BOT_TOKEN = st.secrets["TELEGRAM_BOT_TOKEN"]
        CHAT_ID = st.secrets["TELEGRAM_CHAT_ID"]

        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

        requests.post(url, data={"chat_id": CHAT_ID, "text": message}, timeout=3)
    except Exception:
        pass

# =====================
# LOAD DATA (FIXED)
# =====================
def load_stock_data(ticker, timeframe):
    try:
        interval = "1d" if timeframe == "Daily" else "1wk"

        # Try yfinance first
        df = yf.download(f"{ticker}.NS", period="3mo", interval=interval, progress=False)

        if df is not None and not df.empty:
            df = df[['Open','High','Low','Close','Volume']]
            df.dropna(inplace=True)
            return df

    except:
        pass

    # =====================
    # 🔥 CSV FALLBACK FIXED
    # =====================
    try:
        file_path = f"data/{ticker}_daily.csv"

        df = pd.read_csv(file_path)

        # ❌ REMOVE BAD ROWS
        df = df[~df.iloc[:, 0].isin(["Price", "Ticker", "Date"])]

        # ✅ RENAME COLUMNS PROPERLY
        df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

        # ✅ FIX DATE
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        # ✅ CONVERT NUMBERS
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df.dropna(inplace=True)
        df.set_index("Date", inplace=True)

        # ✅ WEEKLY SUPPORT
        if timeframe == "Weekly":
            df = df.resample('W').agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            }).dropna()

        return df

    except Exception as e:
        st.error(f"CSV error: {e}")
        return pd.DataFrame()

# =====================
# CHART
# =====================
def build_chart(df, levels=None):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close']
    ))

    # Trade levels from the last analysis: entry, stop-loss and take-profit
    if levels:
        for name, key, color in (("Take profit", "take_profit", "#22c55e"),
                                 ("Entry", "entry_price", "#9ca3af"),
                                 ("Stop loss", "stop_loss", "#ef4444")):
            if levels.get(key):
                fig.add_hline(y=levels[key], line_dash="dash", line_color=color,
                              annotation_text=f"{name} ₹{levels[key]:,.2f}",
                              annotation_position="top left")

        # Zoom to the last ~60 bars so the levels are visible, not squashed
        recent = df.tail(60)
        lo = min(recent['Low'].min(), levels.get("stop_loss") or 1e12, levels.get("take_profit") or 1e12)
        hi = max(recent['High'].max(), levels.get("stop_loss") or 0, levels.get("take_profit") or 0)
        fig.update_yaxes(range=[lo * 0.98, hi * 1.02])
        fig.update_xaxes(range=[recent.index[0], recent.index[-1]])

    fig.update_layout(template="plotly_dark", height=500)

    return fig

# =====================
# RSI
# =====================
def build_rsi_chart(df):
    try:
        rsi = ta.momentum.RSIIndicator(df['Close'], 14).rsi()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=rsi))

        fig.add_hline(y=70)
        fig.add_hline(y=30)

        fig.update_layout(template="plotly_dark", height=250)

        return fig
    except:
        return go.Figure()

# =====================
# INPUTS
# =====================
STOCKS = [
    "RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK",
    "HINDUNILVR","SBIN","BHARTIARTL","WIPRO","LT",
    "ADANIENT","KOTAKBANK","AXISBANK","HCLTECH","ITC",
    "SUNPHARMA","MARUTI","BAJFINANCE","TECHM","TITAN",
    "ULTRACEMCO","NESTLEIND","POWERGRID","ONGC","NTPC"
]

with st.sidebar:
    st.header("Settings")
    risk_choice = st.radio(
        "Stop-loss / take-profit method",
        ["Support / Resistance", "Volatility-scaled (FFN)"],
        help="Support / Resistance: levels from the trend lines (original method). "
             "Volatility-scaled: stop = 1.5x and target = 2.5x the neural network's "
             "forecast of the stock's average daily range over the next 3 days."
    )
    st.caption("The neural network forecasts how much the stock will move, "
               "not which direction. Direction is still decided by the agents.")

risk_method = "volatility" if risk_choice.startswith("Volatility") else "support_resistance"

col1, col2 = st.columns(2)

selected_stock = col1.selectbox("Select Stock", STOCKS)
timeframe = col2.selectbox("Timeframe", ["Daily", "Weekly"])

st.markdown("---")

# =====================
# RUN
# =====================
if st.button("▶ Run Analysis"):

    st.write("⏳ Running analysis...")

    try:
        result = run_decision_agent(selected_stock, risk_method=risk_method)
    except:
        st.warning("Agent failed, using fallback")
        result = {
            "decision": "BUY",
            "confidence": "Medium",
            "risk_level": "Medium",
            "risk_reward_ratio": "1:1",
            "entry_price": 1000,
            "reasoning": "Fallback"
        }

    # =====================
    # DECISION
    # =====================
    if result["decision"] == "BUY":
        st.markdown(f"<div class='buy-box'>BUY 📈<br>{result['confidence']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='sell-box'>SELL 📉<br>{result['confidence']}</div>", unsafe_allow_html=True)

    # =====================
    # CARDS
    # =====================
    col1, col2, col3 = st.columns(3)

    col1.markdown(f"<div class='card'><h4>Risk</h4><h2>{result['risk_level']}</h2></div>", unsafe_allow_html=True)
    col2.markdown(f"<div class='card'><h4>RR</h4><h2>{result['risk_reward_ratio']}</h2></div>", unsafe_allow_html=True)
    col3.markdown(f"<div class='card'><h4>Entry</h4><h2>₹{result['entry_price']}</h2></div>", unsafe_allow_html=True)

    # Second row: the trade levels (new), with distance from entry
    entry = result.get("entry_price")
    stop, target = result.get("stop_loss"), result.get("take_profit")

    def pct_from_entry(level):
        if not (entry and level):
            return ""
        return f"{(level - entry) / entry * 100:+.1f}% from entry"

    if stop and target:
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"<div class='card'><h4>Stop Loss</h4><h2>₹{stop:,.2f}</h2>"
                    f"<p class='sub'>{pct_from_entry(stop)}</p></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='card'><h4>Take Profit</h4><h2>₹{target:,.2f}</h2>"
                    f"<p class='sub'>{pct_from_entry(target)}</p></div>", unsafe_allow_html=True)
        if result.get("risk_method") == "volatility" and result.get("expected_range_pct"):
            c3.markdown(f"<div class='card'><h4>Expected Daily Range</h4>"
                        f"<h2>{result['expected_range_pct']}%</h2>"
                        f"<p class='sub'>neural-network forecast, next 3 days</p></div>",
                        unsafe_allow_html=True)
        else:
            c3.markdown(f"<div class='card'><h4>Support / Resistance</h4>"
                        f"<h2 style='font-size:1.5rem; white-space:nowrap;'>"
                        f"₹{result.get('support', 0):,.0f} – ₹{result.get('resistance', 0):,.0f}</h2>"
                        f"<p class='sub'>from the trend lines</p></div>", unsafe_allow_html=True)

    # Remember the levels so the price chart below can draw them
    st.session_state["levels"] = {"ticker": selected_stock, "entry_price": entry,
                                  "stop_loss": stop, "take_profit": target}

    # =====================
    # REASONING
    # =====================
    st.markdown("## 🧠 AI Reasoning")
    st.write(result["reasoning"])

    # =====================
    # CHARTS (FORCED SHOW)
    # =====================
    st.markdown("## 📈 Market Analysis")

    df = load_stock_data(selected_stock, timeframe)

# 🔥 FORCE CHART DISPLAY
df = load_stock_data(selected_stock, timeframe)

if df is None or df.empty:
    st.error("⚠️ No market data available (yfinance issue)")
else:
    try:
        st.markdown("## 📈 Price Chart")
        levels = st.session_state.get("levels")
        if not (levels and levels.get("ticker") == selected_stock):
            levels = None
        st.plotly_chart(build_chart(df, levels), use_container_width=True)

        st.markdown("## 📉 RSI Indicator")
        st.plotly_chart(build_rsi_chart(df), use_container_width=True)

    except Exception as e:
        st.error(f"Chart error: {e}")