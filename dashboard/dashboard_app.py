import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
os.chdir(ROOT)  # the agents read data/<TICKER>_daily.csv relative to the repo root

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ta
from plotly.subplots import make_subplots

st.set_page_config(page_title="QuantAgent India", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

# The AI agents need a Groq key. If it is missing, the rest of the dashboard still works.
try:
    from agents.decision_agent import run_decision_agent
    AGENT_ERROR = None
except Exception as e:  # noqa: BLE001
    run_decision_agent = None
    AGENT_ERROR = str(e)

try:
    from agents.chat_agent import extract_ticker, format_chat_response, HELP_TEXT, WELCOME
except Exception:  # noqa: BLE001
    extract_ticker = None


UP, DOWN, ACCENT, MUTED = "#22c55e", "#ef4444", "#3b82f6", "#8b98b8"

STOCKS = {
    "RELIANCE": "Energy", "TCS": "IT", "INFY": "IT", "HDFCBANK": "Banking",
    "ICICIBANK": "Banking", "HINDUNILVR": "FMCG", "SBIN": "Banking",
    "BHARTIARTL": "Telecom", "WIPRO": "IT", "LT": "Infrastructure",
    "ADANIENT": "Conglomerate", "KOTAKBANK": "Banking", "AXISBANK": "Banking",
    "HCLTECH": "IT", "ITC": "FMCG", "SUNPHARMA": "Pharma", "MARUTI": "Auto",
    "BAJFINANCE": "Financials", "TECHM": "IT", "TITAN": "Consumer",
    "ULTRACEMCO": "Cement", "NESTLEIND": "FMCG", "POWERGRID": "Power",
    "ONGC": "Energy", "NTPC": "Power",
}

# =====================================================================
# STYLE
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #14234a 0%, #0a1020 55%, #070b16 100%); }
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"],
[data-testid="collapsedControl"] { display: none !important; }
.block-container { padding: 0.9rem 1.4rem 2rem 1.4rem; max-width: 100%; }

div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div[data-testid="element-container"]:first-child > div[data-testid="stMarkdown"] .cm) {
    background: rgba(15, 24, 48, 0.78); border: 1px solid #1e2a4a !important;
    border-radius: 14px; box-shadow: 0 6px 24px rgba(0,0,0,.25);
}
.cm { display:none; }
.brand { display:flex; align-items:center; gap:12px; }
.brand .name { font-size: 22px; font-weight: 700; letter-spacing:.3px; color:#fff; line-height:1.1; }
.brand .name span { color: #3b82f6; }
.brand .tag { font-size: 12px; color: #8b98b8; }
.pill { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight:600;
        border:1px solid #26345a; background:#0f1a36; color:#c7d2ee; margin-right:6px; }
.pill.up { color:#22c55e; border-color:#14532d; background:#0b2a1a; }
.pill.down { color:#ef4444; border-color:#7f1d1d; background:#2a0f12; }
.pill.warn { color:#f59e0b; border-color:#78501a; background:#2a1d0b; }
.status { text-align:right; color:#8b98b8; font-size: 13px; padding-top: 6px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }

.tile { background: rgba(15,24,48,.78); border:1px solid #1e2a4a; border-radius:14px;
        padding: 12px 16px; display:flex; justify-content:space-between; align-items:center; min-height:84px; }
.tile .lab { color:#8b98b8; font-size:12px; font-weight:600; letter-spacing:.4px; text-transform:uppercase; }
.tile .val { color:#fff; font-size:22px; font-weight:700; margin-top:2px; }
.tile .sub { font-size:13px; font-weight:600; }

.h { color:#fff; font-size:16px; font-weight:700; margin: 0 0 6px 0; }
.sm { color:#8b98b8; font-size:12px; }
.price { color:#fff; font-size:32px; font-weight:700; line-height:1.1; }
.kv { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #1a2547; font-size:13px; }
.kv span:first-child { color:#8b98b8; } .kv span:last-child { color:#e5ebfa; font-weight:600; }
.verdict { border-radius:12px; padding:14px 16px; text-align:center; color:#fff; font-weight:700; font-size:22px; }
.verdict.buy { background:linear-gradient(135deg,#15803d,#22c55e); }
.verdict.sell { background:linear-gradient(135deg,#b91c1c,#ef4444); }
.verdict small { display:block; font-weight:500; font-size:12px; opacity:.9; }
.lvl { display:flex; justify-content:space-between; padding:8px 12px; border-radius:10px; margin:6px 0;
       font-size:13px; font-weight:600; color:#fff; }
.lvl.tp { background:#0b2a1a; border:1px solid #14532d; } .lvl.en { background:#121c3a; border:1px solid #26345a; }
.lvl.sl { background:#2a0f12; border:1px solid #7f1d1d; }
.agent { background:#0f1a36; border:1px solid #1e2a4a; border-radius:12px; padding:14px; height:100%; }
.agent .t { color:#fff; font-weight:700; font-size:14px; } .agent .r { color:#8b98b8; font-size:11px; margin-bottom:8px; }
.agent p { color:#c7d2ee; font-size:13px; margin:4px 0; }
.mover { display:flex; justify-content:space-between; padding:7px 4px; border-bottom:1px solid #1a2547; font-size:13px; color:#e5ebfa; }
.flow { color:#8b98b8; font-size:12px; text-align:center; margin: 4px 0 10px 0; }

/* radios as pills */
div[role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
div[role="radiogroup"] label { background:#0f1a36; border:1px solid #1e2a4a; border-radius:999px; padding: 2px 12px; }
div[role="radiogroup"] label > div:first-child { display:none; }
div[role="radiogroup"] label p { font-size: 13px; color:#c7d2ee; }
div[role="radiogroup"] label:has(input:checked) { background:#1d4ed8; border-color:#3b82f6; }
div[role="radiogroup"] label:has(input:checked) p { color:#fff; font-weight:600; }
button[kind="primary"] { background: linear-gradient(135deg,#2563eb,#3b82f6); border:0; font-weight:700; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
.hero { font-size: 46px; font-weight: 800; line-height: 1.1; color:#fff; margin: 10px 0 14px 0; letter-spacing:-.5px; }
.hero span { background: linear-gradient(90deg,#3b82f6,#22c55e); -webkit-background-clip:text; background-clip:text; color:transparent; }
.lead { color:#a9b6d3; font-size:16px; line-height:1.6; margin-bottom:18px; max-width:560px; }
.heroCard { background: rgba(15,24,48,.85); border:1px solid #1e2a4a; border-radius:16px; padding:16px 18px; box-shadow:0 10px 40px rgba(37,99,235,.18); }
.stat { background: rgba(15,24,48,.78); border:1px solid #1e2a4a; border-radius:14px; padding:14px 16px; text-align:center; }
.stat .big { color:#fff; font-size:26px; font-weight:800; }
.sec { color:#fff; font-size:24px; font-weight:800; margin: 34px 0 12px 0; }
.feat, .step { background: rgba(15,24,48,.78); border:1px solid #1e2a4a; border-radius:14px; padding:16px; height:100%; min-height:150px; margin-bottom:10px; }
.feat .ico { font-size:24px; } .feat .ft, .step .ft { color:#fff; font-weight:700; font-size:15px; margin:6px 0 4px 0; }
.fx { color:#a9b6d3; font-size:13px; line-height:1.5; }
.step .num { width:28px; height:28px; border-radius:50%; background:#1d4ed8; color:#fff; font-weight:700; display:flex; align-items:center; justify-content:center; }
.mt { width:100%; border-collapse:collapse; font-size:13px; }
.mt th { text-align:left; color:#8b98b8; font-weight:600; font-size:12px; padding:6px 8px; border-bottom:1px solid #26345a; }
.mt td { color:#e5ebfa; padding:7px 8px; border-bottom:1px solid #1a2547; }
.mt tr.hi td { background:#10204a; font-weight:600; }
.foot { text-align:center; color:#8b98b8; font-size:12px; margin-top:26px; line-height:1.7; }
.foot a { color:#60a5fa; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# DATA
# =====================================================================
def _read_csv(ticker):
    df = pd.read_csv(os.path.join(ROOT, "data", f"{ticker}_daily.csv"))
    df = df[~df.iloc[:, 0].isin(["Price", "Ticker", "Date"])]
    df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().set_index("Date").sort_index()


@st.cache_data(show_spinner=False)
def load_all():
    return {t: _read_csv(t) for t in STOCKS}


@st.cache_data(show_spinner=False)
def forecast_all():
    """Neural-network expected daily range (% of price) for every stock."""
    out = {}
    try:
        from ffn.infer import predict_next_volatility
        for t, df in load_all().items():
            out[t] = float(predict_next_volatility(df)) * 100
    except Exception:  # noqa: BLE001
        pass
    return out


DATA = load_all()
FFN = forecast_all()
LAST_DATE = max(df.index[-1] for df in DATA.values())

rows = []
for t, df in DATA.items():
    c = df["Close"]
    rows.append({"Ticker": t, "Sector": STOCKS[t], "Price": c.iloc[-1],
                 "Chg": (c.iloc[-1] / c.iloc[-2] - 1) * 100,
                 "Trend": [float(v) for v in c.tail(30)],
                 "Turnover": float(df["Volume"].iloc[-1] * c.iloc[-1]),
                 "ExpRange": FFN.get(t, np.nan)})
SNAP = pd.DataFrame(rows).set_index("Ticker")

# equal-weight index of the 25 stocks
closes = pd.DataFrame({t: df["Close"] for t, df in DATA.items()}).ffill().tail(120)
INDEX = (closes / closes.iloc[0]).mean(axis=1) * 100
INDEX_CHG = (INDEX.iloc[-1] / INDEX.iloc[-2] - 1) * 100


def inr(x):
    return f"₹{x:,.2f}"


def spark(vals, color, w=110, h=36):
    vals = list(vals)
    lo, hi = min(vals), max(vals)
    pts = " ".join(f"{i * w / (len(vals) - 1):.1f},{h - 3 - (v - lo) / (hi - lo + 1e-9) * (h - 6):.1f}"
                   for i, v in enumerate(vals))
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'><polyline fill='none' stroke='{color}' "
            f"stroke-width='1.8' stroke-linejoin='round' points='{pts}'/></svg>")


def tone(x):
    return UP if x >= 0 else DOWN


# =====================================================================
# STATE
# =====================================================================
st.session_state.setdefault("view", "home")
st.session_state.setdefault("res", {})


def go_dashboard(pick=None):
    st.session_state["view"] = "dashboard"
    if pick:
        st.session_state["pick_init"] = pick


def go_home():
    st.session_state["view"] = "home"


def go_model():
    st.session_state["view"] = "model"


if st.session_state["view"] == "dashboard":
    # widget state is dropped while the landing page is shown, so restore the stock from plain keys
    if "pick_init" in st.session_state:
        st.session_state["pick"] = st.session_state.pop("pick_init")
    elif "pick" not in st.session_state:
        st.session_state["pick"] = st.session_state.get("last_pick", "RELIANCE")


def on_watchlist_pick():
    sel = st.session_state["wl"]["selection"]["rows"]
    names = st.session_state.get("wl_names", [])
    if sel and sel[0] < len(names):
        st.session_state["pick"] = names[sel[0]]


def render_tiles():
    adv = int((SNAP["Chg"] >= 0).sum())
    dec = len(SNAP) - adv
    best = SNAP["Chg"].idxmax()
    vol_top = SNAP["ExpRange"].idxmax() if SNAP["ExpRange"].notna().any() else None
    t1, t2, t3, t4 = st.columns(4)
    t1.markdown(f"""<div class='tile'><div><div class='lab'>QA-25 index (equal-weight)</div>
    <div class='val'>{INDEX.iloc[-1]:,.2f}</div>
    <div class='sub' style='color:{tone(INDEX_CHG)}'>{INDEX_CHG:+.2f}% today</div></div>
    {spark(INDEX.tail(60), tone(INDEX_CHG))}</div>""", unsafe_allow_html=True)
    t2.markdown(f"""<div class='tile'><div><div class='lab'>Market breadth</div>
    <div class='val'><span style='color:{UP}'>{adv}▲</span> <span style='color:{DOWN}'>{dec}▼</span></div>
    <div class='sub' style='color:{MUTED}'>advancers vs decliners</div></div>
    <div style='width:110px;height:10px;border-radius:6px;background:{DOWN};overflow:hidden'>
    <div style='width:{adv / len(SNAP) * 100:.0f}%;height:100%;background:{UP}'></div></div></div>""",
                unsafe_allow_html=True)
    t3.markdown(f"""<div class='tile'><div><div class='lab'>Top gainer</div>
    <div class='val'>{best}</div><div class='sub' style='color:{UP}'>{SNAP.loc[best, 'Chg']:+.2f}% · {inr(SNAP.loc[best, 'Price'])}</div></div>
    {spark(SNAP.loc[best, 'Trend'], UP)}</div>""", unsafe_allow_html=True)
    if vol_top:
        t4.markdown(f"""<div class='tile'><div><div class='lab'>Most volatile ahead (FFN)</div>
    <div class='val'>{vol_top}</div><div class='sub' style='color:#f59e0b'>±{SNAP.loc[vol_top, 'ExpRange']:.2f}% expected daily range</div></div>
    {spark(SNAP.loc[vol_top, 'Trend'], '#f59e0b')}</div>""", unsafe_allow_html=True)


def heatmap_fig(height=330):
    hm = SNAP.reset_index()
    hm["Name"] = hm["Ticker"] + "<br>" + hm["Chg"].map(lambda v: f"{v:+.2f}%")
    fig3 = px.treemap(hm, path=["Sector", "Name"], values="Turnover", color="Chg",
                      color_continuous_scale=[(0, "#b91c1c"), (0.5, "#1e293b"), (1, "#15803d")],
                      range_color=(-3, 3))
    fig3.update_traces(textinfo="label", hoverinfo="label", marker_line_width=1, marker_line_color="#0a1020")
    fig3.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                       coloraxis_showscale=False)
    return fig3

def mover_rows(frame, kind="chg", n=6):
    out = ""
    for t, r_ in frame.head(n).iterrows():
        val = f"{r_['Chg']:+.2f}%" if kind == "chg" else f"₹{r_['Turnover'] / 1e7:,.0f} Cr"
        col = tone(r_["Chg"]) if kind == "chg" else "#e5ebfa"
        out += f"<div class='mover'><span>{t}</span><span style='color:{col};font-weight:600'>{val}</span></div>"
    return out



def candles_svg(df, n=34, w=520, h=250):
    d = df.tail(n)
    hi, lo = d["High"].max(), d["Low"].min()
    pad = 14
    y = lambda v: pad + (hi - v) / (hi - lo + 1e-9) * (h - 2 * pad)
    step = w / n
    parts = []
    for i, (_, r) in enumerate(d.iterrows()):
        x = step * i + step / 2
        col = UP if r["Close"] >= r["Open"] else DOWN
        top, bot = y(max(r["Open"], r["Close"])), y(min(r["Open"], r["Close"]))
        parts.append(f"<line x1='{x:.1f}' y1='{y(r['High']):.1f}' x2='{x:.1f}' y2='{y(r['Low']):.1f}' stroke='{col}' stroke-width='1.4'/>"
                     f"<rect x='{x - step * 0.32:.1f}' y='{top:.1f}' width='{step * 0.64:.1f}' height='{max(bot - top, 1.5):.1f}' fill='{col}' rx='1'/>")
    return f"<svg viewBox='0 0 {w} {h}' width='100%' style='display:block'>{''.join(parts)}</svg>"


def feature_card(icon, title, text):
    return (f"<div class='feat'><div class='ico'>{icon}</div><div class='ft'>{title}</div>"
            f"<div class='fx'>{text}</div></div>")


def step_card(n, title, text):
    return (f"<div class='step'><div class='num'>{n}</div><div class='ft'>{title}</div>"
            f"<div class='fx'>{text}</div></div>")


def render_landing():
    n1, n2 = st.columns([4, 1.3])
    n1.markdown("""<div class='brand'><svg width='42' height='42' viewBox='0 0 42 42'><rect width='42' height='42' rx='10' fill='#1d4ed8'/>
<g stroke='#fff' stroke-width='2' stroke-linecap='round'><line x1='12' y1='9' x2='12' y2='33'/><line x1='21' y1='13' x2='21' y2='30'/><line x1='30' y1='7' x2='30' y2='26'/></g>
<rect x='9' y='15' width='6' height='10' fill='#22c55e'/><rect x='18' y='18' width='6' height='8' fill='#ef4444'/><rect x='27' y='11' width='6' height='10' fill='#22c55e'/></svg>
<div><div class='name'>Quant<span>Agent</span> India</div><div class='tag'>Multi-agent AI analysis · 25 NSE stocks</div></div></div>""",
                unsafe_allow_html=True)
    n2a, n2b = n2.columns(2)
    n2a.button("Model", on_click=go_model, key="nav_model", use_container_width=True)
    n2b.button("Dashboard →", on_click=go_dashboard, key="nav_open", use_container_width=True)

    st.write("")
    h1, h2 = st.columns([1.15, 1], gap="large")
    with h1:
        st.markdown("<span class='pill'>Group 13 · Academic project</span>", unsafe_allow_html=True)
        st.markdown("<div class='hero'>Four AI agents.<br><span>One clear call</span> on 25 NSE stocks.</div>"
                    "<div class='lead'>QuantAgent India reads indicators, trends and risk, then an LLM explains a BUY or SELL "
                    "decision in plain English. Stop-loss and take-profit are sized by a neural network that forecasts how much "
                    "each stock is likely to move.</div>", unsafe_allow_html=True)
        k1, k2 = st.columns([1.4, 1])
        sel = k1.selectbox("Try a stock", list(STOCKS), key="land_pick", label_visibility="collapsed")
        k2.button("Analyse it →", type="primary", on_click=go_dashboard, args=(sel,), key="hero_open",
                  use_container_width=True)
        st.caption("Pick any stock and jump straight into its chart and AI analysis.")
    with h2:
        rel = DATA["RELIANCE"]
        chg = SNAP.loc["RELIANCE", "Chg"]
        st.markdown(f"<div class='heroCard'><div style='display:flex;justify-content:space-between;align-items:baseline'>"
                    f"<div><span class='h' style='font-size:18px'>RELIANCE</span> <span class='sm'>· last 34 sessions</span></div>"
                    f"<div style='color:{tone(chg)};font-weight:700'>{inr(rel['Close'].iloc[-1])} &nbsp;{chg:+.2f}%</div></div>"
                    f"{candles_svg(rel)}"
                    f"<div class='sm' style='margin-top:6px'>Entry, stop-loss and take-profit lines appear on this chart after you run the AI analysis.</div></div>",
                    unsafe_allow_html=True)

    st.write("")
    s1, s2, s3, s4 = st.columns(4)
    for col, big, lab in ((s1, "25", "NSE stocks covered"), (s2, "4", "specialised AI agents"),
                          (s3, "3,525", "trades in our backtest"),
                          (s4, "22.8% vs 33.6%", "stop-outs: FFN-sized stops vs fixed 2% stops")):
        col.markdown(f"<div class='stat'><div class='big'>{big}</div><div class='sm'>{lab}</div></div>", unsafe_allow_html=True)

    # ---- market highlights ----
    st.markdown(f"<div class='sec'>Market highlights <span class='sm'>· last close {LAST_DATE:%d %b %Y}</span></div>", unsafe_allow_html=True)
    render_tiles()
    st.write("")
    m1, m2, m3 = st.columns([1.6, 1, 1], gap="small")
    with m1:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Sector heatmap <span class='sm'>· colour = today's change</span></div>", unsafe_allow_html=True)
            st.plotly_chart(heatmap_fig(300), use_container_width=True)
    with m2:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Top gainers</div>", unsafe_allow_html=True)
            st.markdown(mover_rows(SNAP.sort_values("Chg", ascending=False), n=8), unsafe_allow_html=True)
    with m3:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Top losers</div>", unsafe_allow_html=True)
            st.markdown(mover_rows(SNAP.sort_values("Chg"), n=8), unsafe_allow_html=True)

    # ---- how it works ----
    st.markdown("<div class='sec'>How it works</div>", unsafe_allow_html=True)
    w1, w2, w3, w4 = st.columns(4)
    w1.markdown(step_card("1", "Indicator Agent", "Reads RSI, MACD, ROC, Stochastic and Williams %R from recent prices."), unsafe_allow_html=True)
    w2.markdown(step_card("2", "Trend Agent", "Finds support, resistance and the direction of the trend."), unsafe_allow_html=True)
    w3.markdown(step_card("3", "Risk Agent", "Sets stop-loss and take-profit, from support/resistance or a neural-network volatility forecast."), unsafe_allow_html=True)
    w4.markdown(step_card("4", "Decision Agent", "An LLM (GPT-OSS 120B on Groq) weighs all reports and explains a BUY or SELL in plain language."), unsafe_allow_html=True)

    # ---- features ----
    st.markdown("<div class='sec'>Features</div>", unsafe_allow_html=True)
    f = [("🧠", "Neural-network volatility", "A feed-forward network forecasts each stock's expected daily range for the next 3 days, and sizes stops to match."),
         ("📈", "Interactive charts", "Candlesticks with zoom and pan, 1M to All ranges, daily or weekly bars, plus SMA, Bollinger, RSI, MACD and volume."),
         ("🎚", "What-if and position sizing", "Drag the stop-loss and take-profit sliders and watch the chart and risk/reward update. See how many shares fit your risk limit."),
         ("⚖", "Compare stocks", "Rebase up to four stocks to 100 and compare return, volatility and drawdown side by side."),
         ("🗺", "Heatmap and movers", "See which sectors and stocks are moving today at a glance."),
         ("🧪", "Tested honestly", "A 3,525-trade walk-forward backtest. The direction model showed no edge, so the neural network is used for risk, not for predicting price.")]
    for row in (f[:3], f[3:]):
        cols = st.columns(3, gap="small")
        for c, (i_, t_, x_) in zip(cols, row):
            c.markdown(feature_card(i_, t_, x_), unsafe_allow_html=True)

    # ---- call to action + footer ----
    st.write("")
    _, mid, _ = st.columns([1, 1.2, 1])
    mid.button("Open the dashboard →", type="primary", on_click=go_dashboard, key="cta_open", use_container_width=True)
    mid.button("See the full model and backtest results", on_click=go_model, key="cta_model", use_container_width=True)
    st.markdown("<div class='foot'>Group 13 academic project · "
                "<a href='https://github.com/hitesh007-sys/QuantAgent-India' target='_blank'>GitHub</a><br>"
                f"Prices come from the project's data files (last close {LAST_DATE:%d %b %Y}). "
                "For education only. Not investment advice.</div>", unsafe_allow_html=True)


def groq_diagnose_uncached():
    """Send a tiny request to Groq and return the error text, or None if it works."""
    try:
        from groq import Groq
        key = os.getenv("GROQ_API_KEY")
        if not key:
            try:
                key = st.secrets["GROQ_API_KEY"]
            except Exception:  # noqa: BLE001
                key = None
        if not key:
            return "no GROQ_API_KEY found (check .streamlit/secrets.toml)"
        Groq(api_key=key).chat.completions.create(
            model="openai/gpt-oss-120b", extra_body={"reasoning_effort": "low"}, messages=[{"role": "user", "content": "hi"}], max_tokens=1024)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}"


groq_diagnose = st.cache_data(ttl=60, show_spinner=False)(groq_diagnose_uncached)


RESULTS_PATH = os.path.join(ROOT, "ffn", "artifacts", "results.json")


@st.cache_data(show_spinner=False)
def load_results():
    import json
    try:
        with open(RESULTS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return None


def html_table(headers, rows, hi=None):
    """Small dark table. rows = list of lists of strings. hi = row index to highlight."""
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = ""
    for i, r in enumerate(rows):
        cls = " class='hi'" if i == hi else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return f"<table class='mt'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def dark_layout(fig, height=300, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c7d2ee", size=12),
                      legend=dict(orientation="h", y=1.12, x=0), **kw)
    fig.update_xaxes(gridcolor="#1a2547", zeroline=False)
    fig.update_yaxes(gridcolor="#1a2547", zeroline=False)
    return fig


def render_model():
    n1, n2, n3 = st.columns([4, 1.1, 1.3])
    n1.markdown("""<div class='brand'><svg width='42' height='42' viewBox='0 0 42 42'><rect width='42' height='42' rx='10' fill='#1d4ed8'/>
<g stroke='#fff' stroke-width='2' stroke-linecap='round'><line x1='12' y1='9' x2='12' y2='33'/><line x1='21' y1='13' x2='21' y2='30'/><line x1='30' y1='7' x2='30' y2='26'/></g>
<rect x='9' y='15' width='6' height='10' fill='#22c55e'/><rect x='18' y='18' width='6' height='8' fill='#ef4444'/><rect x='27' y='11' width='6' height='10' fill='#22c55e'/></svg>
<div><div class='name'>Quant<span>Agent</span> India</div><div class='tag'>Model and backtest report</div></div></div>""",
                unsafe_allow_html=True)
    n2.button("🏠 Home", on_click=go_home, key="m_home", use_container_width=True)
    n3.button("Open dashboard →", on_click=go_dashboard, key="m_dash", use_container_width=True)

    R = load_results()
    if not R:
        st.error("The results file `ffn/artifacts/results.json` was not found, so this page cannot be shown.")
        return

    sp, bt = R["split"], R["backtest"]["trend"]
    d0 = lambda s: pd.Timestamp(s).strftime("%d %b %Y")  # noqa: E731
    vol = {v["model"].split(" (")[0]: v for v in R["volatility"]}
    ffn_v, per_v = vol["Feed-forward network"], vol["Persistence"]
    dirn = {v["model"].split(" (")[0]: v for v in R["direction"]}
    ffn_d, maj_d = dirn["Feed-forward network"], dirn["Always predict the majority class"]

    st.markdown("<div class='sec' style='margin-top:18px'>How well does the model work?</div>", unsafe_allow_html=True)
    st.markdown(f"<span class='pill warn'>Fixed snapshot</span><span class='pill'>Held-out test window: "
                f"{d0(sp['test']['start'])} → {d0(sp['test']['end'])}</span>"
                f"<div class='lead' style='margin-top:10px;max-width:900px'>These results were measured once, on data the model never saw "
                f"during training. The model has not been retrained since, so the numbers are kept as they were. "
                f"The dashboard's live forecasts on newer prices are genuinely out-of-sample, but they are not part of this test.</div>",
                unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    for col, big, lab in (
        (s1, f"{R['n_trades']:,}", "simulated trades in the held-out window"),
        (s2, f"{bt['Vol (FFN)']['stop %']:.1f}% vs {bt['Fixed %']['stop %']:.1f}%", "stop-outs: FFN-sized stops vs fixed 2% stops"),
        (s3, f"{ffn_v['test_r2']:.2f} vs {per_v['test_r2']:.2f}", "volatility R²: FFN vs simple persistence"),
        (s4, f"{ffn_d['test_acc']*100:.1f}%", f"direction accuracy (guessing the majority: {maj_d['test_acc']*100:.1f}%)")):
        col.markdown(f"<div class='stat'><div class='big' style='font-size:22px'>{big}</div><div class='sm'>{lab}</div></div>",
                     unsafe_allow_html=True)

    # ---------------- what it does ----------------
    st.markdown("<div class='sec'>What the network does</div>", unsafe_allow_html=True)
    a1, a2 = st.columns([1.1, 1], gap="small")
    with a1:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>A small feed-forward network</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='fx'>It reads {len(R['features'])} numbers about a stock on a given day (momentum, recent "
                        f"returns, how wide the daily range has been) and forecasts <b>how wide the price range will be over the next "
                        f"{R['horizon_days']} trading days</b>, as a % of price. The dashboard uses that forecast to set the stop-loss "
                        f"and take-profit distance: wider when the stock is likely to swing more, tighter when it is calm.<br><br>"
                        f"<b>Architecture:</b> {R['architecture']}.<br>"
                        f"<b>Why not predict price direction?</b> We tested that first (see below). It showed no edge, so the network is "
                        f"used for risk sizing, not for BUY/SELL calls.</div>", unsafe_allow_html=True)
            st.markdown("<div class='sm' style='margin-top:8px'>Inputs: " + ", ".join(R["features"]) + "</div>", unsafe_allow_html=True)
    with a2:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>How it was tested (walk-forward)</div>", unsafe_allow_html=True)
            st.markdown(html_table(["Set", "Rows", "From", "To"], [
                ["Train", f"{sp['train']['rows']:,}", d0(sp["train"]["start"]), d0(sp["train"]["end"])],
                ["Validation", f"{sp['val']['rows']:,}", d0(sp["val"]["start"]), d0(sp["val"]["end"])],
                ["Test", f"{sp['test']['rows']:,}", d0(sp["test"]["start"]), d0(sp["test"]["end"])]], hi=2),
                unsafe_allow_html=True)
            st.markdown("<div class='sm' style='margin-top:8px'>Time order is kept: the model trains on the past and is judged on "
                        "the future. A gap between sets stops overlapping 3-day windows from leaking, and the inputs are scaled using "
                        "training data only.</div>", unsafe_allow_html=True)

    # ---------------- volatility ----------------
    st.markdown("<div class='sec'>1 · Volatility forecast (the part that works)</div>", unsafe_allow_html=True)
    v1, v2 = st.columns([1, 1], gap="small")
    with v1:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Forecast accuracy on the test window</div>", unsafe_allow_html=True)
            rows = [[v["model"], f"{v['val_r2']:.3f}", f"{v['test_r2']:.3f}", f"{v['test_mae']:.3f}"] for v in R["volatility"]]
            st.markdown(html_table(["Model", "Val R²", "Test R²", "Test MAE"], rows, hi=3), unsafe_allow_html=True)
            st.markdown("<div class='sm' style='margin-top:8px'>R² = share of the day-to-day change in the range that the model "
                        "explains (higher is better). The network clearly beats the naive rule \"tomorrow looks like the last 10 days\", "
                        "but it is about level with plain linear regression. So a small network is enough here; extra complexity "
                        "did not buy more accuracy.</div>", unsafe_allow_html=True)
    with v2:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Predicted vs actual range <span class='sm'>· test window, 6 equal groups</span></div>", unsafe_allow_html=True)
            cal = R["vol_calibration"]
            labels = ["1 calmest", "2 ", "3 ", "4 ", "5 ", "6 wildest"][:len(cal)]
            fig = go.Figure()
            fig.add_bar(x=labels, y=[c["predicted"] for c in cal], name="Predicted", marker_color=ACCENT)
            fig.add_bar(x=labels, y=[c["actual"] for c in cal], name="Actual", marker_color="#94a3b8")
            fig.update_layout(barmode="group")
            fig.update_xaxes(type="category")
            fig.update_yaxes(title="Range over next 3 days (% of price)", rangemode="tozero")
            st.plotly_chart(dark_layout(fig, 270), use_container_width=True)
            st.markdown("<div class='sm'>Stocks the model calls calmer really are calmer, and the order is right all the way up. "
                        "It slightly under-predicts in the wildest groups.</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Every test prediction <span class='sm'>· 700 randomly sampled points; the dotted line is a perfect forecast</span></div>", unsafe_allow_html=True)
        sc = R["vol_scatter"]
        mx = max(max(p["predicted"] for p in sc), max(p["actual"] for p in sc))
        fig = go.Figure()
        fig.add_scatter(x=[p["predicted"] for p in sc], y=[p["actual"] for p in sc], mode="markers",
                        marker=dict(size=5, color=ACCENT, opacity=.45), name="Predictions",
                        hovertemplate="Predicted %{x:.2f}%<br>Actual %{y:.2f}%<extra></extra>")
        fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="#94a3b8", dash="dot"), name="Perfect")
        fig.update_xaxes(title="Predicted range (%)")
        fig.update_yaxes(title="Actual range (%)")
        st.plotly_chart(dark_layout(fig, 320), use_container_width=True)

    # ---------------- backtest ----------------
    st.markdown("<div class='sec'>2 · Backtest: do volatility-sized stops help?</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='lead' style='max-width:900px'>We replayed {R['n_trades']:,} trades across the {len(STOCKS)} stocks and "
                f"compared four ways to set the stop-loss. Entries use the same simple trend rule for every method, so only the exit "
                f"changes. The support/resistance method uses corrected levels (support below the price, resistance above it).</div>", unsafe_allow_html=True)
    methods = list(bt)
    b1, b2 = st.columns([1, 1], gap="small")
    with b1:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>How often the stop-loss was hit <span class='sm'>· lower is better</span></div>", unsafe_allow_html=True)
            cols = [MUTED, MUTED, MUTED, ACCENT]
            fig = go.Figure(go.Bar(x=methods, y=[bt[m]["stop %"] for m in methods], marker_color=cols,
                                   text=[f"{bt[m]['stop %']:.1f}%" for m in methods], textposition="outside",
                                   cliponaxis=False))
            fig.update_yaxes(title="Trades stopped out (%)", range=[0, max(bt[m]["stop %"] for m in methods) * 1.25])
            st.plotly_chart(dark_layout(fig, 290), use_container_width=True)
    with b2:
        with st.container(border=True):
            st.markdown("<i class='cm'></i><div class='h'>Stop-outs by how volatile the stock was <span class='sm'>· % of trades</span></div>", unsafe_allow_html=True)
            gc = R["backtest_calibration"]
            fig = go.Figure()
            for m, colr in zip(methods, ["#64748b", "#a78bfa", "#94a3b8", ACCENT]):
                fig.add_bar(x=["Calm", "Middle", "Wild"], y=[gc[m]["calm"], gc[m]["middle"], gc[m]["wild"]], name=m, marker_color=colr)
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="Trades stopped out (%)", rangemode="tozero")
            st.plotly_chart(dark_layout(fig, 290), use_container_width=True)
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Full results <span class='sm'>· trend-rule entries</span></div>", unsafe_allow_html=True)
        rows = [[m, f"{bt[m]['stop %']:.1f}%", f"{bt[m]['target %']:.1f}%", f"{bt[m]['timeout %']:.1f}%",
                 f"{bt[m]['avg stop dist %']:.2f}%", f"{bt[m]['avg ret %']:+.3f}%", f"{bt[m]['max drawdown (pp)']:.1f}"]
                for m in methods]
        st.markdown(html_table(["Stop method", "Stop hit", "Target hit", "Timed out", "Avg stop distance", "Avg return / trade",
                                "Max drawdown (pp)"], rows, hi=3), unsafe_allow_html=True)
        st.markdown("<div class='sm' style='margin-top:8px'>\"Timed out\" means neither level was hit within the holding period.</div>", unsafe_allow_html=True)

    st.markdown("<div class='sec'>What this does and does not show</div>", unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="small")
    fx, sr = bt["Fixed %"], bt["Support/resistance"]
    g1.markdown(
        "<div class='feat' style='min-height:0'><div class='ft'>✅ What it shows</div><div class='fx'>"
        f"• Volatility-sized stops are hit far less often than fixed 2% stops ({bt['Vol (FFN)']['stop %']:.1f}% vs {fx['stop %']:.1f}%), "
        f"and the gap holds in calm, middle and wild stocks. A fixed 2% stop is too tight for wild stocks "
        f"({gc['Fixed %']['wild']:.0f}% stopped out there).<br>"
        f"• The volatility forecast is real: stocks it calls calmer are calmer, and the network beats the naive "
        f"\"last 10 days\" rule on accuracy (R² {ffn_v['test_r2']:.2f} vs {per_v['test_r2']:.2f}).<br>"
        f"• Stop distance matters more than the method: every stop that adapts to the stock does better than a one-size-fits-all 2%."
        "</div></div>", unsafe_allow_html=True)
    g2.markdown(
        "<div class='feat' style='min-height:0'><div class='ft'>⚠️ What it does not show</div><div class='fx'>"
        f"• <b>No profit edge.</b> Average return per trade is about zero for every method "
        f"({bt['Vol (FFN)']['avg ret %']:+.3f}% for the FFN). Fewer stop-outs is not the same as more profit.<br>"
        f"• <b>The FFN does not beat support/resistance stops.</b> With corrected levels, S/R stops are hit less often "
        f"({sr['stop %']:.1f}% vs {bt['Vol (FFN)']['stop %']:.1f}%) and reach their target more often "
        f"({sr['target %']:.1f}% vs {bt['Vol (FFN)']['target %']:.1f}%), but they are wider "
        f"({sr['avg stop dist %']:.2f}% vs {bt['Vol (FFN)']['avg stop dist %']:.2f}%). The FFN's advantage here is a tighter, more consistent stop, not fewer hits.<br>"
        f"• Part of the drop in stop-outs vs fixed is simply wider stops ({bt['Vol (FFN)']['avg stop dist %']:.2f}% vs {fx['avg stop dist %']:.2f}%), "
        f"which also meant bigger drawdowns ({bt['Vol (FFN)']['max drawdown (pp)']:.1f} vs {fx['max drawdown (pp)']:.1f} points).<br>"
        f"• The FFN matches the simple persistence rule on stop-outs ({bt['Vol (FFN)']['stop %']:.1f}% vs {bt['Vol (persistence)']['stop %']:.1f}%)."
        "</div></div>", unsafe_allow_html=True)

    # ---------------- direction ----------------
    st.markdown("<div class='sec'>3 · Price direction (the part that does not work)</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Can we predict whether the price goes up in 3 days?</div>", unsafe_allow_html=True)
        rows = [[v["model"], f"{v['val_acc']*100:.1f}%", f"{v['test_acc']*100:.1f}%", f"{v['val_auc']:.3f}", f"{v['test_auc']:.3f}"]
                for v in R["direction"]]
        st.markdown(html_table(["Model", "Val accuracy", "Test accuracy", "Val AUC", "Test AUC"], rows, hi=3), unsafe_allow_html=True)
        st.markdown("<div class='sm' style='margin-top:8px'>Accuracy near 50% and AUC near 0.5 mean the models do no better than a coin flip. "
                    "Every model, including the network, landed there. We report it rather than hide it, and it is the reason the network is "
                    "used for risk sizing and not to pick BUY or SELL. The BUY/SELL call comes from the indicator, trend and LLM agents, "
                    "which are explanations of the setup, not a proven forecasting edge.</div>", unsafe_allow_html=True)

    # ---------------- limitations ----------------
    st.markdown("<div class='sec'>Limitations</div>", unsafe_allow_html=True)
    lim = [("Short window", f"The test covers about {round((pd.Timestamp(sp['test']['end']) - pd.Timestamp(sp['test']['start'])).days / 30.4)} months "
            "of one market regime. Other regimes may behave differently."),
           ("Correlated stocks", f"{len(STOCKS)} NSE stocks often move together, so {R['n_trades']:,} trades are fewer independent observations than they look."),
           ("No costs", "Fees, taxes and slippage are not included. They would lower every return shown."),
           ("Small groups", "The calm / middle / wild groups hold only 8 or 9 stocks each, so small gaps between bars are noise."),
           ("Not retrained", "The model was trained on data up to Sep 2025 and is not retrained automatically on the refreshed prices."),
           ("Education only", "Nothing here is investment advice.")]
    cols = st.columns(3, gap="small")
    for i, (t_, x_) in enumerate(lim):
        cols[i % 3].markdown(feature_card("", t_, x_), unsafe_allow_html=True)

    st.write("")
    _, mid, _ = st.columns([1, 1.2, 1])
    mid.button("Open the dashboard →", type="primary", on_click=go_dashboard, key="m_cta", use_container_width=True)
    st.markdown(f"<div class='foot'>Results generated {R['generated']} from the project's own backtest code "
                "(<a href='https://github.com/hitesh007-sys/QuantAgent-India' target='_blank'>GitHub</a>). Education only.</div>",
                unsafe_allow_html=True)


def usable(r):
    return bool(r) and not str(r.get("reasoning", "")).startswith("Fallback")


if st.session_state["view"] == "home":
    render_landing()
    st.stop()

if st.session_state["view"] == "model":
    render_model()
    st.stop()

# =====================================================================
# TOP BAR
# =====================================================================
c1, c2, c3h, c3m, c3 = st.columns([1.5, 2.0, 0.7, 0.9, 1.9])
with c1:
    st.markdown("""
<div class='brand'>
<svg width='42' height='42' viewBox='0 0 42 42'><rect width='42' height='42' rx='10' fill='#1d4ed8'/>
<g stroke='#fff' stroke-width='2' stroke-linecap='round'><line x1='12' y1='9' x2='12' y2='33'/><line x1='21' y1='13' x2='21' y2='30'/><line x1='30' y1='7' x2='30' y2='26'/></g>
<rect x='9' y='15' width='6' height='10' fill='#22c55e'/><rect x='18' y='18' width='6' height='8' fill='#ef4444'/><rect x='27' y='11' width='6' height='10' fill='#22c55e'/></svg>
<div><div class='name'>Quant<span>Agent</span> India</div>
<div class='tag'>Multi-agent AI analysis · 25 NSE stocks</div></div></div>""", unsafe_allow_html=True)
with c2:
    st.selectbox("Search stock", list(STOCKS), key="pick", label_visibility="collapsed",
                 placeholder="Search a stock…")
with c3h:
    st.button("🏠 Home", on_click=go_home, key="home_btn", use_container_width=True)
with c3m:
    st.button("📊 Model", on_click=go_model, key="model_btn", use_container_width=True)
with c3:
    age = (pd.Timestamp.today().normalize() - LAST_DATE.normalize()).days
    color, label = ("#22c55e", "Data up to date") if age <= 4 else ("#f59e0b", "Delayed data")
    st.markdown(f"<div class='status'><span class='dot' style='background:{color}'></span>{label} · "
                f"last close {LAST_DATE:%d %b %Y} &nbsp;|&nbsp; Group 13</div>", unsafe_allow_html=True)

ticker = st.session_state["pick"]
st.session_state["last_pick"] = ticker

# =====================================================================
# MARKET STRIP
# =====================================================================
render_tiles()

st.write("")

# =====================================================================
# MAIN: watchlist | chart | AI panel
# =====================================================================
left, center, right = st.columns([1.4, 3.0, 1.4], gap="small")

# ---------------- RIGHT: stock panel + AI analysis (filled first; chart reads its levels) -------------
df_t = DATA[ticker]
row = SNAP.loc[ticker]
levels = None
result = st.session_state["res"].get(ticker)

with right:
    with st.container(border=True):
        st.markdown(f"<i class='cm'></i><span class='pill'>{row['Sector']}</span><span class='pill'>NSE</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='h' style='font-size:20px;margin-top:6px'>{ticker}</div>"
                    f"<div class='price'>{inr(row['Price'])}</div>"
                    f"<div style='color:{tone(row['Chg'])};font-weight:600;margin-bottom:8px'>"
                    f"{'▲' if row['Chg'] >= 0 else '▼'} {row['Chg']:+.2f}% today</div>", unsafe_allow_html=True)
        yr = df_t.tail(252)
        rsi_now = ta.momentum.RSIIndicator(df_t["Close"], 14).rsi().iloc[-1]
        exp = f"±{row['ExpRange']:.2f}%" if not np.isnan(row["ExpRange"]) else "n/a"
        st.markdown(
            f"<div class='kv'><span>52-week high</span><span>{inr(yr['High'].max())}</span></div>"
            f"<div class='kv'><span>52-week low</span><span>{inr(yr['Low'].min())}</span></div>"
            f"<div class='kv'><span>RSI (14)</span><span>{rsi_now:.1f}</span></div>"
            f"<div class='kv'><span>Volume</span><span>{df_t['Volume'].iloc[-1] / 1e5:,.1f} L</span></div>"
            f"<div class='kv'><span>Expected daily range (FFN)</span><span>{exp}</span></div>",
            unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>🤖 AI analysis</div>", unsafe_allow_html=True)
        method_label = st.radio("Stop-loss / take-profit method",
                                ["Support / Resistance", "Volatility (FFN)"], label_visibility="collapsed",
                                help="Support / Resistance: levels from the trend lines. Volatility (FFN): stop = 1.5x "
                                     "and target = 2.5x the neural network's forecast of the average daily range.")
        method = "volatility" if method_label.startswith("Volatility") else "support_resistance"
        run = st.button("Run AI analysis", type="primary", use_container_width=True)

        if run:
            if run_decision_agent is None:
                st.error("Groq API key missing. Add GROQ_API_KEY in Streamlit Secrets.")
            else:
                with st.spinner("Indicator, Trend, Risk and Decision agents are working…"):
                    result = run_decision_agent(ticker, risk_method=method)
                st.session_state["res"][ticker] = result
                e = result["entry_price"]
                st.session_state[f"s_{ticker}"] = min(15.0, max(0.2, round(abs(result["stop_loss"] - e) / e * 100, 2)))
                st.session_state[f"t_{ticker}"] = min(25.0, max(0.2, round(abs(result["take_profit"] - e) / e * 100, 2)))

        if result and not usable(result):
            st.error("The AI agents could not finish this analysis, so no trade levels are shown.")
            why = groq_diagnose()
            if why:
                st.caption(f"Groq check: {why}")
            else:
                st.caption("Groq answered a test request, so your key works. The error is inside one of the agents; "
                           "copy the red or yellow lines from your terminal and send them to me.")
        elif usable(result):
            if str(result.get("reasoning", "")).startswith("LLM failed"):
                st.warning("The final LLM step failed, so the verdict below is a default, not a real AI call.")
            buy = result["decision"] == "BUY"
            st.markdown(f"<div class='verdict {'buy' if buy else 'sell'}'>{'BUY ▲' if buy else 'SELL ▼'}"
                        f"<small>{result['confidence']} confidence</small></div>", unsafe_allow_html=True)
            st.markdown(f"<div style='margin-top:8px'><span class='pill'>Risk: {result['risk_level']}</span>"
                        f"<span class='pill'>R/R {result['risk_reward_ratio']}</span>"
                        f"<span class='pill'>{'FFN stops' if result.get('risk_method') == 'volatility' else 'S/R stops'}</span></div>",
                        unsafe_allow_html=True)

            # ----- what-if -----
            entry = result["entry_price"]
            for k_, key_ in (("s", "stop_loss"), ("t", "take_profit")):
                if f"{k_}_{ticker}" not in st.session_state:   # restore after visiting the landing page
                    cap_ = 15.0 if k_ == "s" else 25.0
                    st.session_state[f"{k_}_{ticker}"] = min(cap_, max(0.2, round(abs(result[key_] - entry) / entry * 100, 2)))
            st.markdown("<div class='h' style='margin-top:14px'>🎚 What-if</div>", unsafe_allow_html=True)
            sp = st.slider("Stop-loss distance (%)", 0.2, 15.0, key=f"s_{ticker}", step=0.1)
            tp = st.slider("Take-profit distance (%)", 0.2, 25.0, key=f"t_{ticker}", step=0.1)
            sgn = 1 if buy else -1
            stop = entry * (1 - sgn * sp / 100)
            target = entry * (1 + sgn * tp / 100)
            levels = {"entry": entry, "stop": stop, "target": target}
            st.markdown(f"<div class='lvl tp'><span>Take profit</span><span>{inr(target)} ({tp:.1f}%)</span></div>"
                        f"<div class='lvl en'><span>Entry</span><span>{inr(entry)}</span></div>"
                        f"<div class='lvl sl'><span>Stop loss</span><span>{inr(stop)} ({sp:.1f}%)</span></div>",
                        unsafe_allow_html=True)
            cap = st.number_input("Capital (₹)", 10000, 100000000, 100000, step=10000)
            rk = st.slider("Risk per trade (% of capital)", 0.25, 5.0, 1.0, step=0.25)
            per_share = entry * sp / 100
            qty = int(min((cap * rk / 100) // per_share, cap // entry))
            st.markdown(
                f"<div class='kv'><span>Reward : Risk</span><span>1 : {tp / sp:.2f}</span></div>"
                f"<div class='kv'><span>Shares to buy/sell</span><span>{qty}</span></div>"
                f"<div class='kv'><span>Position value</span><span>{inr(qty * entry)}</span></div>"
                f"<div class='kv'><span>Max loss</span><span style='color:{DOWN}'>{inr(qty * per_share)}</span></div>"
                f"<div class='kv'><span>Target gain</span><span style='color:{UP}'>{inr(qty * entry * tp / 100)}</span></div>",
                unsafe_allow_html=True)
            st.caption("Educational tool, not investment advice.")
        else:
            st.caption("Press the button to run the four agents on this stock.")


# ---------------- LEFT: watchlist ----------------
with left:
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Watchlist</div>", unsafe_allow_html=True)
        flt = st.radio("Filter", ["All", "Gainers", "Losers", "High vol"], label_visibility="collapsed")
        w = SNAP.copy()
        if flt == "Gainers":
            w = w[w["Chg"] >= 0].sort_values("Chg", ascending=False)
        elif flt == "Losers":
            w = w[w["Chg"] < 0].sort_values("Chg")
        elif flt == "High vol":
            w = w.sort_values("ExpRange", ascending=False).head(10)
        st.session_state["wl_names"] = list(w.index)
        view = pd.DataFrame({"Stock": w.index, "Trend": w["Trend"].values,
                             "Price": [f"{v:,.2f}" for v in w["Price"]],
                             "Chg %": [f"{v:+.2f}%" for v in w["Chg"]]})
        chg_colors = [f"color:{tone(v)};font-weight:600" for v in w["Chg"]]
        styled = view.style.apply(lambda col: chg_colors, subset=["Chg %"])
        st.dataframe(styled, hide_index=True, use_container_width=True, height=560, key="wl",
                     on_select=on_watchlist_pick, selection_mode="single-row",
                     column_config={
                         "Stock": st.column_config.TextColumn(width=78),
                         "Trend": st.column_config.LineChartColumn("30d", width=56),
                         "Price": st.column_config.TextColumn(width=64),
                         "Chg %": st.column_config.TextColumn(width=58)})
        st.caption("Click a row to open it.")


# ---------------- CENTER: chart / agents / compare ----------------
def build_chart(df, inds, lv):
    rows_ = ["price"] + (["Volume"] if "Volume" in inds else []) + (["RSI"] if "RSI" in inds else []) \
        + (["MACD"] if "MACD" in inds else [])
    heights = {"price": 0.58, "Volume": 0.14, "RSI": 0.14, "MACD": 0.16}
    h = [heights[r] for r in rows_]
    fig = make_subplots(rows=len(rows_), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[x / sum(h) for x in h])
    close = df["Close"]
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=close,
                                 increasing_line_color=UP, decreasing_line_color=DOWN,
                                 increasing_fillcolor=UP, decreasing_fillcolor=DOWN, name="Price"), row=1, col=1)
    if "SMA 20" in inds:
        fig.add_trace(go.Scatter(x=df.index, y=close.rolling(20).mean(), name="SMA 20",
                                 line=dict(color="#f59e0b", width=1.4)), row=1, col=1)
    if "SMA 50" in inds:
        fig.add_trace(go.Scatter(x=df.index, y=close.rolling(50).mean(), name="SMA 50",
                                 line=dict(color="#a78bfa", width=1.4)), row=1, col=1)
    if "Bollinger" in inds:
        bb = ta.volatility.BollingerBands(close, 20, 2)
        for s, n in ((bb.bollinger_hband(), "BB upper"), (bb.bollinger_lband(), "BB lower")):
            fig.add_trace(go.Scatter(x=df.index, y=s, name=n, line=dict(color="#38bdf8", width=1, dash="dot")),
                          row=1, col=1)
    r = 2
    if "Volume" in inds:
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", showlegend=False,
                             marker_color=np.where(close >= df["Open"], "rgba(34,197,94,.55)", "rgba(239,68,68,.55)")),
                      row=r, col=1)
        r += 1
    if "RSI" in inds:
        fig.add_trace(go.Scatter(x=df.index, y=ta.momentum.RSIIndicator(close, 14).rsi(), name="RSI",
                                 line=dict(color="#38bdf8", width=1.5)), row=r, col=1)
        for y in (30, 70):
            fig.add_hline(y=y, line_dash="dot", line_color="#475569", row=r, col=1)
        r += 1
    if "MACD" in inds:
        m = ta.trend.MACD(close)
        hist = m.macd_diff()
        fig.add_trace(go.Bar(x=df.index, y=hist, name="MACD hist", showlegend=False,
                             marker_color=np.where(hist >= 0, "rgba(34,197,94,.6)", "rgba(239,68,68,.6)")), row=r, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=m.macd(), name="MACD", line=dict(color="#38bdf8", width=1.3)), row=r, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=m.macd_signal(), name="Signal", line=dict(color="#f59e0b", width=1.3)),
                      row=r, col=1)
    lo, hi = df["Low"].min(), df["High"].max()
    if lv:
        fig.add_hrect(y0=lv["entry"], y1=lv["target"], fillcolor="rgba(34,197,94,.10)", line_width=0, row=1, col=1)
        fig.add_hrect(y0=lv["entry"], y1=lv["stop"], fillcolor="rgba(239,68,68,.10)", line_width=0, row=1, col=1)
        for nm, key, col in (("Take profit", "target", UP), ("Entry", "entry", "#9ca3af"), ("Stop loss", "stop", DOWN)):
            fig.add_hline(y=lv[key], line_dash="dash", line_color=col, row=1, col=1,
                          annotation_text=f"{nm} {lv[key]:,.2f}", annotation_position="top left",
                          annotation_font_color=col)
        lo, hi = min(lo, lv["stop"], lv["target"]), max(hi, lv["stop"], lv["target"])
    fig.update_yaxes(range=[lo * 0.985, hi * 1.015], row=1, col=1)
    fig.update_layout(template="plotly_dark", height=560 + 90 * (len(rows_) - 1), margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_rangeslider_visible=False,
                      hovermode="x unified", legend=dict(orientation="h", y=1.04, x=0), dragmode="pan")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)")
    return fig


def agent_card(title, role, body):
    return f"<div class='agent'><div class='t'>{title}</div><div class='r'>{role}</div>{body}</div>"


with center:
    with st.container(border=True):
        last = df_t.iloc[-1]
        st.markdown(f"<i class='cm'></i><div class='h' style='font-size:18px'>{ticker} <span class='sm'>· {row['Sector']} · NSE</span></div>"
                    f"<div class='sm'>O {last['Open']:,.2f} &nbsp; H {last['High']:,.2f} &nbsp; L {last['Low']:,.2f} &nbsp; "
                    f"C <b style='color:{tone(row['Chg'])}'>{last['Close']:,.2f}</b> &nbsp; "
                    f"<span style='color:{tone(row['Chg'])}'>{row['Chg']:+.2f}%</span></div>", unsafe_allow_html=True)
        tab_chart, tab_agents, tab_cmp, tab_chat = st.tabs(["📈 Chart", "🧠 Agents", "⚖ Compare", "💬 Ask AI"])

        with tab_chart:
            k1, k2 = st.columns([2.2, 1])
            rng = k1.radio("Range", ["1M", "3M", "6M", "1Y", "All"], index=2, horizontal=True, label_visibility="collapsed")
            ivl = k2.radio("Interval", ["1D", "1W"], horizontal=True, label_visibility="collapsed")
            inds = st.multiselect("Indicators", ["SMA 20", "SMA 50", "Bollinger", "Volume", "RSI", "MACD"],
                                  default=["SMA 20", "Volume"], label_visibility="collapsed",
                                  placeholder="Add indicators")
            d = df_t if ivl == "1D" else df_t.resample("W").agg(
                {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}.get(rng)
            dv = d if days is None else d[d.index >= d.index[-1] - pd.Timedelta(days=days)]
            fig = build_chart(dv, inds, levels)
            if ivl == "1D":
                fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
            st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
            if levels:
                st.caption("Dashed lines follow the What-if sliders in the right panel.")
            else:
                st.caption("Run the AI analysis to draw entry, stop-loss and take-profit on this chart.")

        with tab_agents:
            if not usable(result):
                st.info("Run the AI analysis (right panel) to see what each agent concluded.")
            else:
                st.markdown("<div class='flow'>Indicator Agent → Trend Agent → Risk Agent → Decision Agent (LLM)</div>",
                            unsafe_allow_html=True)
                ind = result.get("indicators", {}) or {}
                ind_body = "".join(f"<p><span style='color:{MUTED}'>{k}</span> &nbsp;<b>{v}</b></p>" for k, v in ind.items())
                rsi_v = ind.get("RSI")
                if isinstance(rsi_v, (int, float)):
                    msg = "overbought" if rsi_v > 70 else "oversold" if rsi_v < 30 else "neutral"
                    ind_body = f"<p><span class='pill {'down' if rsi_v > 70 else 'up' if rsi_v < 30 else ''}'>RSI {msg}</span></p>" + ind_body
                a1, a2, a3, a4 = st.columns(4)
                a1.markdown(agent_card("Indicator Agent", "RSI · MACD · ROC · Stochastic · Williams %R", ind_body),
                            unsafe_allow_html=True)
                a2.markdown(agent_card("Trend Agent", "support, resistance, direction",
                                       f"<p>Trend: <b>{result.get('trend', 'n/a')}</b></p>"
                                       f"<p>Support: <b>{inr(result.get('support', 0))}</b></p>"
                                       f"<p>Resistance: <b>{inr(result.get('resistance', 0))}</b></p>"), unsafe_allow_html=True)
                erp = result.get("expected_range_pct")
                a3.markdown(agent_card("Risk Agent", "stop-loss, take-profit, sizing",
                                       f"<p>Method: <b>{'Neural-network volatility' if result.get('risk_method') == 'volatility' else 'Support / Resistance'}</b></p>"
                                       f"<p>Risk level: <b>{result['risk_level']}</b></p>"
                                       f"<p>Reward:Risk <b>{result['risk_reward_ratio']}</b></p>"
                                       + (f"<p>Expected daily range: <b>{erp}%</b></p>" if erp else "")),
                            unsafe_allow_html=True)
                a4.markdown(agent_card("Decision Agent", "Groq LLM · final call",
                                       f"<p><span class='pill {'up' if result['decision'] == 'BUY' else 'down'}'>{result['decision']}</span>"
                                       f"<span class='pill'>{result['confidence']}</span></p><p>{result.get('reasoning', '')}</p>"),
                            unsafe_allow_html=True)

        with tab_cmp:
            pick = st.multiselect("Stocks to compare", list(STOCKS), default=[ticker, "TCS" if ticker != "TCS" else "INFY",
                                  "HDFCBANK" if ticker != "HDFCBANK" else "SBIN"], max_selections=4)
            per = st.radio("Period", ["3M", "6M", "1Y", "All"], index=1, horizontal=True, label_visibility="collapsed",
                           key="cmp_per")
            if pick:
                dd = {"3M": 90, "6M": 180, "1Y": 365}.get(per)
                fig2, tab = go.Figure(), []
                for t in pick:
                    s = DATA[t]["Close"]
                    s = s if dd is None else s[s.index >= s.index[-1] - pd.Timedelta(days=dd)]
                    fig2.add_trace(go.Scatter(x=s.index, y=s / s.iloc[0] * 100, name=t, line=dict(width=2)))
                    dr = s.pct_change().dropna()
                    tab.append({"Stock": t, "Return %": (s.iloc[-1] / s.iloc[0] - 1) * 100,
                                "Volatility % (annual)": dr.std() * np.sqrt(252) * 100,
                                "Max drawdown %": ((s / s.cummax()) - 1).min() * 100,
                                "FFN expected daily range %": FFN.get(t, np.nan)})
                fig2.update_layout(template="plotly_dark", height=380, margin=dict(l=0, r=0, t=10, b=0),
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   yaxis_title="Rebased to 100", hovermode="x unified", legend=dict(orientation="h"))
                fig2.update_yaxes(gridcolor="rgba(148,163,184,.12)")
                st.plotly_chart(fig2, use_container_width=True)
                st.dataframe(pd.DataFrame(tab).round(2), hide_index=True, use_container_width=True)

        with tab_chat:
            msgs = st.session_state.setdefault("chat_msgs", [{"role": "assistant", "content": WELCOME if extract_ticker else ""}])
            if extract_ticker is None or run_decision_agent is None:
                st.info("The chat needs the Groq API key. Add GROQ_API_KEY in Streamlit Secrets or your .env file.")
            else:
                st.caption(f"You are viewing {ticker}. Ask in plain English, e.g. \"Should I buy {ticker}?\" "
                           f"or \"What about this stock?\". Uses the method chosen in the AI analysis panel.")
                box = st.container(height=470)
                q = st.chat_input("Ask about any of the 25 stocks...", key="chat_q")
                if q:
                    msgs.append({"role": "user", "content": q})
                    with st.spinner("The agents are working, this takes about 20 seconds..."):
                        try:
                            tk = extract_ticker(q, default_ticker=ticker)
                            if tk is None:
                                reply = HELP_TEXT
                            else:
                                reply = format_chat_response(run_decision_agent(tk, risk_method=method))
                        except Exception as ex:  # noqa: BLE001
                            reply = f"Sorry, something went wrong: {ex}"
                    msgs.append({"role": "assistant", "content": reply})
                with box:
                    for m in msgs:
                        with st.chat_message(m["role"]):
                            st.markdown(m["content"], unsafe_allow_html=True)

# =====================================================================
# BOTTOM: heatmap | movers | FFN volatility outlook
# =====================================================================
st.write("")
b1, b2, b3 = st.columns([1.5, 1.0, 1.3], gap="small")

with b1:
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Sector heatmap <span class='sm'>· size = traded value, colour = today's change</span></div>",
                    unsafe_allow_html=True)
        st.plotly_chart(heatmap_fig(330), use_container_width=True)

with b2:
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Market movers</div>", unsafe_allow_html=True)
        m1, m2, m3 = st.tabs(["Gainers", "Losers", "Most active"])

        m1.markdown(mover_rows(SNAP.sort_values("Chg", ascending=False)), unsafe_allow_html=True)
        m2.markdown(mover_rows(SNAP.sort_values("Chg")), unsafe_allow_html=True)
        m3.markdown(mover_rows(SNAP.sort_values("Turnover", ascending=False), "act"), unsafe_allow_html=True)

with b3:
    with st.container(border=True):
        st.markdown("<i class='cm'></i><div class='h'>Volatility outlook <span class='sm'>· neural-network forecast, next 3 days</span></div>",
                    unsafe_allow_html=True)
        if SNAP["ExpRange"].notna().any():
            v = SNAP["ExpRange"].dropna().sort_values().tail(12)
            fig4 = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h",
                                    marker_color=[ACCENT if t == ticker else "#334a7d" for t in v.index],
                                    text=[f"{x:.2f}%" for x in v.values], textposition="outside"))
            fig4.update_layout(template="plotly_dark", height=330, margin=dict(l=0, r=30, t=0, b=0),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               xaxis=dict(title="expected average daily range (% of price)", gridcolor="rgba(148,163,184,.12)",
                                      range=[0, float(v.max()) * 1.25]))
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Volatility model not available.")

st.caption(f"Prices are from the project's data files (last close {LAST_DATE:%d %b %Y}). "
           "Group 13 academic project. Not investment advice.")