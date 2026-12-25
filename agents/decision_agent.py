import os
import sys
import json
import time

sys.path.append('tools')
sys.path.append('agents')
# Repo root, so `import ffn` works however the app was started (dashboard, chatbot, tests)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from compute_indicators import load_stock, compute_indicators, interpret_indicators
from pattern_agent import analyze_pattern
from trend_agent import compute_trendlines, analyze_trend
from risk_agent import compute_risk
from groq import Groq

load_dotenv()

# =====================
# SAFE API KEY
# =====================
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = None

client = Groq(api_key=api_key)

# =====================
# PROMPT
# =====================
DECISION_PROMPT = """
You are an expert high-frequency trading analyst for Indian stock markets.
You MUST issue either BUY or SELL. HOLD is not allowed.
Forecast horizon: next 3 candlesticks.

INDICATOR REPORT:
{indicator_summary}

PATTERN REPORT:
{pattern_summary}

TREND REPORT:
{trend_summary}

Decision Rules:
- Act only when at least 2 out of 3 reports agree.
- If all 3 conflict go with the trend direction.
- Suggest a risk reward ratio between 1.2 and 1.8.
- Explain reasoning in simple language a beginner can understand.

Respond ONLY as valid JSON:
{{
  "decision": "BUY or SELL",
  "confidence": "High or Medium or Low",
  "risk_reward_ratio": 1.5,
  "reasoning": "2-3 sentence plain English explanation",
  "risk_level": "Low or Medium or High"
}}
"""

# =====================
# FALLBACK
# =====================
def fallback(ticker):
    return {
        "ticker": ticker,
        "decision": "BUY",
        "confidence": "Low",
        "risk_level": "Medium",
        "reasoning": "Fallback due to slow or failed analysis",
        "risk_reward_ratio": "1:1",
        "entry_price": 1000.0,
        "stop_loss": 950.0,
        "take_profit": 1100.0,
        "potential_profit": 100,
        "potential_loss": 50,
        "support": 950.0,
        "resistance": 1100.0,
        "trend": "sideways",
        "indicators": {"RSI": "n/a", "MACD": "n/a"},
        "risk_method": "support_resistance",
        "expected_range_pct": None
    }

# =====================
# MAIN AGENT
# =====================
def run_decision_agent(ticker_name: str, risk_method: str = "support_resistance") -> dict:
    """
    risk_method:
      "support_resistance" (default) - stop/target from the trend agent's support and
                                       resistance lines (the original behaviour)
      "volatility"                   - stop/target scaled by the FFN's volatility forecast
                                       (ffn/risk_vol.py); falls back to support_resistance
                                       if the forecast cannot be computed
    """
    start = time.time()

    try:
        # =====================
        # INDICATOR
        # =====================
        df = load_stock(ticker_name)

        if df is None or df.empty:
            return fallback(ticker_name)

        indicators = compute_indicators(df)
        indicator_summary = interpret_indicators(indicators)

        # =====================
        # PATTERN
        # =====================
        pattern_summary = analyze_pattern(ticker_name)

        # =====================
        # TREND
        # =====================
        trend_data = compute_trendlines(ticker_name)
        trend_summary = analyze_trend(ticker_name)

        # =====================
        # TIMEOUT CHECK
        # =====================
        if time.time() - start > 45:
            return fallback(ticker_name)

        # =====================
        # GROQ CALL (SAFE)
        # =====================
        prompt = DECISION_PROMPT.format(
            indicator_summary=indicator_summary,
            pattern_summary=pattern_summary,
            trend_summary=trend_summary
        )

        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b", extra_body={"reasoning_effort": "low"},
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1024,
            )

            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()

            decision = json.loads(raw)

        except:
            decision = {
                "decision": "BUY",
                "confidence": "Low",
                "reasoning": "LLM failed, fallback used"
            }

        # =====================
        # RISK
        # =====================
        entry_price = float(df['Close'].iloc[-1])

        method_used = "support_resistance"
        risk_data = None

        if risk_method == "volatility":
            try:
                from ffn.infer import predict_next_volatility
                from ffn.risk_vol import compute_risk_vol
                expected_range = predict_next_volatility(df)
                risk_data = compute_risk_vol(entry_price, decision['decision'], expected_range)
                method_used = "volatility"
            except Exception:
                risk_data = None          # fall back to the original method below

        if risk_data is None:
            risk_data = compute_risk(
                entry_price=entry_price,
                direction=decision['decision'],
                support=float(trend_data['support']),
                resistance=float(trend_data['resistance'])
            )

        # =====================
        # FINAL RESULT
        # =====================
        return {
            "ticker": ticker_name,
            "decision": decision.get("decision", "BUY"),
            "confidence": decision.get("confidence", "Low"),
            "risk_level": risk_data.get("risk_level", "Medium"),
            "reasoning": decision.get("reasoning", ""),
            "risk_reward_ratio": risk_data.get("rr_ratio", "1:1"),
            "entry_price": float(risk_data.get("entry", entry_price)),
            "stop_loss": float(risk_data.get("stop_loss", entry_price * 0.95)),
            "take_profit": float(risk_data.get("take_profit", entry_price * 1.05)),
            "potential_profit": float(risk_data.get("potential_profit", 0)),
            "potential_loss": float(risk_data.get("potential_loss", 0)),
            "support": float(trend_data.get("support", entry_price * 0.95)),
            "resistance": float(trend_data.get("resistance", entry_price * 1.05)),
            "trend": trend_data.get("trend", "unknown"),
            "indicators": indicators,
            "risk_method": method_used,
            "expected_range_pct": risk_data.get("expected_range_pct")
        }

    except Exception as e:
        return fallback(ticker_name)