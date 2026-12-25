# 📈 QuantAgent India: Multi-Agent AI Trading System

**An advanced Machine Learning & LLM-powered stock analysis platform designed for the Indian Stock Market (NSE/BSE).**

**Submitted by:** Group 13  
**Domain:** Machine Learning & Financial Engineering  

**🔗 Live demo:** https://group13-quantvision.streamlit.app/

### What's new: neural-network risk sizing
- A small feed-forward network (19 inputs → 32 → 16 → 1) forecasts each stock's price range for the next 3 days. The dashboard uses that forecast to size stop-loss and take-profit.
- Walk-forward backtest on 3,525 trades: stops were hit in **22.8%** of trades with FFN-sized stops vs **33.6%** with fixed 2% stops. Part of that gain comes from wider stops, and average return per trade stays near zero. We report this openly.
- Volatility forecast test R² is 0.35, against 0.32 for a simple persistence rule.
- Price-direction models (logistic regression, XGBoost, the network) showed no edge (about 49% accuracy), so the network is used for risk sizing, not for BUY/SELL calls.
- The dashboard has a **Model & backtest** page with the full results and limitations.
- Market data refreshes automatically every weekday through a GitHub Actions workflow.

---

## 📌 Project Overview
QuantAgent India is a comprehensive, multi-agent AI trading dashboard that analyzes 25 major Indian equities. Instead of relying on a single algorithm, the system deploys a swarm of specialized AI agents that evaluate technical indicators, market trends, and risk metrics to generate a final, synthesized trading decision.

## 🤖 The Multi-Agent Architecture
The core intelligence of this platform is divided into four distinct agents:

1. **📊 Indicator Agent:** Calculates and interprets key momentum and trend indicators including RSI (Relative Strength Index), MACD, Rate of Change (ROC), Stochastic Oscillator, and Williams %R.
2. **📈 Trend Agent:** Identifies the broader market direction (Uptrend, Downtrend, or Sideways) and establishes critical Support and Resistance price levels.
3. **⚠️ Risk Agent:** Evaluates the volatility of the asset to determine the Risk Level (Low, Medium, High) and dynamically calculates optimal Stop Loss and Take Profit targets to maintain a healthy Risk/Reward ratio.
4. **🧠 Decision Agent (Groq LLM):** Acts as the central orchestrator. It ingests the data from the other three agents and uses a Large Language Model to synthesize the information, providing a final "BUY" or "SELL" recommendation alongside a detailed, human-readable justification.

## 🏆 Model Benchmarking
This project includes a rigorous benchmarking suite (`accuracy_comparison.py`) that evaluates our predictive models against standard financial baseline tests. We compare the performance of:
* **Random Baseline** (50% probability simulation)
* **Linear Regression (LR)** (Trend-following)
* **XGBoost Classifier** (Complex non-linear pattern recognition)
* **QuantAgent (Supercharged Random Forest)** (Our custom engineered model utilizing extended market memory and exclusive momentum/volatility features)

## ⚙️ Installation & Setup

**1. Clone the repository:**
```bash
git clone [https://github.com/YOUR_USERNAME/QuantAgent-India.git](https://github.com/YOUR_USERNAME/QuantAgent-India.git)
cd QuantAgent-India

## Run with Docker

```bash
# 1. create a file named .env containing:  GROQ_API_KEY=your-key
# 2. build and start
docker compose up --build
```
Open http://localhost:8501. The chatbot is the **Ask AI** tab inside the dashboard.