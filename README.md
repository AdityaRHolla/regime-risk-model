# Cross-Asset Regime-Switching Risk Parity Model

An unsupervised machine learning and statistical risk framework designed to detect hidden market regimes and execute dynamic capital allocation shifts across diversified asset classes. The architecture leverages a Gaussian Hidden Markov Model (HMM) to infer structural market volatility states from joint asset return matrices, deploying systematic risk parity rebalancing to maximize risk-adjusted performance during high-stress economic cycles.

---

## 📊 Strategy Backtest Performance

The strategy was evaluated using an event-driven backtesting loop over a 5-year cycle (2020–2024) tracking an asset universe of **Equities (SPY), Gold (GLD), and US Treasury Bonds (IEF)** with a 0.1% execution commission fee drag:

*   **Initial Portfolio Capital**: \$100,000.00
*   **Final Portfolio Asset Value**: \$166,334.16
*   **Total Capital Appreciation**: +66.33%
*   **Annualized Sharpe Ratio**: **0.7968**
*   **Maximum Historical Drawdown**: **20.70%**

---

## 🧠 System Pipeline Architecture

1. **Macro Data Ingestion Layer**: Automated pipeline utilizing `yfinance` to ingest historical daily EOD price streams for cross-asset indices (SPY, GLD, IEF, ^VIX).
2. **Feature Engineering Module**: Converts daily closing price vectors into rolling statistical components. Computes daily log returns alongside rolling 5-day variance matrices to isolate shifts in market noise boundaries.
3. **Unsupervised Regime Estimation**: Fits a probabilistic `GaussianHMM` over the engineered features. Automatically maps structural shifts between a **Low-Volatility Bull Market (State 0)** and a **High-Volatility Crash Regime (State 1)** via automated sorting tied to absolute VIX level means.
4. **Dynamic Risk-Parity Rebalancing**: Pipes live ML state predictions into an event-driven backtesting core (`backtrader`). The execution engine alters allocation targets automatically based on state switches:
    *   *State 0 (Bull Regime)*: 70% Equities (SPY), 15% Gold (GLD), 15% Bonds (IEF).
    *   *State 1 (Bear Regime)*: 0% Equities, 50% Gold (GLD), 50% Bonds (IEF).

---

## 📁 Repository Directory Setup

```text
regime_risk_model/
├── data/
│   ├── raw/               # Historic cross-asset data caches
│   └── processed/         # Engine-ready matrices containing HMM labels
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Feature extraction pipelines
│   ├── model.py           # Unsupervised HMM model definitions
│   └── strategy.py        # Event-driven backtesting execution logic
├── .gitignore             # Exclusion file for local environment caches
├── main.py                # Main pipeline orchestrator script
├── README.md              # Project documentation
└── requirements.txt       # Software dependencies
```

---

## ⚙️ Quickstart Guide

Initialize the environment and run the complete machine learning data pipeline locally:
```bash
python -m venv venv
source venv/Scripts/activate  # On Mac/Linux: source venv/bin/activate
pip install --upgrade pip setuptools
pip install -r requirements.txt
python main.py
```
