# HW 3 — Machine Learning Trading Signal with Alpaca (Paper Trading Only)

Builds an ML trading signal from 5 years of Alpaca daily data: technical
indicators + log returns → PCA (≥80% variance) → logistic regression →
long if P(next day up) > 0.6, flat otherwise. Backtested against buy & hold
and demonstrated in Alpaca's **paper trading** environment — no real money.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put your Alpaca paper keys in `.env` (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`).

## Usage

```bash
.venv/bin/python main.py NVDA                  
.venv/bin/python main.py                       
.venv/bin/python paper_trade.py NVDA --dry-run   
.venv/bin/python paper_trade.py NVDA           
```

Outputs: metrics table (console + `report/`), charts in `charts/` (price +
signals, equity curves, drawdown, PCA variance, model probability), and
`paper_trade.log` with signal + order logs.

## How it works

Features (`features.py`): 7 indicators — SMA, EMA, MACD, ADX, RSI, Bollinger,
OBV — plus log returns and 10/20-day rolling mean & std. Model (`model.py`):
StandardScaler → PCA keeping ≥80% of variance → LogisticRegression, trained
on the first 80% of the sample (chronological split), evaluated on the rest.
Backtest (`backtest.py`): $100k, long-only, no leverage, next-day fills;
reports Total Return, CAGR, Volatility, Sharpe, Sortino, Max Drawdown, Win
Rate. `paper_trade.py` retrains on full history, scores the latest bar, and
buys / liquidates on the paper account (`TradingClient(paper=True)` only).
