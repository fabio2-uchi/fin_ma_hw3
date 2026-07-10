from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import BacktestResult

CHART_DIR = Path(__file__).parent / "charts"


def _save(fig: plt.Figure, filename: str) -> Path:
    CHART_DIR.mkdir(exist_ok=True)
    path = CHART_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def price_chart(df: pd.DataFrame, result: BacktestResult, symbol: str) -> Path:
    fig, (ax_price, ax_rsi) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, height_ratios=[3, 1]
    )

    ax_price.plot(df.index, df["close"], label="Close", lw=1, color="black")
    ax_price.plot(df.index, df["ema_20"], label="EMA 20", lw=0.8)
    ax_price.plot(df.index, df["ema_50"], label="EMA 50", lw=0.8)
    ax_price.fill_between(
        df.index,
        df["bb_lower"],
        df["bb_upper"],
        color="gray",
        alpha=0.15,
        label="Bollinger Bands",
    )

    changes = result.position.diff().fillna(result.position)
    buys = df.loc[changes > 0, "close"]
    sells = df.loc[changes < 0, "close"]
    ax_price.scatter(buys.index, buys, marker="^", color="green", s=60, label="Buy", zorder=3)
    ax_price.scatter(sells.index, sells, marker="v", color="red", s=60, label="Sell", zorder=3)

    ax_price.set_title(f"{symbol} — price, indicators and {result.name} signals")
    ax_price.set_ylabel("Price ($)")
    ax_price.legend(loc="upper left", fontsize=8)

    ax_rsi.plot(df.index, df["rsi"], lw=0.8, color="purple")
    ax_rsi.axhline(70, color="red", lw=0.5, ls="--")
    ax_rsi.axhline(30, color="green", lw=0.5, ls="--")
    ax_rsi.set_ylabel("RSI")
    ax_rsi.set_ylim(0, 100)

    return _save(fig, f"{symbol}_price_signals.png")


def equity_curves(results: list[BacktestResult], symbol: str) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    for r in results:
        ax.plot(r.equity.index, r.equity, label=r.name, lw=1.2)
    ax.set_title(f"{symbol} — equity curves ($100,000 initial capital)")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend()
    return _save(fig, f"{symbol}_equity_curves.png")


def drawdown_chart(results: list[BacktestResult], symbol: str) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    for r in results:
        drawdown = r.equity / r.equity.cummax() - 1
        ax.plot(drawdown.index, drawdown * 100, label=r.name, lw=1)
    ax.set_title(f"{symbol} — drawdowns")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    return _save(fig, f"{symbol}_drawdowns.png")


def pca_variance_chart(explained_variance: np.ndarray, symbol: str) -> Path:
    components = np.arange(1, len(explained_variance) + 1)
    cumulative = np.cumsum(explained_variance)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(components, explained_variance * 100, label="Per component", color="steelblue")
    ax.plot(components, cumulative * 100, "o-", color="darkorange", label="Cumulative")
    ax.axhline(80, color="red", lw=0.8, ls="--", label="80% target")
    ax.set_title(f"{symbol} — PCA explained variance ({len(components)} components kept)")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_xticks(components)
    ax.legend()
    return _save(fig, f"{symbol}_pca_variance.png")


def probability_chart(prob: pd.Series, signal: pd.Series, symbol: str) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(prob.index, prob, lw=0.8, color="steelblue", label="P(next day up)")
    ax.axhline(0.6, color="red", lw=0.8, ls="--", label="0.6 threshold")
    ax.fill_between(
        prob.index, 0, 1, where=signal > 0, color="green", alpha=0.1, label="Long"
    )
    ax.set_title(f"{symbol} — model probability and signal (test period)")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, f"{symbol}_ml_probability.png")
