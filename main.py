from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import charts
from backtest import Backtester, performance_table
from data import get_daily_bars
from features import build_features
from model import PROB_THRESHOLD, train_signal_model

INITIAL_CAPITAL = 100_000.0

PERCENT_COLS = ["Total Return", "CAGR", "Volatility", "Max Drawdown", "Win Rate"]


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    pretty = table.copy()
    for col in PERCENT_COLS:
        pretty[col] = pretty[col].map(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
    for col in ["Sharpe", "Sortino"]:
        pretty[col] = pretty[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    return pretty


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML trading signal (PCA + logistic regression) on Alpaca data."
    )
    parser.add_argument(
        "symbol", nargs="?", help="Ticker to test (e.g. AAPL, MSFT, SPY, QQQ, NVDA)"
    )
    parser.add_argument("--years", type=int, default=5, help="Years of history (default 5)")
    args = parser.parse_args()

    symbol = args.symbol or input("Ticker to backtest [AAPL]: ").strip() or "AAPL"
    symbol = symbol.upper()

    print(f"Downloading {args.years} years of daily data for {symbol}...")
    df = get_daily_bars(symbol, years=args.years)
    X, y, enriched = build_features(df)
    print(f"Got {len(df)} bars; {len(X)} usable rows with {X.shape[1]} features\n")

    model = train_signal_model(X, y)
    print(f"PCA kept {model.n_components} components "
          f"({model.explained_variance.sum():.1%} of variance)")
    print(f"Train accuracy: {model.train_accuracy:.1%}   "
          f"Test accuracy: {model.test_accuracy:.1%}")
    days_long = int(model.signal.sum())
    print(f"Signal: long {days_long}/{len(model.signal)} test days "
          f"(P > {PROB_THRESHOLD})\n")

    test_df = enriched.loc[model.signal.index]
    engine = Backtester(initial_capital=INITIAL_CAPITAL)
    results = [
        engine.run(test_df, pd.Series(1.0, index=test_df.index), "Buy & Hold"),
        engine.run(test_df, model.signal, "ML Signal"),
    ]

    pretty = format_table(performance_table(results))
    print(f"Backtest over test period {test_df.index[0].date()} "
          f"to {test_df.index[-1].date()}:")
    print(pretty.to_string())

    paths = [
        charts.price_chart(test_df, results[1], f"{symbol}_ML"),
        charts.equity_curves(results, symbol),
        charts.drawdown_chart(results, symbol),
        charts.pca_variance_chart(model.explained_variance, symbol),
        charts.probability_chart(model.probabilities, model.signal, symbol),
    ]
    print("\nSaved charts:")
    for p in paths:
        print(f"  {p}")

    report_path = Path(__file__).parent / "report" / f"{symbol}_performance.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        f"# ML Signal — {symbol} (test period {test_df.index[0].date()} "
        f"to {test_df.index[-1].date()})\n\n"
        f"PCA components: {model.n_components} "
        f"({model.explained_variance.sum():.1%} variance) — "
        f"test accuracy {model.test_accuracy:.1%}\n\n"
        + pretty.to_markdown()
        + "\n"
    )
    print(f"\nSaved performance table: {report_path}")


if __name__ == "__main__":
    main()
