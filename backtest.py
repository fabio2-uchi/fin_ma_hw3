from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

TRADING_DAYS = 252

@dataclass
class BacktestResult:
    name: str
    equity: pd.Series 
    returns: pd.Series 
    position: pd.Series  
    trades: pd.DataFrame
    metrics: dict = field(default_factory=dict)


class Backtester:
    def __init__(self, initial_capital: float = 100_000.0) -> None:
        self.initial_capital = initial_capital

    def run(self, df: pd.DataFrame, position: pd.Series, name: str) -> BacktestResult:
        close = df["close"]
        daily_returns = close.pct_change().fillna(0.0)

        exposure = position.shift(1).fillna(0.0)
        strat_returns = exposure * daily_returns
        equity = self.initial_capital * (1 + strat_returns).cumprod()

        trades = self._extract_trades(close, position)
        result = BacktestResult(
            name=name,
            equity=equity,
            returns=strat_returns,
            position=position,
            trades=trades,
        )
        result.metrics = compute_metrics(result, self.initial_capital)
        return result

    @staticmethod
    def _extract_trades(close: pd.Series, position: pd.Series) -> pd.DataFrame:
        pos = position.fillna(0.0)
        changes = pos.diff().fillna(pos)

        records = []
        entry_date = None
        entry_price = None
        for date, change in changes[changes != 0].items():
            if change > 0: 
                entry_date, entry_price = date, close.loc[date]
            elif change < 0 and entry_date is not None:
                exit_price = close.loc[date]
                records.append(
                    {
                        "entry_date": entry_date,
                        "exit_date": date,
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "return": exit_price / entry_price - 1,
                    }
                )
                entry_date = entry_price = None

        if entry_date is not None:
            exit_price = close.iloc[-1]
            records.append(
                {
                    "entry_date": entry_date,
                    "exit_date": close.index[-1],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "return": exit_price / entry_price - 1,
                }
            )

        return pd.DataFrame(
            records,
            columns=["entry_date", "exit_date", "entry_price", "exit_price", "return"],
        )


def compute_metrics(result: BacktestResult, initial_capital: float) -> dict:
    equity, returns = result.equity, result.returns

    total_return = equity.iloc[-1] / initial_capital - 1
    n_days = len(returns)
    years = n_days / TRADING_DAYS
    cagr = (equity.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan

    vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (
        returns.mean() / returns.std() * np.sqrt(TRADING_DAYS)
        if returns.std() > 0
        else np.nan
    )

    downside = returns[returns < 0]
    downside_std = downside.std()
    sortino = (
        returns.mean() / downside_std * np.sqrt(TRADING_DAYS)
        if downside_std and downside_std > 0
        else np.nan
    )

    drawdown = equity / equity.cummax() - 1
    max_drawdown = drawdown.min()

    n_trades = len(result.trades)
    win_rate = (result.trades["return"] > 0).mean() if n_trades else np.nan

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_drawdown,
        "Win Rate": win_rate,
        "Trades": n_trades,
    }


def performance_table(results: list[BacktestResult]) -> pd.DataFrame:
    table = pd.DataFrame({r.name: r.metrics for r in results}).T
    table["Trades"] = table["Trades"].astype(int)
    return table
