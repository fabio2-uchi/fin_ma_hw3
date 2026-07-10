from __future__ import annotations
import numpy as np
import pandas as pd


def positions_from_signals(buy: pd.Series, sell: pd.Series) -> pd.Series:
    position = np.zeros(len(buy), dtype=float)
    holding = False
    buy_arr = buy.fillna(False).to_numpy()
    sell_arr = sell.fillna(False).to_numpy()

    for i in range(len(position)):
        if holding and sell_arr[i]:
            holding = False
        elif not holding and buy_arr[i]:
            holding = True
        position[i] = 1.0 if holding else 0.0

    return pd.Series(position, index=buy.index, name="position")


def trend_following(df: pd.DataFrame) -> pd.Series:
    buy = (df["macd"] > df["macd_signal"]) & (df["adx"] > 30)
    sell = df["macd"] < df["macd_signal"]
    return positions_from_signals(buy, sell)


def mean_reversion(df: pd.DataFrame) -> pd.Series:
    buy = (df["rsi"] < 40) & (df["close"] < df["bb_lower"])
    sell = (df["rsi"] > 80) | (df["close"] > df["bb_upper"])
    return positions_from_signals(buy, sell)


def custom_strategy(df: pd.DataFrame) -> pd.Series:
    buy = (
        (df["ema_20"] > df["ema_50"])
        & (df["rsi"] > 55)
        & (df["obv"] > df["obv_sma_20"])
    )
    sell = (df["ema_20"] < df["ema_50"]) | (df["rsi"] < 45)
    return positions_from_signals(buy, sell)


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index, name="position")


STRATEGIES = {
    "Buy & Hold": buy_and_hold,
    "Trend Following": trend_following,
    "Mean Reversion": mean_reversion,
    "Custom Strategy": custom_strategy,
}
