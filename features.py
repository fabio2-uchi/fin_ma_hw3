from __future__ import annotations

import numpy as np
import pandas as pd

from indicators import add_indicators

FEATURE_COLS = [
    "log_return",
    "roll_mean_10",
    "roll_std_10",
    "roll_mean_20",
    "roll_std_20",
    "rsi",
    "macd",
    "macd_signal",
    "macd_hist",
    "adx",
    "bb_pos",
    "sma_ratio",
    "ema_ratio",
    "obv_ratio",
]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    out = add_indicators(df)
    close = out["close"]

    out["log_return"] = np.log(close / close.shift(1))
    out["roll_mean_10"] = out["log_return"].rolling(10).mean()
    out["roll_std_10"] = out["log_return"].rolling(10).std()
    out["roll_mean_20"] = out["log_return"].rolling(20).mean()
    out["roll_std_20"] = out["log_return"].rolling(20).std()

    out["bb_pos"] = (close - out["bb_mid"]) / (out["bb_upper"] - out["bb_lower"])
    out["sma_ratio"] = close / out["sma_50"] - 1
    out["ema_ratio"] = out["ema_20"] / out["ema_50"] - 1
    out["obv_ratio"] = out["obv"] / out["obv_sma_20"] - 1

    out["target"] = (out["log_return"].shift(-1) > 0).astype(int)

    valid = out.dropna(subset=FEATURE_COLS)
    X = valid[FEATURE_COLS].iloc[:-1] 
    y = valid["target"].iloc[:-1]
    return X, y, out
