from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from config import load_credentials


def get_daily_bars(symbol: str, years: int = 5) -> pd.DataFrame:
    creds = load_credentials()
    client = StockHistoricalDataClient(
        api_key=creds.api_key, secret_key=creds.secret_key
    )

    end = datetime.now(timezone.utc) - timedelta(minutes=16)
    start = end - timedelta(days=int(years * 365.25))

    def _request(feed: DataFeed) -> pd.DataFrame:
        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=feed,
        )
        return client.get_stock_bars(request).df

    try:
        df = _request(DataFeed.SIP)
    except Exception:
        df = _request(DataFeed.IEX)

    if df.empty:
        raise RuntimeError(f"No data returned for {symbol!r}")

    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol.upper(), level="symbol")

    df.index = pd.DatetimeIndex(df.index).tz_convert("America/New_York").normalize()
    df.index.name = "date"

    return df[["open", "high", "low", "close", "volume"]]


if __name__ == "__main__":
    bars = get_daily_bars("AAPL", years=5)
    print(f"Downloaded {len(bars)} daily bars for AAPL")
    print(bars.tail())
