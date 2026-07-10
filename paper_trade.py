from __future__ import annotations

import argparse
import logging
import math

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from config import load_credentials
from data import get_daily_bars
from features import FEATURE_COLS, build_features
from model import PROB_THRESHOLD, make_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("paper_trade.log")],
)
log = logging.getLogger("paper_trade")


def latest_signal(symbol: str, years: int = 5) -> tuple[float, str, float]:
    log.info("Fetching %d years of daily bars for %s", years, symbol)
    df = get_daily_bars(symbol, years=years)
    X, y, enriched = build_features(df)

    pipeline = make_pipeline()
    pipeline.fit(X, y)

    today = enriched[FEATURE_COLS].iloc[[-1]]
    prob = float(pipeline.predict_proba(today)[0, 1])
    signal = "LONG" if prob > PROB_THRESHOLD else "FLAT"
    last_close = float(enriched["close"].iloc[-1])
    log.info(
        "Latest bar %s (close $%.2f): P(up)=%.3f -> signal=%s (threshold %.2f)",
        today.index[0].date(), last_close, prob, signal, PROB_THRESHOLD,
    )
    return prob, signal, last_close


def execute(symbol: str, signal: str, last_close: float, dry_run: bool) -> None:
    creds = load_credentials()
    client = TradingClient(creds.api_key, creds.secret_key, paper=True)

    account = client.get_account()
    log.info("PAPER account %s — cash $%s", account.account_number, account.cash)

    try:
        position = client.get_open_position(symbol)
        held_qty = float(position.qty)
    except Exception:
        held_qty = 0.0
    log.info("Current %s position: %s shares", symbol, held_qty)

    if signal == "LONG" and held_qty == 0:
        cash = float(account.cash)
        qty = max(1, math.floor(cash * 0.95 / last_close))
        if dry_run:
            log.info("[DRY RUN] Would submit PAPER market BUY %s x%d", symbol, qty)
            return
        order = client.submit_order(
            MarketOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
        )
        log.info("Submitted PAPER BUY order id=%s qty=%s status=%s",
                 order.id, order.qty, order.status)
    elif signal == "FLAT" and held_qty > 0:
        if dry_run:
            log.info("[DRY RUN] Would liquidate PAPER position %s x%s", symbol, held_qty)
            return
        order = client.close_position(symbol)
        log.info("Submitted PAPER SELL (liquidate) order id=%s status=%s",
                 order.id, order.status)
    else:
        log.info("No action: signal=%s, position=%s shares", signal, held_qty)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbol", nargs="?", help="Ticker to trade (paper only)")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute the signal but submit no order")
    args = parser.parse_args()

    symbol = (args.symbol or input("Ticker to paper trade [AAPL]: ").strip()
              or "AAPL").upper()

    log.info("=== PAPER TRADING ONLY — no real money is used ===")
    prob, signal, last_close = latest_signal(symbol, years=args.years)
    execute(symbol, signal, last_close, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
