from __future__ import annotations
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


DATA_BASE_URL = "https://data.alpaca.markets"

@dataclass(frozen=True)
class Credentials:
    api_key: str
    secret_key: str

def load_credentials() -> Credentials:
    api_key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise RuntimeError(
            "Missing Alpaca credentials"
        )
    return Credentials(api_key=api_key, secret_key=secret_key)
