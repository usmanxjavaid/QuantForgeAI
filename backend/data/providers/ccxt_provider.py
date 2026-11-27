from datetime import datetime, timezone
from typing import Any

import ccxt

from backend.data.models import Candle, MarketType
from backend.data.providers.base import MarketDataProvider
from backend.data.timeframes import timeframe_to_seconds


class CCXTProvider(MarketDataProvider):
    """CCXT-backed OHLCV provider for supported spot exchanges."""

    def __init__(self, exchange_name: str = "binance") -> None:
        normalized_name = exchange_name.strip().lower()
        if normalized_name not in ccxt.exchanges:
            raise ValueError(
                f"Unknown CCXT exchange '{exchange_name}'. "
                "Check the CCXT exchange registry for supported names."
            )
        self.exchange_name = normalized_name
        self._exchange: Any | None = None

    def _get_exchange(self) -> Any:
        if self._exchange is not None:
            return self._exchange

        exchange_class = getattr(ccxt, self.exchange_name, None)
        if exchange_class is None:
            raise RuntimeError(
                f"CCXT exchange '{self.exchange_name}' is registered "
                "but has no available constructor."
            )

        exchange = exchange_class({"enableRateLimit": True})
        try:
            if not exchange.has.get("fetchOHLCV"):
                raise RuntimeError(
                    f"{exchange.id} does not support OHLCV through CCXT."
                )
            exchange.load_markets()
        except Exception:
            exchange.close()
            raise

        self._exchange = exchange
        return exchange

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        market_type: MarketType = "spot",
        since: datetime | None = None,
        limit: int = 500,
    ) -> list[Candle]:
        if market_type != "spot":
            raise ValueError("Only spot markets are supported currently.")
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be a positive integer")

        timeframe_to_seconds(timeframe)
        exchange = self._get_exchange()

        if exchange.timeframes and timeframe not in exchange.timeframes:
            raise ValueError(
                f"Timeframe '{timeframe}' is not supported by "
                f"{exchange.id}. Supported: {sorted(exchange.timeframes)}"
            )

        unified_symbol = symbol.strip().upper()
        if ":" in unified_symbol:
            raise ValueError(
                "Futures-style symbols are not supported. "
                "Use a spot symbol such as BTC/USDT."
            )

        market = exchange.markets.get(unified_symbol)
        if market is None or not market.get("spot", False):
            raise ValueError(
                f"Symbol '{unified_symbol}' is not available on "
                f"{exchange.id} spot markets."
            )

        since_ms = None
        if since is not None:
            if since.tzinfo is None or since.utcoffset() is None:
                raise ValueError("since must be timezone-aware")
            since_ms = int(since.timestamp() * 1000)

        raw_candles = exchange.fetch_ohlcv(
            unified_symbol,
            timeframe,
            since=since_ms,
            limit=limit,
        )

        candles: list[Candle] = []
        for row in raw_candles:
            timestamp_ms, open_, high, low, close, volume = row
            timestamp = datetime.fromtimestamp(
                timestamp_ms / 1000,
                tz=timezone.utc,
            )
            candles.append(
                Candle(
                    timestamp=timestamp,
                    exchange=exchange.id,
                    market_type="spot",
                    symbol=unified_symbol,
                    timeframe=timeframe,
                    open=float(open_),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    volume=float(volume),
                )
            )
        return candles

    def close(self) -> None:
        if self._exchange is not None:
            self._exchange.close()
            self._exchange = None