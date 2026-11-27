from abc import ABC, abstractmethod
from datetime import datetime

from backend.data.models import Candle, MarketType


class MarketDataProvider(ABC):
    """
    Interface implemented by market-data providers.

    The rest of QuantForgeAI depends on this abstraction rather
    than directly depending on a specific exchange or library.
    """

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        market_type: MarketType = "spot",
        since: datetime | None = None,
        limit: int = 500,
    ) -> list[Candle]:
        """Fetch normalized OHLCV candles."""

    @abstractmethod
    def close(self) -> None:
        """Release provider resources."""