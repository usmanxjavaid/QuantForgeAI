from datetime import datetime, timedelta, timezone

from backend.data.models import Candle
from backend.data.providers import MarketDataProvider
from backend.data.storage import ParquetCandleStore
from backend.data.timeframes import timeframe_to_seconds


class MarketDataService:
    """Coordinates market-data providers and persistent storage."""

    def __init__(
        self,
        provider: MarketDataProvider,
        store: ParquetCandleStore,
    ) -> None:
        self.provider = provider
        self.store = store

    def fetch_and_store(
        self,
        symbol: str,
        timeframe: str,
        since: datetime | None = None,
        limit: int = 500,
        include_incomplete: bool = False,
    ) -> list[Candle]:
        timeframe_to_seconds(timeframe)
        candles = self.provider.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            market_type="spot",
            since=since,
            limit=limit,
        )
        candles = self._filter_candles(
            candles,
            include_incomplete=include_incomplete,
        )
        if candles:
            self.store.save(candles)
        return candles

    def fetch_range_and_store(
        self,
        symbol: str,
        timeframe: str,
        since: datetime,
        until: datetime | None = None,
        batch_size: int = 1000,
        include_incomplete: bool = False,
    ) -> list[Candle]:
        """Download candles in batches until the requested range is collected."""
        if since.tzinfo is None or since.utcoffset() is None:
            raise ValueError("since must be timezone-aware")
        if until is not None and (
            until.tzinfo is None or until.utcoffset() is None
        ):
            raise ValueError("until must be timezone-aware")
        if until is not None and until <= since:
            raise ValueError("until must be later than since")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        interval = timedelta(seconds=timeframe_to_seconds(timeframe))
        cursor = since
        all_candles: list[Candle] = []

        while True:
            batch = self.provider.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                market_type="spot",
                since=cursor,
                limit=batch_size,
            )
            batch = self._filter_candles(
                batch,
                include_incomplete=include_incomplete,
            )
            if not batch:
                break

            if until is not None:
                batch = [c for c in batch if c.timestamp < until]
            if not batch:
                break

            self.store.save(batch)
            all_candles.extend(batch)

            last_timestamp = max(c.timestamp for c in batch)
            next_cursor = last_timestamp + interval
            if next_cursor <= cursor:
                raise RuntimeError("Market-data pagination did not advance.")
            cursor = next_cursor

            if until is not None and cursor >= until:
                break
            if len(batch) < batch_size:
                break

        return all_candles

    @staticmethod
    def _filter_candles(
        candles: list[Candle],
        include_incomplete: bool,
    ) -> list[Candle]:
        if not candles:
            return []

        ordered = sorted(candles, key=lambda candle: candle.timestamp)
        deduplicated: list[Candle] = []
        seen_timestamps: set[datetime] = set()
        for candle in ordered:
            if candle.timestamp in seen_timestamps:
                continue
            seen_timestamps.add(candle.timestamp)
            deduplicated.append(candle)

        if not include_incomplete and deduplicated:
            latest = deduplicated[-1]
            interval = timedelta(seconds=timeframe_to_seconds(latest.timeframe))
            if latest.timestamp + interval > datetime.now(timezone.utc):
                deduplicated.pop()
        return deduplicated

    def load(
        self,
        exchange: str,
        market_type: str,
        symbol: str,
        timeframe: str,
    ) -> list[Candle]:
        if market_type != "spot":
            raise ValueError("Only spot markets are supported currently.")
        timeframe_to_seconds(timeframe)
        return self.store.load(
            exchange=exchange,
            market_type=market_type,
            symbol=symbol,
            timeframe=timeframe,
        )