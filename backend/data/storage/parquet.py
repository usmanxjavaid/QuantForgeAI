from pathlib import Path

import pandas as pd

from backend.data.models import Candle


class ParquetCandleStore:
    """
    Persistent storage for normalized historical candles.

    Each exchange, market type, symbol and timeframe receives its
    own Parquet file.
    """

    def __init__(self, root: Path | str = "data/market_data") -> None:
        self.root = Path(root)

    def _path(self, candles: list[Candle]) -> Path:
        if not candles:
            raise ValueError(
                "Cannot determine storage path from empty candles"
            )

        first = candles[0]

        safe_symbol = (
            first.symbol
            .replace("/", "_")
            .replace(":", "_")
        )

        return (
            self.root
            / first.exchange
            / first.market_type
            / safe_symbol
            / f"{first.timeframe}.parquet"
        )

    def save(self, candles: list[Candle]) -> Path:
        if not candles:
            raise ValueError("Cannot save an empty candle collection")

        path = self._path(candles)
        path.parent.mkdir(parents=True, exist_ok=True)

        incoming = pd.DataFrame(
            [candle.model_dump() for candle in candles]
        )

        incoming["timestamp"] = pd.to_datetime(
            incoming["timestamp"],
            utc=True,
        )

        if path.exists():
            existing = pd.read_parquet(path)

            existing["timestamp"] = pd.to_datetime(
                existing["timestamp"],
                utc=True,
            )

            dataframe = pd.concat(
                [existing, incoming],
                ignore_index=True,
            )
        else:
            dataframe = incoming

        dataframe = (
            dataframe
            .drop_duplicates(
                subset=[
                    "timestamp",
                    "exchange",
                    "market_type",
                    "symbol",
                    "timeframe",
                ]
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        dataframe.to_parquet(path, index=False)

        return path

    def load(
        self,
        exchange: str,
        market_type: str,
        symbol: str,
        timeframe: str,
    ) -> list[Candle]:

        safe_symbol = (
            symbol
            .replace("/", "_")
            .replace(":", "_")
        )

        path = (
            self.root
            / exchange
            / market_type
            / safe_symbol
            / f"{timeframe}.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"No stored market data found at {path}"
            )

        dataframe = pd.read_parquet(path)

        dataframe["timestamp"] = pd.to_datetime(
            dataframe["timestamp"],
            utc=True,
        )

        return [
            Candle(**row)
            for row in dataframe.to_dict(orient="records")
        ]