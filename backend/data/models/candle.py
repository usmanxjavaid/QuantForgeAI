from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.data.timeframes import timeframe_to_seconds

MarketType = Literal["spot"]


class Candle(BaseModel):
    """Normalized OHLCV candle used internally by QuantForgeAI.

    The current implementation supports crypto spot markets. Futures support
    can be added later without changing the normalized candle structure.
    """

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    exchange: str
    market_type: MarketType
    symbol: str
    timeframe: str

    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value

    @field_validator("exchange")
    @classmethod
    def validate_exchange(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("exchange must not be empty")
        return value

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        value = value.strip().upper()
        if "/" not in value:
            raise ValueError("symbol must use unified format such as BTC/USDT")
        if ":" in value:
            raise ValueError(
                "futures-style symbols are not supported yet; "
                "use spot format such as BTC/USDT"
            )
        return value

    @field_validator("timeframe")
    @classmethod
    def validate_timeframe(cls, value: str) -> str:
        value = value.strip()
        timeframe_to_seconds(value)
        return value

    @model_validator(mode="after")
    def validate_ohlc_relationships(self) -> "Candle":
        if self.high < self.low:
            raise ValueError("high must be greater than or equal to low")
        if self.high < self.open or self.high < self.close:
            raise ValueError("high must be greater than or equal to open and close")
        if self.low > self.open or self.low > self.close:
            raise ValueError("low must be less than or equal to open and close")
        return self