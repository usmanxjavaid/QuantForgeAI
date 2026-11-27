"""Shared utilities for fixed-duration market-data timeframes."""
import re

_TIMEFRAME_PATTERN = re.compile(r"^(?P<count>[1-9]\d*)(?P<unit>[smhdw])$")
_UNIT_SECONDS = {
    "s": 1,
    "m": 60,
    "h": 60 * 60,
    "d": 24 * 60 * 60,
    "w": 7 * 24 * 60 * 60,
}
SECONDS_PER_YEAR = 365 * 24 * 60 * 60


def timeframe_to_seconds(timeframe: str) -> int:
    """Convert a fixed-duration CCXT-style timeframe to seconds.

    Calendar months are intentionally unsupported because their duration
    varies. Exchanges may support only a subset of otherwise valid intervals.
    """
    if not isinstance(timeframe, str):
        raise ValueError("timeframe must be a string")

    match = _TIMEFRAME_PATTERN.fullmatch(timeframe.strip())
    if match is None:
        raise ValueError(
            f"Invalid fixed-duration timeframe: {timeframe!r}. "
            "Use a positive integer followed by s, m, h, d or w."
        )

    count = int(match.group("count"))
    seconds = count * _UNIT_SECONDS[match.group("unit")]
    if seconds <= 0:
        raise ValueError("timeframe duration must be positive")
    return seconds


def periods_per_year(timeframe: str) -> int:
    """Estimate the number of timeframe periods in a 365-day year."""
    seconds = timeframe_to_seconds(timeframe)
    return max(1, SECONDS_PER_YEAR // seconds)