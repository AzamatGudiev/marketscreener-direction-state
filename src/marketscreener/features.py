"""Causal feature builder for a closed 64x1m window.

Participant 3 owns the shared window assembly and feature formulas used by
training (participant 4) and online inference (participant 5). Features use only
values inside the provided closed window — never labels, signal_barrier, or
bars after the window end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .common import MINUTE_MS, ValidationError
from .contracts import FEATURE_COLUMNS

LOOKBACK_STEPS = 64
FEATURE_SCHEMA_VERSION = "direction-features-v1"
INPUT_COLUMNS = tuple(FEATURE_COLUMNS)

# Ordered feature names. Keep in sync with manifests/feature-schema.json.
FEATURE_NAMES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_32",
    "mean_ret_1",
    "std_ret_1",
    "mean_range_pct",
    "mean_body_pct",
    "last_range_pct",
    "last_body_pct",
    "vol_ret_1",
    "vol_rel_mean",
    "rd_last",
    "rd_delta_1",
    "rd_delta_5",
    "rd_delta_10",
    "close_loc",
)


@dataclass(frozen=True)
class Candle:
    symbol: str
    timestamp: int
    rd_value: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    segment_id: str

    def as_feature_row(self) -> list[float]:
        return [self.rd_value, self.open, self.high, self.low, self.close, self.volume]


@dataclass(frozen=True)
class FeatureWindow:
    """Closed, contiguous lookback ending at window_end_timestamp."""

    symbol: str
    segment_id: str
    timestamps: tuple[int, ...]
    matrix: tuple[tuple[float, ...], ...]  # [lookback][6], oldest -> newest

    @property
    def window_start_timestamp(self) -> int:
        return self.timestamps[0]

    @property
    def window_end_timestamp(self) -> int:
        return self.timestamps[-1]

    @property
    def as_of_timestamp(self) -> int:
        """First moment when the last candle is closed (bar_open + 1m)."""
        return self.window_end_timestamp + MINUTE_MS


@dataclass(frozen=True)
class FeatureVector:
    names: tuple[str, ...]
    values: tuple[float, ...]
    schema_version: str = FEATURE_SCHEMA_VERSION

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.values, strict=True))


def _finite(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{field} must be a finite number")
    return float(value)


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0.0 or not math.isfinite(denominator) or not math.isfinite(numerator):
        return default
    result = numerator / denominator
    return result if math.isfinite(result) else default


def _close_return(closes: Sequence[float], lag: int) -> float:
    if lag <= 0 or lag >= len(closes):
        raise ValidationError(f"return lag must be in 1..{len(closes) - 1}")
    return _safe_div(closes[-1], closes[-1 - lag], default=1.0) - 1.0


def candle_from_mapping(row: Mapping[str, object]) -> Candle:
    try:
        return Candle(
            symbol=str(row["symbol"]).strip(),
            timestamp=int(row["timestamp"]),
            rd_value=_finite(float(row["rd_value"]), "rd_value"),
            open=_finite(float(row["open"]), "open"),
            high=_finite(float(row["high"]), "high"),
            low=_finite(float(row["low"]), "low"),
            close=_finite(float(row["close"]), "close"),
            volume=_finite(float(row["volume"]), "volume"),
            segment_id=str(row["segment_id"]).strip(),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid candle mapping: {exc}") from exc


def validate_ohlcv_row(row: Sequence[float]) -> None:
    if len(row) != 6:
        raise ValidationError("Each candle must have 6 values")
    rd, open_, high, low, close, volume = (_finite(float(v), "value") for v in row)
    if min(open_, high, low, close) <= 0:
        raise ValidationError("OHLC must be positive")
    if high < max(open_, low, close) or low > min(open_, high, close):
        raise ValidationError("Inconsistent OHLC bounds")
    if volume < 0:
        raise ValidationError("volume must be nonnegative")
    _ = rd  # rd may be negative; finiteness already checked


def assemble_window(candles: Sequence[Candle], *, lookback_steps: int = LOOKBACK_STEPS) -> FeatureWindow:
    """Build a READY window from closed candles of one instrument/segment.

    Candles must be sorted oldest -> newest, share symbol and segment_id, and
    form a contiguous minute grid. Gaps or segment changes are rejected.
    """
    if lookback_steps != LOOKBACK_STEPS:
        raise ValidationError(f"Only lookback_steps={LOOKBACK_STEPS} is supported")
    if len(candles) != lookback_steps:
        raise ValidationError(f"Window requires exactly {lookback_steps} closed candles")

    symbol = candles[0].symbol
    segment_id = candles[0].segment_id
    if not symbol or not segment_id:
        raise ValidationError("symbol and segment_id are required")

    timestamps: list[int] = []
    matrix: list[tuple[float, ...]] = []
    previous_ts: int | None = None
    for candle in candles:
        if candle.symbol != symbol:
            raise ValidationError("Window crosses instruments")
        if candle.segment_id != segment_id:
            raise ValidationError("Window crosses segment_id gap")
        if candle.timestamp < 0 or candle.timestamp % MINUTE_MS:
            raise ValidationError("timestamp must be on UTC minute grid")
        if previous_ts is not None:
            if candle.timestamp <= previous_ts:
                raise ValidationError("timestamps must be strictly increasing")
            if candle.timestamp - previous_ts != MINUTE_MS:
                raise ValidationError("Window contains a time gap")
        row = candle.as_feature_row()
        validate_ohlcv_row(row)
        timestamps.append(candle.timestamp)
        matrix.append(tuple(row))
        previous_ts = candle.timestamp

    return FeatureWindow(symbol, segment_id, tuple(timestamps), tuple(matrix))


def window_from_matrix(
    *,
    symbol: str,
    timestamps: Sequence[int],
    matrix: Sequence[Sequence[float]],
    segment_id: str = "",
    lookback_steps: int = LOOKBACK_STEPS,
) -> FeatureWindow:
    """Assemble a window from an already-ordered [64][6] matrix and timestamps."""
    if len(timestamps) != len(matrix):
        raise ValidationError("timestamps and matrix length mismatch")
    candles = []
    for ts, row in zip(timestamps, matrix, strict=True):
        if len(row) != 6:
            raise ValidationError("Each matrix row must have 6 columns")
        candles.append(
            Candle(
                symbol=symbol,
                timestamp=int(ts),
                rd_value=float(row[0]),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
                segment_id=segment_id or f"{symbol}:unknown",
            )
        )
    return assemble_window(candles, lookback_steps=lookback_steps)


def compute_features(window: FeatureWindow) -> FeatureVector:
    """Compute the versioned causal feature vector for one closed window."""
    if len(window.matrix) != LOOKBACK_STEPS:
        raise ValidationError("Feature computation requires a full READY window")

    closes = [row[4] for row in window.matrix]
    opens = [row[1] for row in window.matrix]
    highs = [row[2] for row in window.matrix]
    lows = [row[3] for row in window.matrix]
    volumes = [row[5] for row in window.matrix]
    rds = [row[0] for row in window.matrix]

    one_bar_returns = [
        _safe_div(closes[i], closes[i - 1], default=1.0) - 1.0 for i in range(1, len(closes))
    ]
    mean_ret = sum(one_bar_returns) / len(one_bar_returns)
    var = sum((value - mean_ret) ** 2 for value in one_bar_returns) / len(one_bar_returns)
    std_ret = math.sqrt(var) if var > 0 else 0.0

    range_pcts = [_safe_div(high - low, close) for high, low, close in zip(highs, lows, closes, strict=True)]
    body_pcts = [
        _safe_div(abs(close - open_), close) for open_, close in zip(opens, closes, strict=True)
    ]
    mean_volume = sum(volumes) / len(volumes)

    last_high, last_low, last_close = highs[-1], lows[-1], closes[-1]
    close_loc = 0.5 if last_high == last_low else _safe_div(last_close - last_low, last_high - last_low, default=0.5)

    values = (
        _close_return(closes, 1),
        _close_return(closes, 3),
        _close_return(closes, 5),
        _close_return(closes, 10),
        _close_return(closes, 20),
        _close_return(closes, 32),
        mean_ret,
        std_ret,
        sum(range_pcts) / len(range_pcts),
        sum(body_pcts) / len(body_pcts),
        range_pcts[-1],
        body_pcts[-1],
        _safe_div(volumes[-1], volumes[-2], default=1.0) - 1.0,
        _safe_div(volumes[-1], mean_volume, default=1.0) - 1.0,
        rds[-1],
        rds[-1] - rds[-2],
        rds[-1] - rds[-6],
        rds[-1] - rds[-11],
        close_loc,
    )
    if len(values) != len(FEATURE_NAMES):
        raise ValidationError("Internal feature name/value length mismatch")
    if any(not math.isfinite(value) for value in values):
        raise ValidationError("Feature vector contains non-finite values")
    return FeatureVector(FEATURE_NAMES, values, FEATURE_SCHEMA_VERSION)


def features_from_candles(candles: Sequence[Candle]) -> FeatureVector:
    return compute_features(assemble_window(candles))


def feature_order() -> list[str]:
    return list(FEATURE_NAMES)
