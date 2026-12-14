"""Reference validation for the versioned internal test envelope."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .common import MINUTE_MS, ValidationError, require_int, utc_ms

FEATURE_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]


def validate_envelope(payload, *, now_ms=None):
    """Validate batch headers and identities before inference or delivery can begin."""
    if not isinstance(payload, dict):
        raise ValidationError("Request must be an object")
    required = {"schema_version", "timeframe", "lookbackSteps", "featureColumns", "generatedAt", "items"}
    if set(payload) != required:
        raise ValidationError(f"Request fields must be exactly {sorted(required)}")
    if payload["schema_version"] != "1.0.0" or payload["timeframe"] != "1m":
        raise ValidationError("Unsupported request schema or timeframe")
    if type(payload["lookbackSteps"]) is not int or payload["lookbackSteps"] != 64:
        raise ValidationError("lookbackSteps must be integer 64")
    if payload["featureColumns"] != FEATURE_COLUMNS:
        raise ValidationError("featureColumns order must be rd_value,open,high,low,close,volume")
    if not isinstance(payload["generatedAt"], str):
        raise ValidationError("generatedAt must be a UTC timestamp string")
    generated = utc_ms(payload["generatedAt"])
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else now_ms
    if generated > now_ms + 5000:
        raise ValidationError("generatedAt is in the future")
    if not isinstance(payload["items"], list) or not payload["items"]:
        raise ValidationError("items must be a nonempty array")
    seen = set()
    for item in payload["items"]:
        if not isinstance(item, dict):
            raise ValidationError("Each item must be an object")
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
            raise ValidationError("Item symbol must be a nonempty unpadded string")
        # Invalid bounds still get a per-window INVALID response; they may be unhashable.
        key = symbol, repr(item.get("windowEndTimestamp"))
        if key in seen:
            raise ValidationError("Duplicate symbol/window in request")
        seen.add(key)
    return generated, now_ms


def validate_request(payload, *, now_ms=None, max_age_ms=120_000):
    generated, now_ms = validate_envelope(payload, now_ms=now_ms)
    results = []
    fields = {"symbol", "state", "reason", "pointsCount", "windowStartTimestamp", "windowEndTimestamp", "timestamps", "features"}
    for item in payload["items"]:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValidationError(f"Item fields must be exactly {sorted(fields)}")
        if item["state"] not in ("READY", "WARMUP", "STALE", "INVALID") or not isinstance(item["reason"], str):
            raise ValidationError("Invalid input state or reason")
        if not isinstance(item["timestamps"], list) or not isinstance(item["features"], list):
            raise ValidationError("timestamps and features must be arrays")
        count = require_int(item["pointsCount"], "pointsCount")
        if not 0 <= count <= 64 or count != len(item["features"]) or count != len(item["timestamps"]):
            raise ValidationError("pointsCount must match timestamps/features and be within 0..64")
        timestamps = [require_int(ts, "timestamps") for ts in item["timestamps"]]
        if any(ts < 0 or ts % MINUTE_MS for ts in timestamps):
            raise ValidationError("Source timestamps must be on the UTC minute grid")
        if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValidationError("Source timestamps must be ordered and unique")
        start = item["windowStartTimestamp"]
        end = item["windowEndTimestamp"]
        if count:
            if type(start) is not int or type(end) is not int or (start, end) != (timestamps[0], timestamps[-1]):
                raise ValidationError("Window bounds must match the actual first/last source timestamps")
        elif start is not None or end is not None:
            raise ValidationError("Empty input requires null window bounds")
        for row in item["features"]:
            if not isinstance(row, list) or len(row) != 6:
                raise ValidationError("Each feature row must contain exactly 6 values")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row):
                raise ValidationError("Feature values must be finite numbers")
            rd, op, hi, lo, cl, volume = row
            if min(op, hi, lo, cl) <= 0 or hi < max(op, lo, cl) or lo > min(op, hi, cl) or volume < 0:
                raise ValidationError("Invalid OHLCV values")
        status = item["state"]
        if status == "READY":
            if count != 64:
                raise ValidationError("READY requires 64 observed candles")
            if any(b - a != MINUTE_MS for a, b in zip(timestamps, timestamps[1:])):
                raise ValidationError("READY window contains a time gap")
            ready_at = end + MINUTE_MS
            if generated < ready_at or now_ms < ready_at:
                raise ValidationError("Last candle is not closed at generatedAt/forecast time")
            if now_ms - ready_at > max_age_ms or now_ms - generated > max_age_ms:
                status = "STALE"
        elif not item["reason"]:
            raise ValidationError("Non-READY input requires an explicit reason")
        results.append({"symbol": item["symbol"], "window_end_timestamp": end,
                        "status": status, "inference_allowed": status == "READY"})
    return results
