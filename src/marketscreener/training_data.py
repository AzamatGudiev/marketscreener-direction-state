"""Join the two sorted participant-2 streams and compute causal model inputs."""

from __future__ import annotations

import csv
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .common import MINUTE_MS, ValidationError
from .features import (
    FEATURE_NAMES, FEATURE_SCHEMA_VERSION, INPUT_COLUMNS, LOOKBACK_STEPS,
    FeatureWindow, compute_features, validate_ohlcv_row,
)
from .records import read_labels
from .splits import SplitPlan

HISTORY_COLUMNS = ("symbol", "timestamp", *INPUT_COLUMNS, "segment_id")
HORIZON_BARS = 10  # frozen direction-labels-v1


@dataclass
class Table:
    x: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray
    symbols: np.ndarray
    short_history: np.ndarray
    low_activity: np.ndarray
    failures: dict[int, tuple[str, str]] = field(default_factory=dict)
    references: dict[int, FeatureWindow] = field(default_factory=dict)


def _batches(history, labels, plan, splits):
    """Validate keys globally. Pass only requested periods plus their warmup."""
    ranges = [plan.intervals[name] for name in splits]
    warmup = (LOOKBACK_STEPS - 1) * MINUTE_MS
    previous_symbol = previous_segment = previous_ts = None
    age = 0
    batch = []
    with history.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != HISTORY_COLUMNS:
            raise ValidationError(f"{history}: expected header {HISTORY_COLUMNS}")
        pairs = zip_longest(reader, read_labels(labels))
        for line, (row, record) in enumerate(pairs, 2):
            if row is None or record is None:
                raise ValidationError(f"Different history and labels lengths at row {line}")
            symbol, ts, segment = record.symbol, record.timestamp, record.segment_id
            # read_labels already enforces a strictly increasing minute-grid key.
            if (len(row) != len(HISTORY_COLUMNS) or row[0] != symbol or row[1] != str(ts)
                    or row[-1] != segment or segment != segment.strip()):
                raise ValidationError(f"History/label key or segment mismatch at row {line}")
            if symbol != previous_symbol and batch:
                yield previous_symbol, batch
                batch = []
            if (symbol != previous_symbol or segment != previous_segment
                    or ts != previous_ts + MINUTE_MS):
                age = 0
            age += 1
            previous_symbol, previous_segment, previous_ts = symbol, segment, ts
            as_of = ts + MINUTE_MS
            if not any(start - warmup <= as_of < end for start, end in ranges):
                continue
            if (record.eligible and record.label_available_timestamp !=
                    as_of + HORIZON_BARS * MINUTE_MS):
                raise ValidationError(f"Unexpected v1 label availability at {record.key}")
            split = next((name for name in splits if plan.reason(record, name) is None), None)
            # Warmup rows supply history only. Never return holdout targets.
            target = record.label if split in ("train", "validation") else 0
            batch.append((ts, segment, split, target, age, row[2:-1]))
    if batch:
        yield previous_symbol, batch


def _symbol_tables(symbol, batch):
    """One bounded job per symbol. Each candle is validated just once."""
    sizes = {}
    for _, _, split, *_ in batch:
        if split:
            sizes[split] = sizes.get(split, 0) + 1
    tables = {}
    for split, size in sizes.items():
        symbols = np.empty(size, dtype=object)
        symbols.fill(symbol)  # Share one string across all rows before sending to the parent.
        tables[split] = Table(np.zeros((size, len(FEATURE_NAMES))), np.empty(size, np.int8),
                              np.empty(size, np.int64), symbols,
                              np.empty(size, bool), np.zeros(size, bool))
    positions = dict.fromkeys(sizes, 0)
    times = deque(maxlen=LOOKBACK_STEPS)
    matrix = deque(maxlen=LOOKBACK_STEPS)
    previous_segment = previous_ts = None
    for ts, segment, split, label, age, values in batch:
        if segment != previous_segment or ts != previous_ts + MINUTE_MS:
            times.clear()
            matrix.clear()
            failure = ("WARMUP", "insufficient_contiguous_history")
        previous_segment, previous_ts = segment, ts
        try:
            candle = tuple(map(float, values))
            validate_ohlcv_row(candle)
            times.append(ts)
            matrix.append(candle)
        except (ValueError, OverflowError):
            times.clear()
            matrix.clear()
            failure = ("INVALID", "invalid_ohlcv_or_rd")
        if not split:
            continue
        table = tables[split]
        index = positions[split]
        positions[split] += 1
        table.timestamps[index] = ts
        table.y[index] = label
        table.short_history[index] = age <= 128
        table.low_activity[index] = bool(matrix) and matrix[-1][-1] == 0
        if len(matrix) < LOOKBACK_STEPS:
            table.failures[index] = failure
        else:
            # Same guarantees as assemble_window, maintained incrementally above.
            window = FeatureWindow(symbol, segment, tuple(times), tuple(matrix))
            try:
                vector = compute_features(window)
            except (ValidationError, ArithmeticError):
                table.failures[index] = ("INVALID", "invalid_features")
            else:
                if vector.names != FEATURE_NAMES or vector.schema_version != FEATURE_SCHEMA_VERSION:
                    raise ValidationError("Feature version or order changed")
                table.x[index] = vector.values
                if len(table.references) < 3:
                    table.references[index] = window
        if split == "train" and index in table.failures:
            raise ValidationError(f"Eligible train key {(symbol, ts)}: {table.failures[index][1]}")
    return tables


def _compute(batches, workers):
    if workers == 1:
        for args in batches:
            yield _symbol_tables(*args)
        return
    # Executor.map on Python 3.12 would eagerly queue every CSV row.
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for args in batches:
            pending.append(pool.submit(_symbol_tables, *args))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _combine(parts):
    columns = ("x", "y", "timestamps", "symbols", "short_history", "low_activity")
    result = Table(*(np.concatenate([getattr(part, col) for part in parts]) for col in columns))
    offset = 0
    extra = {}
    for part in parts:
        end = offset + len(part.y)
        result.symbols[offset:end] = sys.intern(part.symbols[0])
        result.failures.update((offset + i, value) for i, value in part.failures.items())
        if len(result.references) < 3 and part.references:
            first = next(iter(part.references))
            result.references[offset + first] = part.references[first]
            extra.update((offset + i, w) for i, w in part.references.items() if i != first)
        offset = end
    for index, window in extra.items():
        if len(result.references) == 3:
            break
        result.references[index] = window
    result.references = dict(sorted(result.references.items()))
    return result


def build_tables(history: Path, labels: Path, plan: SplitPlan, splits: tuple[str, ...],
                 *, workers: int = 1) -> dict[str, Table]:
    """Use only the official eligible index. Holdout is a separate inference job."""
    if (not splits or len(set(splits)) != len(splits) or not set(splits) <= set(plan.intervals)
            or ("test" in splits and len(splits) != 1)):
        raise ValidationError("Choose train/validation or test alone")
    if type(workers) is not int or workers < 1:
        raise ValidationError("workers must be a positive integer")
    if plan.bar_interval_ms != MINUTE_MS or plan.lookback_steps != LOOKBACK_STEPS:
        raise ValidationError("Expected 64 one-minute candles")
    parts = {split: [] for split in splits}
    batches = _batches(Path(history), Path(labels), plan, splits)
    for tables in _compute(batches, workers):
        for split, part in tables.items():
            parts[split].append(part)
    result = {}
    for split in splits:
        if not parts[split]:
            raise ValidationError(f"No eligible examples in {split}")
        result[split] = _combine(parts.pop(split))
    return result
