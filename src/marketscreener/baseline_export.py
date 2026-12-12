"""Export majority/rules prediction CSVs for an official temporal split.

Participant 3 can verify baselines on validation without training the main model.
Participant 4 may reuse the same exporter or regenerate with the shared baselines.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

from .baselines import MajorityBaseline, RulesBaseline
from .common import ValidationError, load_json, write_json
from .features import FEATURE_SCHEMA_VERSION, Candle, assemble_window, compute_features
from .records import PREDICTION_COLUMNS, read_labels
from .splits import SplitPlan

HISTORY_COLUMNS = (
    "symbol",
    "timestamp",
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "segment_id",
)


def _prediction_row(
    *,
    symbol: str,
    timestamp: int,
    model_version: str,
    feature_schema_version: str,
    status: str,
    prediction: int | None,
    probabilities: tuple[float, float, float] | None,
    reason: str,
) -> list[object]:
    if status == "OK":
        assert prediction is not None and probabilities is not None
        return [
            symbol,
            timestamp,
            model_version,
            feature_schema_version,
            status,
            prediction,
            probabilities[0],
            probabilities[1],
            probabilities[2],
            reason,
        ]
    return [
        symbol,
        timestamp,
        model_version,
        feature_schema_version,
        status,
        "",
        "",
        "",
        "",
        reason,
    ]


def load_split_keys(labels_path: Path, split_config: Path, split: str) -> dict[tuple[str, int], str]:
    """Map eligible (symbol, timestamp) -> segment_id for one split."""
    plan = SplitPlan.load(split_config)
    keys: dict[tuple[str, int], str] = {}
    for record in read_labels(labels_path):
        if plan.reason(record, split) is None:
            keys[(record.symbol, record.timestamp)] = record.segment_id
    if not keys:
        raise ValidationError(f"No eligible examples in split {split}")
    return keys


def export_majority_csv(
    *,
    keys: dict[tuple[str, int], str],
    majority: MajorityBaseline,
    feature_schema_version: str,
    output: Path,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    prediction = majority.predict()
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(PREDICTION_COLUMNS)
        for symbol, timestamp in sorted(keys):
            writer.writerow(
                _prediction_row(
                    symbol=symbol,
                    timestamp=timestamp,
                    model_version=majority.version,
                    feature_schema_version=feature_schema_version,
                    status="OK",
                    prediction=prediction.prediction,
                    probabilities=prediction.probabilities,
                    reason=prediction.reason,
                )
            )
    temporary.replace(output)
    return len(keys)


def export_rules_csv(
    *,
    history_path: Path,
    keys: dict[tuple[str, int], str],
    rules: RulesBaseline,
    feature_schema_version: str,
    output: Path,
) -> dict[str, int]:
    """Stream history once and emit rules predictions for requested keys."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    remaining = set(keys)
    buffers: dict[str, deque[Candle]] = {}
    written = 0
    missing_history = 0
    invalid_window = 0

    with temporary.open("w", encoding="utf-8", newline="") as out_stream, history_path.open(
        encoding="utf-8-sig", newline=""
    ) as in_stream:
        writer = csv.writer(out_stream)
        writer.writerow(PREDICTION_COLUMNS)
        reader = csv.DictReader(in_stream)
        if tuple(reader.fieldnames or ()) != HISTORY_COLUMNS:
            raise ValidationError(f"{history_path}: expected history header {HISTORY_COLUMNS}")

        emitted: dict[tuple[str, int], list[object]] = {}
        for row in reader:
            symbol = row["symbol"]
            timestamp = int(row["timestamp"])
            segment_id = row["segment_id"]
            candle = Candle(
                symbol=symbol,
                timestamp=timestamp,
                rd_value=float(row["rd_value"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                segment_id=segment_id,
            )
            bucket = buffers.get(segment_id)
            if bucket is None:
                bucket = deque(maxlen=64)
                buffers[segment_id] = bucket
            bucket.append(candle)

            key = (symbol, timestamp)
            if key not in remaining:
                continue
            if keys[key] != segment_id:
                emitted[key] = _prediction_row(
                    symbol=symbol,
                    timestamp=timestamp,
                    model_version=rules.version,
                    feature_schema_version=feature_schema_version,
                    status="INVALID",
                    prediction=None,
                    probabilities=None,
                    reason="segment_mismatch_vs_labels",
                )
                invalid_window += 1
                remaining.remove(key)
                continue
            if len(bucket) < 64:
                emitted[key] = _prediction_row(
                    symbol=symbol,
                    timestamp=timestamp,
                    model_version=rules.version,
                    feature_schema_version=feature_schema_version,
                    status="WARMUP",
                    prediction=None,
                    probabilities=None,
                    reason="insufficient_history_in_stream",
                )
                missing_history += 1
                remaining.remove(key)
                continue
            try:
                window = assemble_window(list(bucket))
                pred = rules.predict_window(window)
                emitted[key] = _prediction_row(
                    symbol=symbol,
                    timestamp=timestamp,
                    model_version=rules.version,
                    feature_schema_version=feature_schema_version,
                    status="OK",
                    prediction=pred.prediction,
                    probabilities=pred.probabilities,
                    reason=pred.reason,
                )
            except ValidationError as exc:
                emitted[key] = _prediction_row(
                    symbol=symbol,
                    timestamp=timestamp,
                    model_version=rules.version,
                    feature_schema_version=feature_schema_version,
                    status="INVALID",
                    prediction=None,
                    probabilities=None,
                    reason=str(exc),
                )
                invalid_window += 1
            remaining.remove(key)

        for key in sorted(remaining):
            symbol, timestamp = key
            emitted[key] = _prediction_row(
                symbol=symbol,
                timestamp=timestamp,
                model_version=rules.version,
                feature_schema_version=feature_schema_version,
                status="ERROR",
                prediction=None,
                probabilities=None,
                reason="missing_history_row",
            )
            missing_history += 1

        for key in sorted(emitted):
            writer.writerow(emitted[key])
            written += 1

    temporary.replace(output)
    return {
        "written": written,
        "missing_history": missing_history,
        "invalid_window": invalid_window,
        "ok": written - missing_history - invalid_window,
    }


def build_reference_vector(history_path: Path, symbol: str, window_end_timestamp: int) -> dict:
    """Build one reproducible feature vector for participant 5 handoff."""
    buffer: deque[Candle] = deque()
    with history_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["symbol"] < symbol:
                continue
            if row["symbol"] > symbol:
                break
            ts = int(row["timestamp"])
            if ts > window_end_timestamp:
                break
            candle = Candle(
                symbol=symbol,
                timestamp=ts,
                rd_value=float(row["rd_value"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                segment_id=row["segment_id"],
            )
            if buffer and (
                buffer[-1].segment_id != candle.segment_id
                or candle.timestamp - buffer[-1].timestamp != 60_000
            ):
                buffer.clear()
            buffer.append(candle)
            while len(buffer) > 64:
                buffer.popleft()
            if ts == window_end_timestamp:
                break

    if len(buffer) != 64 or buffer[-1].timestamp != window_end_timestamp:
        raise ValidationError("Could not assemble reference window from history")
    window = assemble_window(list(buffer))
    features = compute_features(window)
    return {
        "symbol": window.symbol,
        "segment_id": window.segment_id,
        "window_start_timestamp": window.window_start_timestamp,
        "window_end_timestamp": window.window_end_timestamp,
        "as_of_timestamp": window.as_of_timestamp,
        "feature_schema_version": features.schema_version,
        "feature_names": list(features.names),
        "feature_values": list(features.values),
        "input_matrix": [list(row) for row in window.matrix],
        "timestamps": list(window.timestamps),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export participant 3 baseline predictions")
    parser.add_argument("--labels", type=Path, default=Path("data/derived/labels.csv"))
    parser.add_argument("--history", type=Path, default=Path("data/derived/history.csv"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/split.json"))
    parser.add_argument("--baseline-params", type=Path, default=Path("manifests/baseline-params.json"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation",
                        help="Development splits only; final test requires a frozen release")
    parser.add_argument("--output-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument("--reference-output", type=Path, default=Path("data/derived/feature-reference.json"))
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args(argv)

    params = load_json(args.baseline_params)
    majority = MajorityBaseline.from_state(params["majority"])
    rules = RulesBaseline.from_state(params["rules"])
    schema = str(params.get("feature_schema_version", FEATURE_SCHEMA_VERSION))

    keys = load_split_keys(args.labels, args.split_config, args.split)
    majority_path = args.output_dir / f"{args.split}-majority.csv"
    rules_path = args.output_dir / f"{args.split}-rules.csv"

    majority_n = export_majority_csv(
        keys=keys,
        majority=majority,
        feature_schema_version=schema,
        output=majority_path,
    )
    rules_stats = export_rules_csv(
        history_path=args.history,
        keys=keys,
        rules=rules,
        feature_schema_version=schema,
        output=rules_path,
    )

    reference = None
    if not args.skip_reference:
        # First validation key in sorted order gives a stable handoff example.
        symbol, timestamp = sorted(keys)[0]
        reference = build_reference_vector(args.history, symbol, timestamp)
        args.reference_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.reference_output, reference)

    summary = {
        "split": args.split,
        "eligible_keys": len(keys),
        "majority_csv": str(majority_path),
        "rules_csv": str(rules_path),
        "majority_rows": majority_n,
        "rules_stats": rules_stats,
        "reference_vector": str(args.reference_output) if reference else None,
        "majority_class": majority.chosen_class,
        "rules": rules.to_state(),
    }
    write_json(args.output_dir / f"{args.split}-baseline-export.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
