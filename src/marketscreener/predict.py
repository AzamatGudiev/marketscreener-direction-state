"""Export three aligned CSVs. Never fit a model or read holdout outcomes here."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import MajorityBaseline, RulesBaseline
from .common import CLASSES, ValidationError, iso_ms, load_json, sha256_file, write_json
from .contracts import FEATURE_COLUMNS
from .features import FEATURE_NAMES, compute_features, window_from_matrix
from .model_bundle import ROOT, TOLERANCE, input_hashes, load_bundle, predict_proba, predict_ready
from .records import PREDICTION_COLUMNS
from .release import verify_release
from .splits import SplitPlan
from .training_data import build_tables


def _request(window):
    return {
        "schema_version": "1.0.0", "timeframe": "1m", "lookbackSteps": 64,
        "featureColumns": FEATURE_COLUMNS, "generatedAt": iso_ms(window.as_of_timestamp),
        "items": [{
            "symbol": window.symbol, "state": "READY", "reason": "", "pointsCount": 64,
            "windowStartTimestamp": window.window_start_timestamp,
            "windowEndTimestamp": window.window_end_timestamp,
            "timestamps": list(window.timestamps), "features": [list(row) for row in window.matrix],
        }],
    }


def check_replay(bundle, table, probabilities):
    """Compare single-item inference with the actual offline batch, after reload."""
    examples = []
    for i, window in table.references.items():
        request = _request(window)
        item = request["items"][0]
        online = compute_features(window_from_matrix(symbol=item["symbol"], timestamps=item["timestamps"],
                                                     matrix=item["features"]))
        if not np.array_equal(online.values, table.x[i]):
            raise ValidationError("Batch and READY feature values disagree")
        single = predict_ready(bundle, request, now_ms=window.as_of_timestamp)
        if (single["prediction"] != CLASSES[int(np.argmax(probabilities[i]))]
                or not np.allclose(single["probabilities"], probabilities[i], atol=TOLERANCE, rtol=0)):
            raise ValidationError("Batch and READY predictions disagree")
        examples.append({"request": request, "now_ms": window.as_of_timestamp,
                         "expected": single, "offline_probabilities": probabilities[i].tolist()})
    if not examples:
        raise ValidationError("No READY windows for offline comparison")
    return {"data_origin": bundle["data_origin"], "absolute_tolerance": TOLERANCE,
            "split": "validation", "examples": examples}


def batch_probabilities(bundle, table):
    """Never infer on zero placeholders used for failed windows."""
    output = np.full((len(table.x), 3), np.nan)
    ok = np.ones(len(output), dtype=bool)
    ok[list(table.failures)] = False
    for start in range(0, len(ok), 65536):
        batch = slice(start, start + 65536)
        mask = ok[batch]
        if mask.any():
            output[batch][mask] = predict_proba(bundle, table.x[batch][mask])
    return output


def export_predictions(directory, split, bundle, table, probabilities):
    state = bundle["baselines"]
    majority = MajorityBaseline.from_state(state["majority"]).predict()
    rules = RulesBaseline.from_state(state["rules"])
    lag = FEATURE_NAMES.index(f"ret_{rules.return_lag}")
    schema = bundle["feature_schema_version"]
    paths = {name: directory / f"{split}-{name}.csv" for name in ("model", "majority", "rules")}
    directory.mkdir(parents=True, exist_ok=True)
    predicted = np.argmax(probabilities, axis=1)
    with TemporaryDirectory(dir=directory) as tmp:
        with ExitStack() as stack:
            writers = {}
            for name, path in paths.items():
                stream = stack.enter_context((Path(tmp) / path.name).open("w", encoding="utf-8", newline=""))
                writers[name] = csv.writer(stream)
                writers[name].writerow(PREDICTION_COLUMNS)
            for i, (symbol, ts) in enumerate(zip(table.symbols, table.timestamps, strict=True)):
                key = (symbol, int(ts))
                writers["majority"].writerow((*key, majority.method_version, schema, "OK",
                                              majority.prediction, *majority.probabilities, majority.reason))
                if i in table.failures:
                    status, reason = table.failures[i]
                    for name, version in (("rules", rules.version), ("model", bundle["model_version"])):
                        writers[name].writerow((*key, version, schema, status, "", "", "", "", reason))
                    continue
                rule = rules.predict_from_return(float(table.x[i, lag]))
                writers["rules"].writerow((*key, rule.method_version, schema, "OK",
                                           rule.prediction, *rule.probabilities, rule.reason))
                writers["model"].writerow((*key, bundle["model_version"], schema, "OK",
                                           CLASSES[predicted[i]], *probabilities[i].tolist(), ""))
        for path in paths.values():
            (Path(tmp) / path.name).replace(path)
    return paths


def _check_release(root, release, config):
    if not release:
        raise ValidationError("Test requires --release from the team lead")
    frozen = verify_release(root, release)
    paths = {"labels": config["labels"], "model_artifact": f'{config["model_directory"]}/model.joblib',
             "label_definition": "manifests/label-definition.json", "feature_schema": "manifests/feature-schema.json"}
    for role, name in paths.items():
        if (root / frozen["artifacts"][role]["path"]).resolve() != (root / name).resolve():
            raise ValidationError(f"Different {role} path from release")
    return frozen


def generate(root, config_path, split, release=None, *, allow_fixture=False):
    root, config_path = Path(root), Path(config_path)
    config = load_json(config_path)
    if split not in ("validation", "test"):
        raise ValidationError("Expected validation or test")
    if split == "test" and (allow_fixture or config_path.resolve() != (root / "configs/training.json").resolve()):
        raise ValidationError("Test requires the frozen team configuration and real data")
    frozen = _check_release(root, release, config) if split == "test" else None
    artifact = root / config["model_directory"] / "model.joblib"
    bundle = load_bundle(artifact, root=root, allow_fixture=allow_fixture,
                         expected_sha256=frozen["artifacts"]["model_artifact"]["sha256"] if frozen else None)
    if frozen:
        versions = {k: bundle["baselines"][k]["version"] for k in ("majority", "rules")}
        if (versions != frozen["baseline_versions"]
                or any(bundle[k] != frozen[k] for k in ("feature_schema_version", "label_definition_version",
                                                       "model_version"))):
            raise ValidationError("Release and bundle versions differ")
    for key, digest in input_hashes(root, config).items():
        if digest != bundle["input_sha256"][key]:
            raise ValidationError(f"{key} changed since model selection")
    plan = SplitPlan.load(root / config["split_config"])
    table = build_tables(root / config["history"], root / config["labels"], plan, (split,),
                         workers=config["workers"])[split]
    with threadpool_limits(limits=config["workers"]):
        probabilities = batch_probabilities(bundle, table)
    if split == "validation":
        replay = check_replay(bundle, table, probabilities)
        replay["artifact_sha256"] = sha256_file(artifact)
        write_json(artifact.parent / "validation-replay.json", replay)
    return export_predictions(root / config["prediction_directory"], split, bundle, table, probabilities)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--release", type=Path, help="Verified real release, mandatory for test")
    args = parser.parse_args(argv)
    try:
        paths = generate(ROOT, args.config, args.split, args.release)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    for name, path in paths.items():
        print(name, path)


if __name__ == "__main__":
    main()
