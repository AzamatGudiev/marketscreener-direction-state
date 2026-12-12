"""Versioned direction model, strict loader and shared batch/READY inference."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import (
    MAJORITY_VERSION, RULES_VERSION, MajorityBaseline, RulesBaseline, baselines_bundle_state,
)
from .common import CLASS_NAMES, CLASSES, ValidationError, load_json, sha256_file
from .contracts import FEATURE_COLUMNS, validate_request
from .features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, compute_features, window_from_matrix

ROOT = Path(__file__).resolve().parents[2]
LABEL_VERSION = "direction-labels-v1"
PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
BUNDLE_VERSION = "direction-bundle-v1"
TOLERANCE = 1e-10


def environment():
    return {"python": sys.version.split()[0], **{name: version(name) for name in PACKAGES}}


def fingerprint(document):
    """Changing draft to frozen alone does not change the mathematics."""
    content = {k: v for k, v in document.items() if k != "status"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def input_hashes(root, config):
    """Source CSV bytes are immutable. Hash JSON contents independent of Git line endings."""
    hashes = {k: sha256_file(root / config[k]) for k in ("history", "labels")}
    for k in ("split_config", "evaluation_config"):
        canonical = json.dumps(load_json(root / config[k]), sort_keys=True).encode()
        hashes[k] = hashlib.sha256(canonical).hexdigest()
    return hashes


def definitions(root):
    schema = load_json(root / "manifests/feature-schema.json")
    labels = load_json(root / "manifests/label-definition.json")
    if (schema["status"] not in ("draft", "frozen")
            or schema["version"] != FEATURE_SCHEMA_VERSION
            or schema["input_columns"] != FEATURE_COLUMNS or schema["lookback_steps"] != 64
            or tuple(item["name"] for item in schema["features"]) != FEATURE_NAMES
            or schema["normalization"]["fit_on"] != "train_only"
            or schema["available_information"] != "closed_input_window_only"):
        raise ValidationError("Feature schema, version or input order differs from shared features")
    if (labels["version"] != LABEL_VERSION or labels["status"] != "frozen"
            or labels["method"] != "fixed_horizon_return_and_persistence"
            or labels["horizon_bars"] != 10 or labels["persistence"]["fraction"] != 0.7
            or labels["deadband"]["parameters"]["fraction"] != 0.0005
            or labels["future_data_allowed_for_labels_only"] is not True
            or not set(labels["parameter_selection_splits"]) <= {"train", "validation"}):
        raise ValidationError("Incompatible frozen label definition")
    return {
        "bundle_version": BUNDLE_VERSION,
        "timeframe": "1m", "lookback_steps": 64, "input_columns": FEATURE_COLUMNS,
        "feature_names": list(FEATURE_NAMES), "class_order": list(CLASSES),
        "class_names": [CLASS_NAMES[k] for k in CLASSES],
        "feature_schema_version": schema["version"], "feature_definition_sha256": fingerprint(schema),
        "label_definition_version": labels["version"], "label_definition_sha256": fingerprint(labels),
    }


def selected_names(use_rd):
    return [name for name in FEATURE_NAMES if use_rd or not name.startswith("rd_")]


def model_inputs(values, names):
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES) or not np.isfinite(values).all():
        raise ValidationError("Invalid feature vector shape or non-finite value")
    if names == list(FEATURE_NAMES):
        return values
    return values[:, [FEATURE_NAMES.index(name) for name in names]]


def check_baselines(state):
    majority = MajorityBaseline.from_state(state["majority"])
    rules = RulesBaseline.from_state(state["rules"])
    rebuilt = baselines_bundle_state(majority, rules, feature_schema_version=FEATURE_SCHEMA_VERSION)
    if (any(state[k] != v for k, v in rebuilt.items())
            or majority.version != MAJORITY_VERSION or rules.version != RULES_VERSION
            or rules.to_state() != RulesBaseline().to_state()
            or set(majority.class_counts) != set(CLASSES) or min(majority.class_counts.values()) <= 0):
        raise ValidationError("Incompatible baseline versions, parameters or class order")
    counts = majority.class_counts
    chosen = max((0, -1, 1), key=counts.get)
    expected = [counts[k] / sum(counts.values()) for k in CLASSES]
    if majority.chosen_class != chosen or not np.allclose(majority.probabilities, expected, rtol=0, atol=1e-12):
        raise ValidationError("Majority state disagrees with training counts")


def load_bundle(path=None, *, root=ROOT, expected_sha256=None, allow_fixture=False):
    """Load a trusted team bundle. A hash checks integrity, not the sender's identity."""
    root = Path(root)
    path = Path(path) if path is not None else root / "artifacts/model.joblib"
    manifest = load_json(root / "manifests/model-manifest.json")
    expected = definitions(root)
    if (manifest["data_origin"] != "market"
            and not (allow_fixture and manifest["data_origin"] == "synthetic_fixture")):
        raise ValidationError("Only a real market model is allowed by default")
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValidationError("Manifest conflicts with local definitions")
    runtime = environment()
    recorded = manifest["environment"]
    if (runtime["python"].split(".")[:2] != recorded["python"].split(".")[:2]
            or any(runtime[name] != recorded[name] for name in PACKAGES)):
        raise ValidationError("Incompatible Python or ML dependencies, check requirements.txt")
    if not path.is_file() or not path.stat().st_size:
        raise ValidationError(f"Missing or empty model: {path}")
    digest = sha256_file(path)
    if digest != manifest["artifact_sha256"] or (expected_sha256 is not None and digest != expected_sha256):
        raise ValidationError("Model SHA-256 mismatch")
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise ValidationError(f"Cannot load model: {exc}") from exc
    if not isinstance(bundle, dict) or any(
        bundle.get(k) != v for k, v in manifest.items() if k != "artifact_sha256"
    ):
        raise ValidationError("Model does not match the manifest")
    model = bundle["pipeline"]
    names = bundle["selected_features"]
    if (names != selected_names(bundle["use_rd"]) or model.n_features_in_ != len(names)
            or tuple(model.classes_) != CLASSES or not bundle["model_version"]
            or type(model.steps[-1][1]).__name__ != bundle["algorithm"]):
        raise ValidationError("Model feature or class order mismatch")
    check_baselines(bundle["baselines"])
    return bundle


def predict_proba(bundle, values):
    """Apply the fitted pipeline. Both batch export and inference use this path."""
    inputs = model_inputs(values, bundle["selected_features"])
    probabilities = bundle["pipeline"].predict_proba(inputs)
    if (probabilities.shape != (len(values), 3) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
        raise ValidationError("Model produced invalid probabilities")
    return probabilities


def predict_ready(bundle, request, *, now_ms=None):
    """One validated, closed READY item. Caller handles refusals and transport."""
    checks = validate_request(request, now_ms=now_ms)
    if len(checks) != 1 or not checks[0]["inference_allowed"]:
        raise ValidationError("Expected exactly one fresh READY item")
    item = request["items"][0]
    window = window_from_matrix(symbol=item["symbol"], timestamps=item["timestamps"],
                                matrix=item["features"])
    vector = compute_features(window)
    if list(vector.names) != bundle["feature_names"] or vector.schema_version != bundle["feature_schema_version"]:
        raise ValidationError("Feature vector incompatible with the model")
    with threadpool_limits(limits=1):
        probs = predict_proba(bundle, np.asarray([vector.values]))[0].tolist()
    code = CLASSES[int(np.argmax(probs))]
    return {
        "symbol": window.symbol, "timeframe": "1m",
        "window_end_timestamp": window.window_end_timestamp, "as_of_timestamp": window.as_of_timestamp,
        "model_version": bundle["model_version"], "feature_schema_version": vector.schema_version,
        "label_definition_version": bundle["label_definition_version"],
        "prediction": code, "class_name": CLASS_NAMES[code],
        "probabilities": probs, "confidence": max(probs), "status": "OK", "reason": "",
    }
