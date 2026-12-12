"""Verify the private replay against the selected model, without the dataset."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

from marketscreener.common import ValidationError, load_json, sha256_file
from marketscreener.model_bundle import TOLERANCE, load_bundle, predict_ready


def verify(root, expected_sha256=None):
    card = load_json(root / "manifests/model-card.json")
    replay = load_json(root / "artifacts/validation-replay.json")
    digest = sha256_file(root / "artifacts/model.joblib")
    if (replay["artifact_sha256"] != digest or card["artifact_sha256"] != digest
            or replay["data_origin"] != "market" or card["data_origin"] != "market"
            or replay["split"] != "validation" or replay["absolute_tolerance"] != TOLERANCE
            or not replay["examples"]):
        raise ValidationError("Need matching real validation replay, model and card")
    model = load_bundle(root=root, expected_sha256=expected_sha256)
    if any(card.get(k) != model.get(k) for k in ("model_version", "feature_schema_version",
                                                 "label_definition_version", "selected_candidate")):
        raise ValidationError("Model and card metadata disagree")
    for example in replay["examples"]:
        actual = predict_ready(model, example["request"], now_ms=example["now_ms"])
        expected = example["expected"]
        if actual.keys() != expected.keys():
            raise ValidationError("Prediction field set mismatch")
        for key in actual.keys() - {"probabilities", "confidence"}:
            if actual[key] != expected[key]:
                raise ValidationError(f"Different prediction field: {key}")
        for reference in (example["offline_probabilities"], expected["probabilities"]):
            if not all(math.isclose(p, q, rel_tol=0, abs_tol=TOLERANCE)
                       for p, q in zip(reference, actual["probabilities"], strict=True)):
                raise ValidationError("Probability mismatch")
        if not math.isclose(actual["confidence"], expected["confidence"], rel_tol=0, abs_tol=TOLERANCE):
            raise ValidationError("Confidence mismatch")
    return {"scope": "offline_vs_ready", "model_version": model["model_version"],
            "artifact_sha256": digest, "verified_windows": len(replay["examples"]),
            "absolute_tolerance": TOLERANCE}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", help="Digest confirmed with the model owner")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(ROOT, args.sha256), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
