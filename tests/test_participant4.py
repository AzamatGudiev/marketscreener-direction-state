"""Small synthetic training + replay. Never read market data or open a real test split."""

import copy
import csv
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from marketscreener.common import ValidationError, load_json, sha256_file, write_json

ENABLED = all(find_spec(name) is not None for name in (
    "numpy", "sklearn", "joblib", "threadpoolctl", "marketscreener.features", "marketscreener.baselines"
))
if ENABLED:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from marketscreener.experiments import choose
    from marketscreener.features import FEATURE_NAMES, compute_features, window_from_matrix
    from marketscreener.model_bundle import load_bundle, predict_ready
    from marketscreener.predict import batch_probabilities, export_predictions, generate
    from marketscreener.records import read_predictions
    from marketscreener.splits import SplitPlan
    from marketscreener.train import train
    from marketscreener.training_data import build_tables
    from scripts.participant4_demo import prepare_demo


@unittest.skipUnless(ENABLED, "Install requirements.txt and participant 3 for the model tests")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        prepare_demo(cls.root)
        cls.config = cls.root / "configs/training.json"
        cls.card = train(cls.root, cls.config, fixture=True)
        cls.bundle = load_bundle(root=cls.root, allow_fixture=True)
        cls.replay = load_json(cls.root / "artifacts/validation-replay.json")
        cls.tables = build_tables(cls.root / "data/derived/history.csv", cls.root / "data/derived/labels.csv",
                                  SplitPlan.load(cls.root / "configs/split.json"), ("train", "validation"))

    def test_feature_equality_and_pipeline_without_refit(self):
        table = self.tables["validation"]
        with patch.object(LogisticRegression, "fit", side_effect=AssertionError("refit")):
            for i, example in zip(table.references, self.replay["examples"], strict=True):
                item = example["request"]["items"][0]
                vector = compute_features(window_from_matrix(symbol=item["symbol"],
                                          timestamps=item["timestamps"], matrix=item["features"]))
                self.assertEqual(list(vector.names), self.bundle["feature_names"])
                np.testing.assert_array_equal(vector.values, table.x[i])
                single = predict_ready(self.bundle, example["request"], now_ms=example["now_ms"])
                self.assertEqual(single["prediction"], example["expected"]["prediction"])
                self.assertEqual(single["confidence"], max(single["probabilities"]))
                np.testing.assert_allclose(single["probabilities"], example["offline_probabilities"],
                                           rtol=0, atol=1e-10)
        self.assertEqual(list(self.bundle["pipeline"].classes_), [-1, 0, 1])

    def test_train_only_scaling_and_baselines(self):
        from marketscreener.experiments import _fit, _pipeline
        data = self.tables["train"]
        pipeline = _fit(_pipeline("logistic", load_json(self.config)), data.x, data.y)
        np.testing.assert_allclose(pipeline["scaler"].mean_, data.x.mean(axis=0), atol=1e-12)
        self.assertEqual(self.bundle["baselines"]["majority"]["class_counts"],
                         {str(c): int((data.y == c).sum()) for c in (-1, 0, 1)})
        self.assertEqual(self.bundle["baselines"]["rules"]["return_lag"], 10)
        self.assertEqual(self.card["train_probe"]["scope"], "train_only")
        self.assertIsNone(self.card["final_test_metrics"])
        with (self.root / "reports/participant-4/experiments.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r["selected"] == "True" for r in rows), 1)
        self.assertEqual(len(FEATURE_NAMES), 19)

    def test_identical_csv_on_reload_and_aligned_index(self):
        paths = generate(self.root, self.config, "validation", allow_fixture=True)
        t = self.tables["validation"]
        for name, path in paths.items():
            self.assertEqual(sha256_file(path), self.card["validation_csv_sha256"][name])
            self.assertEqual([row.key for row in read_predictions(path)], list(zip(t.symbols, t.timestamps)))

    def test_refusals_remain_on_the_index(self):
        table = copy.copy(self.tables["validation"])
        table.failures = {0: ("INVALID", "invalid_window"), 2: ("WARMUP", "gap")}
        probabilities = batch_probabilities(self.bundle, table)
        paths = export_predictions(self.root / "failure-check", "validation", self.bundle, table, probabilities)
        for key in ("model", "rules", "majority"):
            rows = list(read_predictions(paths[key]))
            self.assertEqual(len(rows), len(table.y))
            if key != "majority":
                self.assertIsNone(rows[0].prediction)
                self.assertEqual(rows[2].status, "WARMUP")
                self.assertEqual(rows[0].reason, "invalid_window")
            else:
                self.assertEqual(rows[0].status, "OK")

    def test_schema_hash_and_fixture_refusals(self):
        with self.assertRaises(ValidationError):
            load_bundle(root=self.root)
        with self.assertRaisesRegex(ValidationError, "SHA-256"):
            load_bundle(root=self.root, allow_fixture=True, expected_sha256="0" * 64)
        schema = self.root / "manifests/feature-schema.json"
        original = load_json(schema)
        try:
            changed = copy.deepcopy(original)
            changed["features"].reverse()
            write_json(schema, changed)
            with self.assertRaises(ValidationError):
                load_bundle(root=self.root, allow_fixture=True)
            changed = copy.deepcopy(original)
            changed["features"][0]["formula"] = "changed"
            write_json(schema, changed)
            with self.assertRaises(ValidationError):
                load_bundle(root=self.root, allow_fixture=True)
            changed = dict(original, status="frozen")
            write_json(schema, changed)
            load_bundle(root=self.root, allow_fixture=True)
        finally:
            write_json(schema, original)

    def test_stale_warmup_unclosed_nan_or_gap_never_return_a_class(self):
        example = self.replay["examples"][0]
        for offset in (-1, 120001):
            with self.assertRaises(ValidationError):
                predict_ready(self.bundle, example["request"], now_ms=example["now_ms"] + offset)
        for case in ("WARMUP", "NaN", "gap", "column_swap"):
            data = copy.deepcopy(example["request"])
            item = data["items"][0]
            if case == "WARMUP":
                item.update(state="WARMUP", reason="not_ready")
            elif case == "NaN":
                item["features"][0][0] = float("nan")
            elif case == "gap":
                item["timestamps"][0] -= 60000
                item["windowStartTimestamp"] = item["timestamps"][0]
            else:
                data["featureColumns"].reverse()
            with self.subTest(case=case), self.assertRaises(ValidationError):
                predict_ready(self.bundle, data, now_ms=example["now_ms"])

    def test_holdout_requires_release_before_loading_any_model(self):
        with patch("marketscreener.predict.load_bundle", side_effect=AssertionError("premature load")):
            with self.assertRaisesRegex(ValidationError, "requires --release"):
                generate(self.root, self.config, "test")
            with self.assertRaises(ValidationError):
                generate(self.root, self.config, "test", allow_fixture=True)
            manifest = self.root / "fixture-release.json"
            write_json(manifest, {"schema_version": "1.0.0", "purpose": "fixture_only"})
            with self.assertRaisesRegex(ValidationError, "fixture release"):
                generate(self.root, self.config, "test", manifest)
        self.assertFalse(any((self.root / "data/predictions").glob("test-*.csv")))

    def test_bad_release_version_is_rejected_before_holdout_features(self):
        release = {
            "model_version": "wrong-version", "feature_schema_version": self.bundle["feature_schema_version"],
            "label_definition_version": self.bundle["label_definition_version"],
            "baseline_versions": {"majority": "majority-v1", "rules": "rules-v1"},
            "artifacts": {"model_artifact": {"sha256": self.card["artifact_sha256"]}},
        }
        with patch("marketscreener.predict._check_release", return_value=release), \
                patch("marketscreener.predict.load_bundle", return_value=self.bundle), \
                patch("marketscreener.predict.build_tables", side_effect=AssertionError("premature access")):
            with self.assertRaisesRegex(ValidationError, "versions differ"):
                generate(self.root, self.config, "test", "mock-release.json")

    def test_failed_evaluation_preserves_last_good_handoff(self):
        files = [self.root / name for name in ("artifacts/model.joblib", "manifests/model-card.json",
                 "manifests/model-manifest.json", "data/predictions/validation-model.csv")]
        hashes = [sha256_file(p) for p in files]
        with patch("marketscreener.train.evaluate_suite", side_effect=ValidationError("invalid index")):
            with self.assertRaisesRegex(ValidationError, "invalid index"):
                train(self.root, self.config, fixture=True)
        self.assertEqual(hashes, [sha256_file(p) for p in files])

    def test_modified_input_is_rejected_before_predictions(self):
        config = load_json(self.config)
        config["history"] = "data/derived/changed.csv"
        (self.root / config["history"]).write_text("wrong history", encoding="utf-8")
        alternate = self.root / "configs/changed.json"
        write_json(alternate, config)
        with self.assertRaisesRegex(ValidationError, "history changed"):
            generate(self.root, alternate, "validation", allow_fixture=True)

    def test_quality_tie_prioritises_stability_without_using_runtime(self):
        first = {"macro_f1": .400, "switch_rate": .2, "use_rd": True, "algorithm": "LogisticRegression"}
        second = dict(first, macro_f1=.3995, switch_rate=.1, use_rd=False)
        self.assertIs(choose([first, second], .001), second)
        self.assertIs(choose([first, second], .0001), first)
