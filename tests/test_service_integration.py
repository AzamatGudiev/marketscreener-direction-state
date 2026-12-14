"""End to end: real candles -> shared features -> participant 4 model -> service -> test receiver.

Needs files that stay outside Git: ML packages from requirements.txt,
src/marketscreener/model_bundle.py (participant 4), artifacts/model.joblib,
artifacts/validation-replay.json and data/derived/history.csv (participant 2).
Optional: data/predictions/validation-model.csv for the comparison with the offline CSV.
Without the required files the tests are skipped and reports/service-integration.json
is left untouched. The report gets passed=true only when every scenario passed.
"""

import copy
import csv
import http.client
import importlib.util
import json
import math
import platform
import shutil
import subprocess
import tempfile
import threading
import unittest
import uuid
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path

from marketscreener.common import ValidationError, iso_ms, load_json, sha256_file, utc_ms, utc_now, write_json
from marketscreener.receiver import LocalReceiver
from marketscreener.service import Service, load_model, make_handler

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/service-integration.json"
MODEL = ROOT / "artifacts/model.joblib"
REPLAY = ROOT / "artifacts/validation-replay.json"
HISTORY = ROOT / "data/derived/history.csv"
OFFLINE_CSV = ROOT / "data/predictions/validation-model.csv"
TOLERANCE = 1e-10  # same absolute tolerance as participant 4's offline_vs_ready check
DATASET_WINDOWS = 20
COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
SCENARIOS = ["replay_windows_match_offline", "dataset_windows_match_offline", "http_end_to_end",
             "receiver_no_duplicates_after_restart", "stale_window", "warmup_window",
             "time_gap", "missing_candle", "nan_and_wrong_shape", "swapped_columns",
             "missing_or_broken_model"]


def missing_requirement():
    for module in ("numpy", "sklearn", "joblib", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            return f"package {module} is not installed"
    for path in (ROOT / "src/marketscreener/model_bundle.py", MODEL, REPLAY, HISTORY):
        if not path.is_file():
            return f"missing {path.relative_to(ROOT)}"
    return None


SKIP_REASON = missing_requirement()


def make_request(symbol, rows):
    """Internal envelope for one closed READY window built from real source rows."""
    end = int(rows[-1]["timestamp"])
    return {"schema_version": "1.0.0", "timeframe": "1m", "lookbackSteps": 64,
            "featureColumns": COLUMNS, "generatedAt": iso_ms(end + 60000),
            "items": [{"symbol": symbol, "state": "READY", "reason": "", "pointsCount": len(rows),
                       "windowStartTimestamp": int(rows[0]["timestamp"]), "windowEndTimestamp": end,
                       "timestamps": [int(row["timestamp"]) for row in rows],
                       "features": [[float(row[c]) for c in COLUMNS] for row in rows]}]}


def offline_reference():
    """(symbol, {window_end: probabilities}) for the first symbol of the offline CSV, if present."""
    if not OFFLINE_CSV.is_file():
        return None, {}
    symbol, reference = None, {}
    with OFFLINE_CSV.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            symbol = symbol or row["symbol"]
            if row["symbol"] != symbol:
                break
            if row["status"] == "OK":
                reference[int(row["timestamp"])] = [float(row[k]) for k in ("p_sell_hold", "p_neutral", "p_buy_hold")]
    return symbol, reference


def dataset_windows(count, symbol=None, allowed_ends=None):
    """Up to `count` validation windows of one symbol from history.csv, at least 97 min apart."""
    split = load_json(ROOT / "configs/split.json")["validation"]
    start, stop = utc_ms(split["start"]) + 10 * 60000, utc_ms(split["end"])
    windows, buffer, next_end = [], deque(maxlen=64), start
    with HISTORY.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            symbol = symbol or row["symbol"]
            if row["symbol"] != symbol:
                if buffer:
                    break  # history is sorted by symbol: our symbol is over
                continue
            if buffer and buffer[-1]["segment_id"] != row["segment_id"]:
                buffer.clear()
            buffer.append(row)
            end = int(row["timestamp"])
            if (len(buffer) == 64 and next_end <= end < stop
                    and (allowed_ends is None or end in allowed_ends)):
                windows.append(make_request(symbol, list(buffer)))
                next_end = end + 97 * 60000
                if len(windows) == count:
                    break
    return windows


def close_enough(a, b):
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=0, abs_tol=TOLERANCE) for x, y in zip(a, b))


@unittest.skipIf(SKIP_REASON, SKIP_REASON)
class ServiceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passed, cls.windows_checked, cls.offline_csv_windows = {}, 0, 0
        cls.bundle, error = load_model(ROOT)
        if cls.bundle is None:
            write_report(cls, error=f"real model did not load: {error}")
            raise AssertionError(f"Real model did not load: {error}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.replay = load_json(REPLAY)["examples"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        write_report(cls)

    def make_service(self, clock_ms, db=None):
        db = db or Path(self.tmp.name) / f"{uuid.uuid4().hex}.sqlite"
        return Service(self.bundle, receiver=LocalReceiver(db), clock=lambda: clock_ms,
                       artifact_sha256=sha256_file(MODEL))

    def first_case(self):
        case = copy.deepcopy(self.replay[0])
        return case["request"], case["now_ms"]

    def run_one(self, request, now_ms):
        service = self.make_service(now_ms)
        try:
            [result] = service.process(request)
        finally:
            service.close()
        return result

    def test_replay_windows_match_offline(self):
        for case in self.replay:
            result = self.run_one(case["request"], case["now_ms"])
            expected = case["expected"]
            self.assertEqual(result["status"], "OK", result["reason"])
            for field in ("symbol", "window_end_timestamp", "as_of_timestamp", "model_version",
                          "feature_schema_version", "label_definition_version", "prediction", "class_name"):
                self.assertEqual(result[field], expected[field], field)
            self.assertTrue(close_enough(result["probabilities"], case["offline_probabilities"]))
        type(self).windows_checked += len(self.replay)
        self.passed["replay_windows_match_offline"] = True

    def test_dataset_windows_match_offline(self):
        """Windows assembled from history.csv: service answer == participant 4's offline path."""
        import numpy as np
        from marketscreener.features import compute_features, window_from_matrix
        from marketscreener.model_bundle import predict_proba

        symbol, reference = offline_reference()
        requests = dataset_windows(DATASET_WINDOWS, symbol, set(reference) or None)
        self.assertEqual(len(requests), DATASET_WINDOWS)
        for request in requests:
            item = request["items"][0]
            end = item["windowEndTimestamp"]
            result = self.run_one(request, end + 60000)
            self.assertEqual(result["status"], "OK", result["reason"])
            window = window_from_matrix(symbol=item["symbol"], timestamps=item["timestamps"],
                                        matrix=item["features"])
            offline = predict_proba(self.bundle, np.asarray([compute_features(window).values]))[0].tolist()
            self.assertTrue(close_enough(result["probabilities"], offline))
            if reference:
                self.assertTrue(close_enough(result["probabilities"], reference[end]))
        type(self).windows_checked += len(requests)
        type(self).offline_csv_windows = len(requests) if reference else 0
        self.passed["dataset_windows_match_offline"] = True

    def test_http_end_to_end(self):
        request, now_ms = self.first_case()
        service = self.make_service(now_ms)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            connection = http.client.HTTPConnection(*server.server_address, timeout=30)
            connection.request("GET", "/ready")
            ready = connection.getresponse()
            self.assertEqual((ready.status, json.loads(ready.read())["artifact_sha256"]), (200, sha256_file(MODEL)))
            connection.request("POST", "/predict", body=json.dumps(request))
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            [result] = json.loads(response.read())["results"]
            connection.close()
            self.assertEqual(result["prediction"], self.replay[0]["expected"]["prediction"])
            self.assertTrue(close_enough(result["probabilities"], self.replay[0]["offline_probabilities"]))
            self.assertEqual([r["processing_id"] for r in service.receiver.results()], [result["processing_id"]])
        finally:
            server.shutdown()
            server.server_close()
            service.close()
        self.passed["http_end_to_end"] = True

    def test_receiver_no_duplicates_after_restart(self):
        db = Path(self.tmp.name) / "restart.sqlite"
        request, now_ms = self.first_case()
        first = self.make_service(now_ms, db)
        [result] = first.process(request)
        first.process(request)  # repeated request
        first.close()
        second = self.make_service(now_ms, db)  # restart: new service on the same receiver data
        second.process(request)
        stored = second.receiver.results()
        second.close()
        self.assertEqual(len(stored), 1)
        for field in ("processing_id", "symbol", "window_end_timestamp", "model_version",
                      "prediction", "probabilities"):
            self.assertEqual(stored[0][field], result[field], field)
        self.passed["receiver_no_duplicates_after_restart"] = True

    def test_stale_window(self):
        request, now_ms = self.first_case()
        result = self.run_one(request, now_ms + 121_000)
        self.assertEqual((result["status"], result["probabilities"]), ("STALE", None))
        self.passed["stale_window"] = True

    def test_warmup_window(self):
        request, now_ms = self.first_case()
        item = request["items"][0]
        item.update(state="WARMUP", reason="40 of 64 candles", pointsCount=40,
                    timestamps=item["timestamps"][-40:], features=item["features"][-40:],
                    windowStartTimestamp=item["timestamps"][-40])
        result = self.run_one(request, now_ms)
        self.assertEqual((result["status"], result["prediction"]), ("WARMUP", None))
        self.passed["warmup_window"] = True

    def test_time_gap(self):
        """64 real candles, but one minute is missing in the middle of the window."""
        request, now_ms = self.first_case()
        item = request["items"][0]
        item["timestamps"] = item["timestamps"][:30] + [t + 60000 for t in item["timestamps"][30:]]
        item["windowEndTimestamp"] = item["timestamps"][-1]
        request["generatedAt"] = iso_ms(item["windowEndTimestamp"] + 60000)
        self.assertEqual(self.run_one(request, now_ms + 60000)["status"], "INVALID")
        self.passed["time_gap"] = True

    def test_missing_candle(self):
        request, now_ms = self.first_case()
        item = request["items"][0]
        del item["timestamps"][30], item["features"][30]
        item["pointsCount"] = 63
        self.assertEqual(self.run_one(request, now_ms)["status"], "INVALID")
        self.passed["missing_candle"] = True

    def test_nan_and_wrong_shape(self):
        request, now_ms = self.first_case()
        request["items"][0]["features"][10][4] = float("nan")
        self.assertEqual(self.run_one(request, now_ms)["status"], "INVALID")
        request, now_ms = self.first_case()
        request["items"][0]["features"][10] = request["items"][0]["features"][10][:5]
        self.assertEqual(self.run_one(request, now_ms)["status"], "INVALID")
        self.passed["nan_and_wrong_shape"] = True

    def test_swapped_columns(self):
        request, now_ms = self.first_case()
        request["featureColumns"] = ["open", "rd_value", "high", "low", "close", "volume"]
        with self.assertRaises(ValidationError):
            self.run_one(request, now_ms)
        self.passed["swapped_columns"] = True

    def test_missing_or_broken_model(self):
        request, now_ms = self.first_case()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "manifests", root / "manifests")
            (root / "artifacts").mkdir()
            model_path = root / "artifacts/model.joblib"
            for name, content in (("missing file", None), ("corrupted file", MODEL.read_bytes()[:-10] + b"0" * 10)):
                if content is not None:
                    model_path.write_bytes(content)
                bundle, error = load_model(root)
                self.assertIsNone(bundle, name)
                service = Service(None, model_error=error, clock=lambda: now_ms)
                [result] = service.process(request)
                self.assertEqual(result["status"], "MODEL_UNAVAILABLE", name)
                self.assertFalse(service.readiness()["ready"], name)
        self.assertIsNone(load_model(ROOT, expected_sha256="0" * 64)[0])  # wrong pinned SHA
        self.passed["missing_or_broken_model"] = True


def write_report(cls, error=None):
    bundle = getattr(cls, "bundle", None) or {}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    scenarios = {name: "passed" if cls.passed.get(name) else "failed_or_not_run" for name in SCENARIOS}
    write_json(REPORT, {
        "passed": error is None and all(value == "passed" for value in scenarios.values()),
        "error": error,
        "checked_at_utc": utc_now(),
        "scope": "internal contract and local test receiver; external MarketScreener API not verified",
        "artifact_sha256": sha256_file(MODEL),
        "model_version": bundle.get("model_version"),
        "feature_schema_version": bundle.get("feature_schema_version"),
        "label_definition_version": bundle.get("label_definition_version"),
        "request_schema_version": "1.0.0",
        "prediction_schema_version": "1.0.0",
        "absolute_tolerance": TOLERANCE,
        "real_windows_checked": cls.windows_checked,
        "windows_compared_with_offline_csv": cls.offline_csv_windows,
        "scenarios": scenarios,
        "git_commit": commit,
        "python": platform.python_version(),
    })


if __name__ == "__main__":
    unittest.main()
