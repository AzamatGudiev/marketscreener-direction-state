"""Service logic on the artificial fixture with a stand-in model.

Uses requirements-test.txt; no ML packages are needed for these tests.
The real model and real windows are checked in test_service_integration.py.
"""

import copy
import http.client
import json
import runpy
import sqlite3
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator, FormatChecker

from marketscreener.common import CLASS_NAMES, ValidationError, load_json, utc_ms
from marketscreener.receiver import LocalReceiver, deliver
from marketscreener.service import Service, load_model, make_handler

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = load_json(ROOT / "schemas/prediction.schema.json")
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
NOW = utc_ms("2026-10-17T12:01:00Z")
FAKE_BUNDLE = {"model_version": "fake-v0", "feature_schema_version": "direction-features-v1",
               "label_definition_version": "direction-labels-v1"}


def fake_predict(bundle, request, *, now_ms=None):
    item = request["items"][0]
    probabilities = [0.2, 0.3, 0.5]
    return {"symbol": item["symbol"], "timeframe": "1m",
            "window_end_timestamp": item["windowEndTimestamp"],
            "as_of_timestamp": item["windowEndTimestamp"] + 60000,
            **{k: bundle[k] for k in FAKE_BUNDLE}, "prediction": 1, "class_name": "BUY_HOLD",
            "probabilities": probabilities, "confidence": max(probabilities), "status": "OK", "reason": ""}


def check_result_shape(test, result):
    """Validate the actual schema as well as semantic OK/refusal rules."""
    VALIDATOR.validate(result)
    test.assertEqual(set(result), set(SCHEMA["required"]))
    test.assertEqual(result["schema_version"], "1.0.0")
    test.assertIn(result["status"], SCHEMA["properties"]["status"]["enum"])
    test.assertTrue(result["processing_id"] and result["model_version"])
    if result["status"] == "OK":
        test.assertEqual(result["class_name"], CLASS_NAMES[result["prediction"]])
        test.assertEqual(len(result["probabilities"]), 3)
        test.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=6)
        test.assertEqual(result["confidence"], max(result["probabilities"]))
        test.assertEqual(result["as_of_timestamp"], result["window_end_timestamp"] + 60000)
    else:
        for field in ("prediction", "class_name", "probabilities", "confidence"):
            test.assertIsNone(result[field], field)
        test.assertTrue(result["reason"])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "receiver.sqlite"
        self.request = load_json(ROOT / "fixtures/contracts/ready-request.json")
        self.service = self.make_service()

    def tearDown(self):
        self.service.close()
        self.tmp.cleanup()

    def make_service(self, bundle=FAKE_BUNDLE, predict=fake_predict, **kwargs):
        return Service(bundle, predict=predict, receiver=LocalReceiver(self.db),
                       clock=lambda: NOW, delivery_backoff_seconds=0, **kwargs)

    def one(self, request=None, now_ms=None):
        results = self.service.process(request or self.request, now_ms=now_ms)
        self.assertEqual(len(results), 1)
        check_result_shape(self, results[0])
        return results[0]

    def test_ready_window_gives_ok_and_is_delivered(self):
        result = self.one()
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["window_end_timestamp"], self.request["items"][0]["windowEndTimestamp"])
        self.assertEqual(self.service.receiver.count(), 1)
        self.assertEqual(self.service.receiver.results()[0]["processing_id"], result["processing_id"])

    def test_repeat_and_restart_do_not_duplicate_at_receiver(self):
        self.one()
        self.one()
        self.service.close()
        self.service = self.make_service()  # "restart": new service, same receiver database
        self.one()
        self.assertEqual(self.service.receiver.count(), 1)

    def test_new_model_version_is_a_new_key(self):
        self.one()
        self.service.close()
        self.service = self.make_service(bundle=dict(FAKE_BUNDLE, model_version="fake-v1"))
        self.one()
        self.assertEqual(self.service.receiver.count(), 2)

    def test_old_window_is_stale(self):
        result = self.one(now_ms=NOW + 121_000)
        self.assertEqual(result["status"], "STALE")
        self.assertEqual(self.service.receiver.count(), 0)

    def test_declared_warmup_keeps_source_reason(self):
        item = self.request["items"][0]
        item.update(state="WARMUP", reason="only 40 candles yet", pointsCount=40,
                    timestamps=item["timestamps"][-40:], features=item["features"][-40:],
                    windowStartTimestamp=item["timestamps"][-40])
        result = self.one()
        self.assertEqual((result["status"], result["reason"]), ("WARMUP", "only 40 candles yet"))

    def test_empty_warmup_has_schema_valid_null_timestamps(self):
        self.request["items"][0].update(
            state="WARMUP", reason="no history", pointsCount=0, timestamps=[], features=[],
            windowStartTimestamp=None, windowEndTimestamp=None)
        result = self.one()
        self.assertEqual(result["status"], "WARMUP")
        self.assertIsNone(result["window_end_timestamp"])
        self.assertIsNone(result["as_of_timestamp"])

    def test_invalid_bounds_produce_schema_valid_refusal(self):
        for end in (-60000, NOW + 1, True, "bad", []):
            with self.subTest(end=end):
                request = copy.deepcopy(self.request)
                request["items"][0]["windowEndTimestamp"] = end
                result = self.one(request)
                self.assertEqual(result["status"], "INVALID")
                self.assertIsNone(result["window_end_timestamp"])
                self.assertIsNone(result["as_of_timestamp"])

    def test_schema_requires_valid_timestamps_for_ok(self):
        result = self.one()
        for field in ("window_end_timestamp", "as_of_timestamp"):
            for value in (None, -60000, NOW + 1):
                with self.subTest(field=field, value=value):
                    self.assertFalse(VALIDATOR.is_valid(dict(result, **{field: value})))

    def test_schema_generator_matches_checked_in_contract(self):
        main = runpy.run_path(str(ROOT / "scripts/write_contract_schemas.py"))["main"]
        with patch.dict(main.__globals__, ROOT=Path(self.tmp.name)):
            main()
        self.assertEqual(load_json(Path(self.tmp.name) / "schemas/prediction.schema.json"), SCHEMA)

    def test_bad_windows_are_invalid_without_prediction(self):
        def nan(r): r["items"][0]["features"][5][4] = float("nan")
        def infinite(r): r["items"][0]["features"][5][5] = float("inf")
        def boolean(r): r["items"][0]["features"][5][5] = True
        def text(r): r["items"][0]["features"][5][1] = "100.0"
        def short_row(r): r["items"][0]["features"][5] = r["items"][0]["features"][5][:5]
        def missing_candle(r):
            item = r["items"][0]
            del item["timestamps"][30], item["features"][30]
            item["pointsCount"] = 63
        def time_gap(r):
            item = r["items"][0]
            item["timestamps"] = item["timestamps"][:30] + [t + 60000 for t in item["timestamps"][30:]]
            item["windowEndTimestamp"] = item["timestamps"][-1]
            r["generatedAt"] = "2026-10-17T12:02:00Z"
        def unsorted(r): r["items"][0]["timestamps"][10:12] = r["items"][0]["timestamps"][11:9:-1]
        def high_below_low(r):
            row = r["items"][0]["features"][7]
            row[2], row[3] = row[3] - 1, row[2] + 1
        def extra_field(r): r["items"][0]["extra"] = 1
        def unclosed(r): r["generatedAt"] = "2026-10-17T12:00:30Z"
        cases = [nan, infinite, boolean, text, short_row, missing_candle, time_gap,
                 unsorted, high_below_low, extra_field, unclosed]
        for mutate in cases:
            with self.subTest(mutate.__name__):
                request = copy.deepcopy(self.request)
                mutate(request)
                now = NOW + 60000 if mutate is time_gap else NOW - 30000 if mutate is unclosed else NOW
                result = self.one(request, now_ms=now)
                self.assertEqual(result["status"], "INVALID", result["reason"])
        self.assertEqual(self.service.receiver.count(), 0)

    def test_missing_model_gives_model_unavailable_never_neutral(self):
        self.service.close()
        self.service = self.make_service(bundle=None, model_error="Missing or empty model")
        result = self.one()
        self.assertEqual(result["status"], "MODEL_UNAVAILABLE")
        self.assertIn("Missing", result["reason"])
        self.assertFalse(self.service.readiness()["ready"])

    def test_model_failure_gives_error(self):
        def broken(*args, **kwargs):
            raise RuntimeError("boom")
        self.service.close()
        self.service = self.make_service(predict=broken)
        result = self.one()
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(self.service.receiver.count(), 0)

    def test_load_model_without_artifacts_is_not_ready(self):
        bundle, error = load_model(Path(self.tmp.name))
        self.assertIsNone(bundle)
        self.assertTrue(error)

    def test_logs_have_ids_but_no_candles(self):
        with self.assertLogs("marketscreener.service", level="INFO") as logs:
            result = self.one()
        text = "\n".join(logs.output)
        self.assertIn(result["processing_id"], text)
        self.assertNotIn(str(self.request["items"][0]["features"][0][1]), text)


class DeliveryTests(unittest.TestCase):
    def test_transient_errors_are_retried_with_backoff(self):
        calls, delays = [], []
        def flaky(result):
            calls.append(result)
            if len(calls) < 3:
                raise sqlite3.OperationalError("database is locked")
            return True
        self.assertTrue(deliver(flaky, {}, attempts=3, backoff_seconds=0.1, sleep=delays.append))
        self.assertEqual((len(calls), delays), (3, [0.1, 0.2]))

    def test_gives_up_after_attempts(self):
        def down(result):
            raise ConnectionError("receiver is down")
        with self.assertRaises(ConnectionError):
            deliver(down, {}, attempts=2, backoff_seconds=0, sleep=lambda s: None)

    def test_input_errors_are_not_retried(self):
        calls = []
        def reject(result):
            calls.append(result)
            raise ValueError("bad result")
        with self.assertRaises(ValueError):
            deliver(reject, {}, attempts=5, backoff_seconds=0, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)

    def test_receiver_rejects_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            receiver = LocalReceiver(Path(tmp) / "r.sqlite")
            with self.assertRaises(ValueError):
                receiver.accept({"status": "STALE"})
            receiver.close()


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.service = Service(FAKE_BUNDLE, predict=fake_predict, clock=lambda: NOW,
                               delivery_backoff_seconds=0,
                               receiver=LocalReceiver(Path(self.tmp.name) / "r.sqlite"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.service.close()
        self.tmp.cleanup()

    def call(self, method, path, body=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=10)
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.loads(response.read())
        connection.close()
        return response.status, data

    def test_health_ready_predict(self):
        self.assertEqual(self.call("GET", "/health"), (200, {"status": "alive"}))
        status, ready = self.call("GET", "/ready")
        self.assertEqual((status, ready["ready"], ready["model_version"]), (200, True, "fake-v0"))
        body = (ROOT / "fixtures/contracts/ready-request.json").read_bytes()
        status, data = self.call("POST", "/predict", body)
        self.assertEqual((status, data["results"][0]["status"]), (200, "OK"))

    def test_not_ready_and_bad_requests(self):
        self.service.bundle, self.service.model_error = None, "model is not loaded"
        status, ready = self.call("GET", "/ready")
        self.assertEqual((status, ready["ready"]), (503, False))
        self.assertEqual(self.call("POST", "/predict", b"{not json")[0], 400)
        self.assertEqual(self.call("POST", "/predict", b'{"items": []}')[0], 400)
        self.assertEqual(self.call("GET", "/nope")[0], 404)

    def test_delivery_failure_returns_503_and_retry_is_safe(self):
        request = load_json(ROOT / "fixtures/contracts/ready-request.json")
        # Continue through a mixed batch even when its first delivery fails.
        request["items"].append(dict(copy.deepcopy(request["items"][0]), symbol="TEST_B"))
        accept = self.service.receiver.accept
        def down_for_first(result):
            if result["symbol"] == "TEST_A":
                raise OSError("receiver unavailable")
            return accept(result)
        with patch.object(self.service.receiver, "accept", side_effect=down_for_first) as mocked:
            status, body = self.call("POST", "/predict", json.dumps(request))
        self.assertEqual(status, 503)
        self.assertEqual([r["status"] for r in body["results"]], ["ERROR", "OK"])
        self.assertEqual(mocked.call_count, 4)  # 3 failed attempts, then the second item
        for result in body["results"]:
            check_result_shape(self, result)
        self.assertIn("Delivery failed", body["results"][0]["reason"])
        self.assertEqual(self.service.receiver.count(), 1)
        status, body = self.call("POST", "/predict", json.dumps(request))
        self.assertEqual((status, [r["status"] for r in body["results"]]), (200, ["OK", "OK"]))
        self.assertEqual(self.service.receiver.count(), 2)

    def test_unacknowledged_write_can_be_retried_without_duplicate(self):
        request = load_json(ROOT / "fixtures/contracts/ready-request.json")
        accept = self.service.receiver.accept
        def acknowledgement_lost(result):
            accept(result)
            raise OSError("acknowledgement lost")
        with patch.object(self.service.receiver, "accept", side_effect=acknowledgement_lost):
            status, body = self.call("POST", "/predict", json.dumps(request))
        self.assertEqual((status, body["results"][0]["status"]), (503, "ERROR"))
        check_result_shape(self, body["results"][0])
        self.assertEqual(self.service.receiver.count(), 1)
        self.assertEqual(self.call("POST", "/predict", json.dumps(request))[0], 200)
        self.assertEqual(self.service.receiver.count(), 1)

    def test_bad_envelope_is_rejected_before_any_inference_or_delivery(self):
        def duplicate_at_end(r):
            r["items"].extend([dict(copy.deepcopy(r["items"][0]), symbol="TEST_B"),
                               copy.deepcopy(r["items"][0])])
        def swapped_columns(r): r["featureColumns"][0:2] = ["open", "rd_value"]
        def wrong_timeframe(r): r["timeframe"] = "5m"
        def wrong_lookback(r): r["lookbackSteps"] = 32
        def bad_generated(r): r["generatedAt"] = None
        def extra_field(r): r["unexpected"] = True
        def bad_last_symbol(r): r["items"].append(dict(r["items"][0], symbol=" "))
        for mutate in (duplicate_at_end, swapped_columns, wrong_timeframe, wrong_lookback,
                       bad_generated, extra_field, bad_last_symbol):
            with self.subTest(mutate=mutate.__name__):
                request = load_json(ROOT / "fixtures/contracts/ready-request.json")
                mutate(request)
                with patch.object(self.service, "_predict", wraps=fake_predict) as predict:
                    with self.assertRaises(ValidationError):
                        self.service.process(request)
                    self.assertEqual(self.call("POST", "/predict", json.dumps(request))[0], 400)
                predict.assert_not_called()
                self.assertEqual(self.service.receiver.count(), 0)


if __name__ == "__main__":
    unittest.main()
