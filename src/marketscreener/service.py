"""Inference service (participant 5).

One prediction path for every request item:
    validate_request (participant 1) -> predict_ready (participant 4, which calls
    the shared feature builder of participant 3) -> response by schemas/prediction.schema.json
    -> local test receiver (OK results only).

Run:   python -m marketscreener.service --config configs/service.json
       python -m marketscreener.service --now 2026-10-17T12:01:00Z   # historical replay clock
Stop:  Ctrl+C or SIGTERM.
Endpoints: GET /health, GET /ready, POST /predict.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import MINUTE_MS, ValidationError, load_json, sha256_file, utc_ms, utc_now
from .contracts import validate_envelope, validate_request
from .receiver import LocalReceiver, deliver

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "1.0.0"
MODEL_SHA_ENV = "MARKETSCREENER_MODEL_SHA256"
VERSION_FIELDS = ("model_version", "feature_schema_version", "label_definition_version")

log = logging.getLogger("marketscreener.service")


class DeliveryFailure(RuntimeError):
    """At least one result was not acknowledged; retain all batch diagnostics for HTTP 503."""

    def __init__(self, results: list[dict]):
        super().__init__("Result delivery failed; retry the request")
        self.results = results


def load_model(root: Path, expected_sha256: str | None = None):
    """Return (bundle, error). Never raises: a missing or broken model means 'not ready'."""
    try:
        from .model_bundle import load_bundle  # needs numpy/scikit-learn, so imported lazily
        return load_bundle(root=root, expected_sha256=expected_sha256), None
    except Exception as exc:  # ImportError, ValidationError, OSError, corrupted pickle, ...
        return None, f"{type(exc).__name__}: {exc}"


def _manifest_versions(root: Path) -> dict:
    """Versions to report while the model is unavailable (schema requires nonempty strings)."""
    try:
        manifest = load_json(root / "manifests/model-manifest.json")
        return {field: str(manifest[field]) for field in VERSION_FIELDS}
    except (ValidationError, KeyError, TypeError):
        return {field: "unavailable" for field in VERSION_FIELDS}


class Service:
    def __init__(self, bundle=None, *, model_error="model is not loaded", predict=None,
                 receiver: LocalReceiver | None = None, clock=None, versions=None,
                 artifact_sha256=None, delivery_attempts=3, delivery_backoff_seconds=0.2):
        self.bundle = bundle
        self.model_error = None if bundle is not None else model_error
        self.versions = ({field: bundle[field] for field in VERSION_FIELDS} if bundle is not None
                         else versions or {field: "unavailable" for field in VERSION_FIELDS})
        self.artifact_sha256 = artifact_sha256
        self.receiver = receiver
        self.clock = clock or (lambda: int(time.time() * 1000))
        self._predict = predict
        self._lock = threading.Lock()  # one inference at a time (about 3 ms each)
        self.delivery_attempts = delivery_attempts
        self.delivery_backoff_seconds = delivery_backoff_seconds

    @classmethod
    def from_config(cls, config: dict, *, root: Path = ROOT, now: str | None = None) -> "Service":
        model_root = (root / config.get("model_root", ".")).resolve()
        expected = os.environ.get(MODEL_SHA_ENV) or config.get("model_sha256")
        bundle, error = load_model(model_root, expected)
        model_path = model_root / "artifacts/model.joblib"
        fixed_now = utc_ms(now) if now else None
        return cls(
            bundle, model_error=error,
            receiver=LocalReceiver(root / config.get("receiver_db", ".build/service/receiver.sqlite")),
            clock=(lambda: fixed_now) if fixed_now is not None else None,
            versions=_manifest_versions(model_root),
            artifact_sha256=sha256_file(model_path) if bundle is not None else None,
            delivery_attempts=int(config.get("delivery_attempts", 3)),
            delivery_backoff_seconds=float(config.get("delivery_backoff_seconds", 0.2)),
        )

    # ---- readiness -------------------------------------------------------------------
    def readiness(self) -> dict:
        return {"ready": self.bundle is not None, "reason": self.model_error or "",
                **self.versions, "artifact_sha256": self.artifact_sha256}

    # ---- request processing ------------------------------------------------------------
    def process(self, payload, now_ms: int | None = None) -> list[dict]:
        """Preflight the envelope, then return one result per item or raise DeliveryFailure."""
        now_ms = self.clock() if now_ms is None else now_ms
        validate_envelope(payload, now_ms=now_ms)
        results, delivery_failed = [], False
        for item in payload["items"]:
            try:
                result, failed = self._process_item(payload, item, now_ms)
                delivery_failed |= failed
            except Exception as exc:  # safety net: an unexpected bug never becomes a prediction
                log.exception("processing failed for %s", item["symbol"])
                result = self._refusal(item, "ERROR", f"Processing failed: {type(exc).__name__}")
            results.append(result)
        if delivery_failed:
            raise DeliveryFailure(results)
        return results

    def _process_item(self, payload: dict, item: dict, now_ms: int) -> tuple[dict, bool]:
        started = time.perf_counter()
        single = dict(payload, items=[item])  # predict_ready accepts exactly one item
        try:
            check = validate_request(single, now_ms=now_ms)[0]
        except ValidationError as exc:
            result = self._refusal(item, "INVALID", str(exc))
        else:
            if check["status"] == "STALE" and item["state"] == "READY":
                result = self._refusal(item, "STALE", "Window is older than 120 s at forecast time")
            elif not check["inference_allowed"]:
                result = self._refusal(item, check["status"], item["reason"])
            elif self.bundle is None:
                result = self._refusal(item, "MODEL_UNAVAILABLE", self.model_error)
            else:
                result = self._predict_item(single, item, now_ms)
        delivery_failed = False
        if result["status"] == "OK" and self.receiver is not None:
            try:
                self._deliver(result)
            except Exception as exc:
                result = self._refusal(item, "ERROR", f"Delivery failed: {type(exc).__name__}: {exc}")
                delivery_failed = True
        self._log(result, started)
        return result, delivery_failed

    def _predict_item(self, single: dict, item: dict, now_ms: int) -> dict:
        predict = self._predict
        if predict is None:
            from .model_bundle import predict_ready as predict
        try:
            with self._lock:
                out = predict(self.bundle, single, now_ms=now_ms)
        except Exception as exc:
            log.exception("inference failed for %s", item["symbol"])
            return self._refusal(item, "ERROR", f"Inference failed: {type(exc).__name__}: {exc}")
        return {
            "schema_version": SCHEMA_VERSION,
            "symbol": out["symbol"],
            "timeframe": out["timeframe"],
            "window_end_timestamp": out["window_end_timestamp"],
            "as_of_timestamp": out["as_of_timestamp"],
            "generated_at": utc_now(),
            "model_version": out["model_version"],
            "feature_schema_version": out["feature_schema_version"],
            "label_definition_version": out["label_definition_version"],
            "processing_id": uuid.uuid4().hex,
            "status": "OK",
            "prediction": out["prediction"],
            "class_name": out["class_name"],
            "probabilities": out["probabilities"],
            "confidence": out["confidence"],
            "reason": "",
        }

    def _refusal(self, item: dict, status: str, reason: str) -> dict:
        """Diagnostic answer: no class and no probabilities, reason filled. Never NEUTRAL."""
        end = item.get("windowEndTimestamp")
        end = end if type(end) is int and end >= 0 and end % MINUTE_MS == 0 else None
        return {
            "schema_version": SCHEMA_VERSION,
            "symbol": item["symbol"],
            "timeframe": "1m",
            "window_end_timestamp": end,
            "as_of_timestamp": end + MINUTE_MS if end is not None else None,
            "generated_at": utc_now(),
            **self.versions,
            "processing_id": uuid.uuid4().hex,
            "status": status,
            "prediction": None,
            "class_name": None,
            "probabilities": None,
            "confidence": None,
            "reason": reason or status,
        }

    def _deliver(self, result: dict) -> None:
        try:
            stored = deliver(self.receiver.accept, result, attempts=self.delivery_attempts,
                             backoff_seconds=self.delivery_backoff_seconds)
            log.info(json.dumps({"event": "delivered", "processing_id": result["processing_id"],
                                 "duplicate": not stored}))
        except Exception as exc:  # a client retry of the same window is safe: the receiver deduplicates
            log.error(json.dumps({"event": "delivery_failed", "processing_id": result["processing_id"],
                                  "error": f"{type(exc).__name__}: {exc}"}))
            raise

    def _log(self, result: dict, started: float) -> None:
        log.info(json.dumps({
            "event": "prediction", "processing_id": result["processing_id"],
            "symbol": result["symbol"], "window_end_timestamp": result["window_end_timestamp"],
            "model_version": result["model_version"], "status": result["status"],
            "reason": result["reason"], "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        }, ensure_ascii=False))

    def close(self) -> None:
        if self.receiver is not None:
            self.receiver.close()


# ---- HTTP ------------------------------------------------------------------------------
def make_handler(service: Service, max_body_bytes: int = 1_048_576):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "alive"})
            elif self.path == "/ready":
                ready = service.readiness()
                self._send(200 if ready["ready"] else 503, ready)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > max_body_bytes:
                self._send(413 if length > max_body_bytes else 400, {"error": "missing or too large body"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                results = service.process(payload)
            except DeliveryFailure as exc:
                self._send(503, {"results": exc.results})
                return
            except (ValueError, UnicodeDecodeError) as exc:  # bad JSON or unusable envelope
                self._send(400, {"error": str(exc)})
                return
            except Exception:
                log.exception("request failed")
                self._send(500, {"error": "internal error, see service log"})
                return
            self._send(200, {"results": results})

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):  # access log at debug level only
            log.debug("%s %s", self.address_string(), format % args)

    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MarketScreener direction inference service")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/service.json")
    parser.add_argument("--now", help="Fixed UTC replay time for historical windows, e.g. 2026-10-17T12:01:00Z")
    args = parser.parse_args(argv)
    config = load_json(args.config)
    logging.basicConfig(level=config.get("log_level", "INFO"), format="%(message)s")

    service = Service.from_config(config, now=args.now)
    server = ThreadingHTTPServer((config.get("host", "127.0.0.1"), int(config.get("port", 8080))),
                                 make_handler(service, int(config.get("max_body_bytes", 1_048_576))))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    log.info(json.dumps({"event": "started", "address": "http://%s:%s" % server.server_address[:2],
                         "replay_now": args.now, **service.readiness()}))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
        log.info(json.dumps({"event": "stopped"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
