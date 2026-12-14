"""Local test receiver for service results (participant 5).

Stores each OK prediction once per idempotency key
(symbol, timeframe, window_end_timestamp, model_version) in SQLite, so a repeated
result never creates a duplicate and the stored state survives a restart.
This is the internal test contract only, not the external MarketScreener API.

Show what the receiver holds:
    python -m marketscreener.receiver --db .build/service/receiver.sqlite
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

from .common import utc_now

KEY_FIELDS = ("symbol", "timeframe", "window_end_timestamp", "model_version")
# Temporary failures worth retrying. Input/contract errors (ValueError) are never retried.
TRANSIENT_ERRORS = (OSError, sqlite3.OperationalError)

log = logging.getLogger("marketscreener.receiver")


class LocalReceiver:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS results ("
                " symbol TEXT NOT NULL, timeframe TEXT NOT NULL,"
                " window_end_timestamp INTEGER NOT NULL, model_version TEXT NOT NULL,"
                " payload TEXT NOT NULL, received_at TEXT NOT NULL,"
                " PRIMARY KEY (symbol, timeframe, window_end_timestamp, model_version))"
            )

    def accept(self, result: dict) -> bool:
        """Store an OK result. Returns False if this key is already stored."""
        if result.get("status") != "OK":
            raise ValueError("The receiver accepts only OK predictions")
        key = tuple(result[field] for field in KEY_FIELDS)
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?, ?, ?)",
                (*key, json.dumps(result, ensure_ascii=False, allow_nan=False), utc_now()),
            )
        return cursor.rowcount == 1

    def results(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT payload FROM results ORDER BY symbol, window_end_timestamp, model_version"
            ).fetchall()
        return [json.loads(payload) for (payload,) in rows]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM results").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def deliver(send, result: dict, *, attempts: int = 3, backoff_seconds: float = 0.2, sleep=time.sleep):
    """Call send(result) with a bounded number of retries and exponential backoff.

    Only TRANSIENT_ERRORS are retried; any other error (for example a ValueError
    for a wrong result) is raised at once, because resending will not fix it.
    """
    for attempt in range(1, attempts + 1):
        try:
            return send(result)
        except TRANSIENT_ERRORS as exc:
            if attempt == attempts:
                raise
            delay = backoff_seconds * 2 ** (attempt - 1)
            log.warning(json.dumps({"event": "delivery_retry", "attempt": attempt,
                                    "delay_seconds": delay, "error": type(exc).__name__}))
            sleep(delay)
    raise ValueError("attempts must be at least 1")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Print results stored by the local test receiver")
    parser.add_argument("--db", default=".build/service/receiver.sqlite")
    args = parser.parse_args(argv)
    if not Path(args.db).is_file():
        print(f"No receiver database at {args.db}")
        return 1
    receiver = LocalReceiver(args.db)
    for result in receiver.results():
        print(json.dumps(result, ensure_ascii=False))
    print(f"total: {receiver.count()}")
    receiver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
