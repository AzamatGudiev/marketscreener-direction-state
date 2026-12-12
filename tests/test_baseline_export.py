import csv
import tempfile
import unittest
import contextlib
import io
from pathlib import Path

from marketscreener.baseline_export import export_majority_csv, export_rules_csv, main
from marketscreener.baselines import MajorityBaseline, RulesBaseline
from marketscreener.features import FEATURE_SCHEMA_VERSION, LOOKBACK_STEPS
from marketscreener.records import read_predictions


class BaselineExportTests(unittest.TestCase):
    def test_cli_refuses_test_export_before_reading_any_files(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(["--split", "test"])
        self.assertEqual(caught.exception.code, 2)

    def test_majority_and_rules_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history = root / "history.csv"
            start = 1_790_812_800_000
            with history.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ("symbol", "timestamp", "rd_value", "open", "high", "low", "close", "volume", "segment_id")
                )
                for i in range(LOOKBACK_STEPS + 5):
                    close = 100.0 + i * 0.01
                    writer.writerow(
                        ("AAA", start + i * 60_000, 0.0, close, close, close, close, 10.0, "AAA:0001")
                    )

            end_ts = start + (LOOKBACK_STEPS - 1) * 60_000
            keys = {("AAA", end_ts): "AAA:0001", ("AAA", end_ts + 60_000): "AAA:0001"}
            majority = MajorityBaseline().fit([0, 0, 1])
            rules = RulesBaseline().fit(return_lag=10, deadband=0.0005)

            majority_path = root / "majority.csv"
            rules_path = root / "rules.csv"
            export_majority_csv(
                keys=keys,
                majority=majority,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                output=majority_path,
            )
            stats = export_rules_csv(
                history_path=history,
                keys=keys,
                rules=rules,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                output=rules_path,
            )
            self.assertEqual(stats["written"], 2)
            self.assertEqual(stats["ok"], 2)

            majority_rows = list(read_predictions(majority_path))
            rules_rows = list(read_predictions(rules_path))
            self.assertEqual(len(majority_rows), 2)
            self.assertEqual(majority_rows[0].prediction, 0)
            self.assertEqual(rules_rows[0].status, "OK")
            self.assertEqual(rules_rows[0].prediction, 1)


if __name__ == "__main__":
    unittest.main()
