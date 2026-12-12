import csv
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from marketscreener.common import MINUTE_MS as M, ValidationError
from marketscreener.records import LABEL_COLUMNS
from marketscreener.splits import SplitPlan

HAS_INPUTS = find_spec("numpy") is not None and find_spec("marketscreener.features") is not None
if HAS_INPUTS:
    import numpy as np

    from marketscreener.features import compute_features, window_from_matrix
    from marketscreener.training_data import HISTORY_COLUMNS, build_tables


@unittest.skipUnless(HAS_INPUTS, "Needs participant 3 and the model dependencies")
class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.history = Path(temp.name) / "history.csv"
        self.labels = Path(temp.name) / "labels.csv"
        self.plan = SplitPlan({"train": (0, 160*M), "validation": (160*M, 220*M),
                               "test": (220*M, 280*M)}, 10*M)
        self.candles = []
        self.targets = []
        for i in range(290):
            close = 1 + i / 1000
            self.candles.append(["A", i*M, i, 1, close, 1, close, i % 2, "A:1"])
            self.targets.append(["A", i*M, 1, (i+11)*M, "A:1", "true", ""] if i >= 63 else
                                ["A", i*M, "", "", "A:1", "false", "insufficient_history"])

    def build(self, *splits, workers=1):
        for path, header, rows in ((self.history, HISTORY_COLUMNS, self.candles),
                                   (self.labels, LABEL_COLUMNS, self.targets)):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
        return build_tables(self.history, self.labels, self.plan, splits, workers=workers)

    def test_purge_embargo_warmup_and_holdout_isolation(self):
        tables = self.build("train", "validation")
        train, val = tables["train"], tables["validation"]
        np.testing.assert_array_equal(train.timestamps, np.arange(63, 149)*M)
        np.testing.assert_array_equal(val.timestamps, np.arange(169, 209)*M)
        np.testing.assert_array_equal(train.short_history, train.timestamps < 128*M)
        np.testing.assert_array_equal(val.low_activity, (val.timestamps//M) % 2 == 0)
        np.testing.assert_array_equal(train.y, 1)
        self.assertEqual(len(val.references), 3)
        test = self.build("test")["test"]
        np.testing.assert_array_equal(test.timestamps, np.arange(229, 269)*M)
        np.testing.assert_array_equal(test.y, 0)
        with self.assertRaises(ValidationError):
            self.build("validation", "test")
        # Changing a holdout candle cannot affect features in earlier intervals.
        self.candles[220][2] = "nan"
        after = self.build("validation")["validation"]
        np.testing.assert_array_equal(val.x, after.x)

    def test_online_parity_and_bounded_parallel_join(self):
        for offset, symbol in enumerate(("B", "C", "D", "E"), start=1):
            for candle, label in zip(self.candles[:290], self.targets[:290]):
                self.candles.append([symbol, candle[1], candle[2] + offset, *candle[3:-1], symbol + ":1"])
                self.targets.append([symbol, *label[1:4], symbol + ":1", *label[5:]])
        serial = self.build("validation")["validation"]
        actual = self.build("validation", workers=2)["validation"]
        np.testing.assert_array_equal(serial.symbols, actual.symbols)
        np.testing.assert_array_equal(serial.timestamps, actual.timestamps)
        np.testing.assert_array_equal(serial.x, actual.x)
        self.assertEqual([w.symbol for w in actual.references.values()], ["A", "B", "C"])
        for i, win in actual.references.items():
            end = actual.timestamps[i] // M
            source = [candle for candle in self.candles if candle[0] == win.symbol]
            raw = source[end - 63:end + 1]
            online = window_from_matrix(symbol=win.symbol, timestamps=[r[1] for r in raw],
                                        matrix=[r[2:-1] for r in raw], segment_id=win.segment_id)
            np.testing.assert_array_equal(actual.x[i], compute_features(online).values)

    def test_failed_windows_are_kept_on_validation_and_rejected_on_train(self):
        self.candles[170][2] = "nan"
        val = self.build("validation")["validation"]
        self.assertNotIn(0, val.failures)
        self.assertEqual(val.failures[1][0], "INVALID")
        np.testing.assert_array_equal(val.x[1], 0)
        self.candles[60][3] = 0
        with self.assertRaisesRegex(ValidationError, "Eligible train"):
            self.build("train")

    def test_gaps_and_segment_boundaries_restart_history(self):
        self.candles.pop(175)
        self.targets.pop(175)
        self.candles[180][-1] = self.targets[180][4] = "A:2"
        val = self.build("validation")["validation"]
        self.assertEqual(len(val.timestamps), 39)
        self.assertEqual(val.failures[6][0], "WARMUP")
        self.assertTrue(val.short_history[6])
        self.assertEqual(val.failures[11][0], "WARMUP")

    def test_rejects_bad_join_and_incompatible_availability(self):
        self.candles[5][-1] = "B:9"
        with self.assertRaisesRegex(ValidationError, "mismatch"):
            self.build("train")
        self.candles[5][-1] = "A:1"
        self.targets[63][3] += M
        with self.assertRaisesRegex(ValidationError, "availability"):
            self.build("train")
        self.targets[63][3] -= M
        self.candles.pop()
        with self.assertRaisesRegex(ValidationError, "lengths"):
            self.build("train")
