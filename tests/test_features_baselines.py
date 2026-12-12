import copy
import json
import unittest
from pathlib import Path

from marketscreener.baselines import (
    MAJORITY_VERSION,
    RULES_VERSION,
    MajorityBaseline,
    RulesBaseline,
    baselines_bundle_state,
    select_rules_deadband,
)
from marketscreener.common import ValidationError
from marketscreener.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    LOOKBACK_STEPS,
    Candle,
    assemble_window,
    compute_features,
    feature_order,
    window_from_matrix,
)


def make_candles(
    closes,
    *,
    start_ts=1_790_812_800_000,
    symbol="TEST",
    segment_id="TEST:0001",
    volumes=None,
    rds=None,
    opens=None,
    highs=None,
    lows=None,
):
    candles = []
    for i, close in enumerate(closes):
        open_ = opens[i] if opens is not None else close
        high = highs[i] if highs is not None else max(open_, close)
        low = lows[i] if lows is not None else min(open_, close)
        volume = 100.0 if volumes is None else float(volumes[i])
        rd = 0.0 if rds is None else float(rds[i])
        candles.append(
            Candle(
                symbol=symbol,
                timestamp=start_ts + i * 60_000,
                rd_value=rd,
                open=float(open_),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=volume,
                segment_id=segment_id,
            )
        )
    return candles


class FeatureWindowTests(unittest.TestCase):
    def test_assemble_rejects_gap_and_segment_change(self):
        closes = [100.0] * LOOKBACK_STEPS
        candles = make_candles(closes)
        broken = list(candles)
        broken[40] = Candle(
            symbol="TEST",
            timestamp=candles[40].timestamp + 120_000,
            rd_value=0.0,
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=100.0,
            segment_id="TEST:0001",
        )
        with self.assertRaises(ValidationError):
            assemble_window(broken)

        crossed = list(candles)
        crossed[20] = Candle(
            symbol="TEST",
            timestamp=candles[20].timestamp,
            rd_value=0.0,
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=100.0,
            segment_id="TEST:0002",
        )
        with self.assertRaises(ValidationError):
            assemble_window(crossed)

    def test_growth_fall_and_flat_features(self):
        flat = make_candles([100.0] * LOOKBACK_STEPS)
        flat_vec = compute_features(assemble_window(flat)).as_dict()
        self.assertAlmostEqual(flat_vec["ret_1"], 0.0)
        self.assertAlmostEqual(flat_vec["ret_10"], 0.0)
        self.assertAlmostEqual(flat_vec["mean_ret_1"], 0.0)
        self.assertAlmostEqual(flat_vec["std_ret_1"], 0.0)
        self.assertAlmostEqual(flat_vec["close_loc"], 0.5)

        up_closes = [100.0 + i for i in range(LOOKBACK_STEPS)]
        up_vec = compute_features(assemble_window(make_candles(up_closes))).as_dict()
        self.assertGreater(up_vec["ret_1"], 0.0)
        self.assertGreater(up_vec["ret_10"], 0.0)
        self.assertGreater(up_vec["mean_ret_1"], 0.0)

        down_closes = [200.0 - i for i in range(LOOKBACK_STEPS)]
        down_vec = compute_features(assemble_window(make_candles(down_closes))).as_dict()
        self.assertLess(down_vec["ret_1"], 0.0)
        self.assertLess(down_vec["ret_10"], 0.0)

    def test_zero_volume_and_rd_dynamics(self):
        volumes = [10.0] * (LOOKBACK_STEPS - 1) + [0.0]
        rds = [float(i) for i in range(LOOKBACK_STEPS)]
        vec = compute_features(
            assemble_window(make_candles([100.0] * LOOKBACK_STEPS, volumes=volumes, rds=rds))
        ).as_dict()
        self.assertEqual(vec["vol_ret_1"], -1.0)
        self.assertEqual(vec["rd_last"], float(LOOKBACK_STEPS - 1))
        self.assertEqual(vec["rd_delta_1"], 1.0)
        self.assertEqual(vec["rd_delta_5"], 5.0)
        self.assertEqual(vec["rd_delta_10"], 10.0)

    def test_future_rows_do_not_change_current_features(self):
        base = make_candles([100.0 + (i % 5) for i in range(LOOKBACK_STEPS)])
        current = compute_features(assemble_window(base))
        extended = list(base) + make_candles(
            [999.0, 1000.0],
            start_ts=base[-1].timestamp + 60_000,
            rds=[999.0, 1000.0],
            volumes=[999.0, 1000.0],
        )
        # Features must be computed only from the original closed window slice.
        again = compute_features(assemble_window(extended[:LOOKBACK_STEPS]))
        self.assertEqual(current.values, again.values)

        mutated_future = copy.deepcopy(extended)
        mutated_future[-1] = Candle(
            symbol="TEST",
            timestamp=mutated_future[-1].timestamp,
            rd_value=12345.0,
            open=1.0,
            high=2.0,
            low=0.5,
            close=1.5,
            volume=777.0,
            segment_id="TEST:0001",
        )
        unchanged = compute_features(assemble_window(mutated_future[:LOOKBACK_STEPS]))
        self.assertEqual(current.values, unchanged.values)

    def test_feature_order_matches_schema_constant(self):
        self.assertEqual(feature_order(), list(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), 19)
        self.assertEqual(FEATURE_SCHEMA_VERSION, "direction-features-v1")

    def test_reference_vector_fixture_is_reproducible(self):
        path = Path("fixtures/features/reference-vector.json")
        if not path.is_file():
            self.skipTest("reference vector fixture is not generated yet")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["data_origin"], "synthetic_fixture")
        window = window_from_matrix(
            symbol=payload["symbol"],
            timestamps=payload["timestamps"],
            matrix=payload["input_matrix"],
            segment_id=payload["segment_id"],
        )
        vector = compute_features(window)
        self.assertEqual(list(vector.names), payload["feature_names"])
        self.assertEqual(len(vector.values), len(payload["feature_values"]))
        for left, right in zip(vector.values, payload["feature_values"], strict=True):
            self.assertAlmostEqual(left, right, places=12)


class BaselineTests(unittest.TestCase):
    def test_majority_uses_train_only_and_tie_break(self):
        majority = MajorityBaseline().fit([-1, -1, 1, 1, 0])
        # NEUTRAL loses; -1 and 1 tied at 2 -> prefer SELL_HOLD by tie-break.
        self.assertEqual(majority.chosen_class, -1)
        pred = majority.predict()
        self.assertEqual(pred.prediction, -1)
        self.assertEqual(pred.method_version, MAJORITY_VERSION)
        self.assertAlmostEqual(sum(pred.probabilities), 1.0)
        self.assertEqual(pred.probabilities, (0.4, 0.2, 0.4))

        tied = MajorityBaseline().fit([-1, 0, 1])
        self.assertEqual(tied.chosen_class, 0)
        self.assertEqual(tied.predict().probabilities, (1 / 3, 1 / 3, 1 / 3))

    def test_rules_growth_fall_flat(self):
        rules = RulesBaseline().fit(return_lag=10, deadband=0.0005)
        up = make_candles([100.0] * (LOOKBACK_STEPS - 1) + [101.0])
        down = make_candles([100.0] * (LOOKBACK_STEPS - 1) + [99.0])
        flat = make_candles([100.0] * LOOKBACK_STEPS)

        up_pred = rules.predict_window(assemble_window(up))
        down_pred = rules.predict_window(assemble_window(down))
        flat_pred = rules.predict_window(assemble_window(flat))

        self.assertEqual(up_pred.prediction, 1)
        self.assertEqual(down_pred.prediction, -1)
        self.assertEqual(flat_pred.prediction, 0)
        self.assertEqual(up_pred.probabilities, (0.0, 0.0, 1.0))
        self.assertEqual(down_pred.probabilities, (1.0, 0.0, 0.0))
        self.assertEqual(flat_pred.probabilities, (0.0, 1.0, 0.0))
        self.assertEqual(up_pred.method_version, RULES_VERSION)

        features = compute_features(assemble_window(up))
        self.assertEqual(rules.predict_features(features).prediction, 1)

    def test_state_roundtrip_and_bundle(self):
        majority = MajorityBaseline().fit([0, 0, 1, -1, 0])
        rules = RulesBaseline().fit(return_lag=10, deadband=0.001)
        bundle = baselines_bundle_state(
            majority, rules, feature_schema_version=FEATURE_SCHEMA_VERSION
        )
        majority2 = MajorityBaseline.from_state(bundle["majority"])
        rules2 = RulesBaseline.from_state(bundle["rules"])
        self.assertEqual(majority2.predict().prediction, majority.predict().prediction)
        self.assertEqual(rules2.deadband, 0.001)
        self.assertEqual(bundle["probability_order"], ["p_sell_hold", "p_neutral", "p_buy_hold"])

    def test_deadband_selection_prefers_better_macro_f1(self):
        pairs = [(0.01, 1), (0.02, 1), (-0.01, -1), (-0.02, -1), (0.0, 0), (0.0001, 0)]
        chosen = select_rules_deadband(pairs, [0.00005, 0.005, 0.05])
        self.assertEqual(chosen, 0.005)

    def test_matrix_path_matches_candle_path(self):
        candles = make_candles([100.0 + i * 0.01 for i in range(LOOKBACK_STEPS)], rds=[0.1 * i for i in range(LOOKBACK_STEPS)])
        window = assemble_window(candles)
        via_matrix = window_from_matrix(
            symbol=window.symbol,
            timestamps=window.timestamps,
            matrix=window.matrix,
            segment_id=window.segment_id,
        )
        self.assertEqual(compute_features(window).values, compute_features(via_matrix).values)


if __name__ == "__main__":
    unittest.main()
