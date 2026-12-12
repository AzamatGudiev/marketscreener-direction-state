"""Transparent direction-state baselines for participant 3.

1. Majority / no-skill: constant class from eligible train frequencies.
2. Rule-based: signed close return inside the closed lookback vs a deadband.

Both methods return class codes {-1, 0, 1} and probabilities ordered as
SELL_HOLD, NEUTRAL, BUY_HOLD. Trainable state is serializable for inclusion in
the shared model bundle by participant 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .common import CLASSES, CLASS_NAMES, ValidationError
from .features import LOOKBACK_STEPS, Candle, FeatureVector, FeatureWindow, assemble_window, compute_features

PROBABILITY_NAMES = ("p_sell_hold", "p_neutral", "p_buy_hold")
CLASS_INDEX = {-1: 0, 0: 1, 1: 2}

MAJORITY_VERSION = "majority-v1"
RULES_VERSION = "rules-v1"

# Default deadband for the rule baseline; tune only on train/validation.
DEFAULT_RULES_RETURN_LAG = 10
DEFAULT_RULES_DEADBAND = 0.0005


@dataclass(frozen=True)
class BaselinePrediction:
    prediction: int
    probabilities: tuple[float, float, float]
    method_version: str
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "prediction": self.prediction,
            "class_name": CLASS_NAMES[self.prediction],
            "p_sell_hold": self.probabilities[0],
            "p_neutral": self.probabilities[1],
            "p_buy_hold": self.probabilities[2],
            "method_version": self.method_version,
            "reason": self.reason,
        }


def _normalize_probs(raw: Sequence[float]) -> tuple[float, float, float]:
    if len(raw) != 3:
        raise ValidationError("Probabilities must have length 3")
    total = float(sum(raw))
    if total <= 0:
        raise ValidationError("Probability mass must be positive")
    probs = tuple(value / total for value in raw)
    if abs(sum(probs) - 1.0) > 1e-9:
        # Fix residual drift on the last component.
        probs = (probs[0], probs[1], 1.0 - probs[0] - probs[1])
    return probs  # type: ignore[return-value]


def one_hot_probabilities(label: int) -> tuple[float, float, float]:
    if label not in CLASSES:
        raise ValidationError(f"Unsupported class {label}")
    values = [0.0, 0.0, 0.0]
    values[CLASS_INDEX[label]] = 1.0
    return values[0], values[1], values[2]


@dataclass
class MajorityBaseline:
    """Predict the most frequent eligible train class.

    Tie-break (documented): prefer NEUTRAL (0), then SELL_HOLD (-1), then
    BUY_HOLD (1). This keeps a no-skill baseline conservative when counts match.
    """

    version: str = MAJORITY_VERSION
    class_counts: dict[int, int] | None = None
    chosen_class: int | None = None
    probabilities: tuple[float, float, float] | None = None

    def fit(self, labels: Iterable[int]) -> "MajorityBaseline":
        counts = {-1: 0, 0: 0, 1: 0}
        total = 0
        for label in labels:
            if label not in CLASSES:
                raise ValidationError(f"Unsupported train label {label}")
            counts[label] += 1
            total += 1
        if total == 0:
            raise ValidationError("Majority baseline requires at least one train label")

        # Tie-break order: NEUTRAL, SELL_HOLD, BUY_HOLD.
        tie_order = (0, -1, 1)
        best = max(counts.values())
        chosen = next(cls for cls in tie_order if counts[cls] == best)
        probs = _normalize_probs([counts[-1], counts[0], counts[1]])

        self.class_counts = counts
        self.chosen_class = chosen
        self.probabilities = probs
        return self

    def predict(self) -> BaselinePrediction:
        if self.chosen_class is None or self.probabilities is None:
            raise ValidationError("Majority baseline is not fitted")
        return BaselinePrediction(
            prediction=self.chosen_class,
            probabilities=self.probabilities,
            method_version=self.version,
            reason="majority_train",
        )

    def predict_many(self, n: int) -> list[BaselinePrediction]:
        prediction = self.predict()
        return [prediction for _ in range(n)]

    def to_state(self) -> dict[str, object]:
        if self.chosen_class is None or self.probabilities is None or self.class_counts is None:
            raise ValidationError("Majority baseline is not fitted")
        return {
            "version": self.version,
            "class_counts": {str(k): v for k, v in self.class_counts.items()},
            "chosen_class": self.chosen_class,
            "probabilities": list(self.probabilities),
            "tie_break_order": [0, -1, 1],
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "MajorityBaseline":
        counts_raw = state.get("class_counts")
        if not isinstance(counts_raw, Mapping):
            raise ValidationError("Invalid majority state: class_counts")
        counts = {int(k): int(v) for k, v in counts_raw.items()}
        probs = state.get("probabilities")
        if not isinstance(probs, Sequence) or len(probs) != 3:
            raise ValidationError("Invalid majority state: probabilities")
        chosen = int(state["chosen_class"])
        version = str(state.get("version", MAJORITY_VERSION))
        return cls(
            version=version,
            class_counts=counts,
            chosen_class=chosen,
            probabilities=(float(probs[0]), float(probs[1]), float(probs[2])),
        )


@dataclass
class RulesBaseline:
    """Signed close return over `return_lag` bars vs a symmetric deadband.

    prediction:
      BUY_HOLD  if ret > deadband
      SELL_HOLD if ret < -deadband
      NEUTRAL   otherwise

    Probabilities are one-hot for the chosen class — intentionally transparent
    for the rule baseline comparison.
    """

    version: str = RULES_VERSION
    return_lag: int = DEFAULT_RULES_RETURN_LAG
    deadband: float = DEFAULT_RULES_DEADBAND

    def fit(self, *, return_lag: int | None = None, deadband: float | None = None) -> "RulesBaseline":
        if return_lag is not None:
            if not 1 <= return_lag < LOOKBACK_STEPS:
                raise ValidationError(f"return_lag must be in 1..{LOOKBACK_STEPS - 1}")
            self.return_lag = int(return_lag)
        if deadband is not None:
            if not (isinstance(deadband, (int, float)) and float(deadband) >= 0):
                raise ValidationError("deadband must be a nonnegative number")
            self.deadband = float(deadband)
        return self

    def _return_from_window(self, window: FeatureWindow) -> float:
        closes = [row[4] for row in window.matrix]
        base = closes[-1 - self.return_lag]
        last = closes[-1]
        if base == 0:
            raise ValidationError("Cannot compute rule return with zero base close")
        return (last / base) - 1.0

    def _return_from_features(self, features: FeatureVector) -> float:
        name = f"ret_{self.return_lag}"
        mapping = features.as_dict()
        if name not in mapping:
            raise ValidationError(
                f"Rules baseline lag {self.return_lag} needs feature {name}; "
                "adjust FEATURE_NAMES or return_lag"
            )
        return mapping[name]

    def predict_from_return(self, ret: float) -> BaselinePrediction:
        deadband = self.deadband
        if ret > deadband:
            prediction = 1
        elif ret < -deadband:
            prediction = -1
        else:
            prediction = 0
        return BaselinePrediction(
            prediction=prediction,
            probabilities=one_hot_probabilities(prediction),
            method_version=self.version,
            reason=f"close_return_lag_{self.return_lag}_deadband_{self.deadband}",
        )

    def predict_window(self, window: FeatureWindow) -> BaselinePrediction:
        return self.predict_from_return(self._return_from_window(window))

    def predict_features(self, features: FeatureVector) -> BaselinePrediction:
        return self.predict_from_return(self._return_from_features(features))

    def predict_candles(self, candles: Sequence[Candle]) -> BaselinePrediction:
        return self.predict_window(assemble_window(candles))

    def to_state(self) -> dict[str, object]:
        return {
            "version": self.version,
            "return_lag": self.return_lag,
            "deadband": self.deadband,
            "rule": "BUY if ret>deadband; SELL if ret<-deadband; else NEUTRAL",
            "feature_used": f"ret_{self.return_lag}",
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "RulesBaseline":
        return cls(
            version=str(state.get("version", RULES_VERSION)),
            return_lag=int(state.get("return_lag", DEFAULT_RULES_RETURN_LAG)),
            deadband=float(state.get("deadband", DEFAULT_RULES_DEADBAND)),
        ).fit()


def baselines_bundle_state(
    majority: MajorityBaseline,
    rules: RulesBaseline,
    *,
    feature_schema_version: str,
) -> dict[str, object]:
    """State blob for participant 4 to embed into artifacts/model.joblib."""
    return {
        "feature_schema_version": feature_schema_version,
        "majority": majority.to_state(),
        "rules": rules.to_state(),
        "probability_order": list(PROBABILITY_NAMES),
        "class_order": [CLASS_NAMES[c] for c in CLASSES],
    }


def select_rules_deadband(
    labelled_returns: Sequence[tuple[float, int]],
    candidates: Sequence[float],
) -> float:
    """Pick a deadband on train/validation pairs of (ret, label) by macro-F1.

    This helper does not look at test. Empty input raises.
    """
    if not labelled_returns:
        raise ValidationError("Need labelled returns to select a deadband")
    if not candidates:
        raise ValidationError("Need deadband candidates")

    best_deadband = float(candidates[0])
    best_score = -1.0
    for deadband in candidates:
        rules = RulesBaseline().fit(deadband=float(deadband))
        # confusion counts per true class
        tp = {-1: 0, 0: 0, 1: 0}
        support = {-1: 0, 0: 0, 1: 0}
        pred_count = {-1: 0, 0: 0, 1: 0}
        for ret, label in labelled_returns:
            if label not in CLASSES:
                raise ValidationError(f"Unsupported label {label}")
            pred = rules.predict_from_return(ret).prediction
            support[label] += 1
            pred_count[pred] += 1
            if pred == label:
                tp[label] += 1
        f1s = []
        for cls in CLASSES:
            precision = tp[cls] / pred_count[cls] if pred_count[cls] else 0.0
            recall = tp[cls] / support[cls] if support[cls] else 0.0
            f1s.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
        score = sum(f1s) / 3.0
        if score > best_score or (score == best_score and deadband < best_deadband):
            best_score = score
            best_deadband = float(deadband)
    return best_deadband


def predict_rules_from_window_features(window: FeatureWindow, rules: RulesBaseline) -> BaselinePrediction:
    """Convenience path: features first, then rules (same return feature)."""
    features = compute_features(window)
    return rules.predict_features(features)
