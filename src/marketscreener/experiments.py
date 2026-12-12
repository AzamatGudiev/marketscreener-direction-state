"""Fixed CPU experiments on a shared validation index, never on the holdout."""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import CLASSES, MINUTE_MS, ValidationError
from .model_bundle import model_inputs, selected_names
from .predict import batch_probabilities


def _pipeline(kind, config):
    params = dict(config[kind], random_state=config["seed"], class_weight=config["class_weight"])
    if kind == "logistic":
        return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(**params))])
    return Pipeline([("model", HistGradientBoostingClassifier(**params))])


def _fit(model, x, y):
    if tuple(np.unique(y)) != CLASSES:
        raise ValidationError("All three target classes must be represented in train")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    if tuple(model.classes_) != CLASSES:
        raise ValidationError("Wrong probability order")
    return model


def train_probe(table, config):
    """First eligible train keys in contract order, limited before looking at scores."""
    n = min(len(table.y), config["train_probe_rows"])
    start = time.perf_counter()
    for kind in ("logistic", "boosting"):
        model = _fit(_pipeline(kind, config), table.x[:n], table.y[:n])
        if not np.isfinite(model.predict_proba(table.x[:8])).all():
            raise ValidationError("Non-finite training probe")
    return {"scope": "train_only", "rows": n, "order": "symbol,timestamp",
            "symbols": sorted(set(table.symbols[:n])), "seconds": time.perf_counter() - start}


def quality(target, probabilities):
    """Same 3-class F1 and end-to-end accuracy as the independent evaluator."""
    ok = np.isfinite(probabilities).all(axis=1)
    if not ok.any():
        return {"count": len(ok), "macro_f1": None, "accuracy": 0.0 if len(ok) else None,
                "coverage": 0.0 if len(ok) else None}
    predicted = probabilities[ok].argmax(axis=1)
    confusion = np.bincount((target[ok] + 1) * 3 + predicted, minlength=9).reshape(3, 3)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = 2 * confusion.diagonal() / np.maximum(denominator, 1)
    return {
        "count": len(ok), "coverage": float(ok.mean()),
        "accuracy": float(confusion.trace() / len(ok)), "macro_f1": float(f1.mean()),
        "class_f1": dict(zip(map(str, CLASSES), f1.tolist(), strict=True)),
        "confusion_matrix": confusion.tolist(),
    }


def diagnostics(table, probabilities):
    confidence = probabilities.max(axis=1)
    groups = {
        "Последняя свеча с нулевым объёмом": table.low_activity,
        "Последняя свеча с ненулевым объёмом": ~table.low_activity,
        "От 64 до 128 свечей с начала сегмента": table.short_history,
        "Сегмент длиннее 128 свечей к моменту прогноза": ~table.short_history,
        "Уверенность ниже 0,50": confidence < .5,
        "Уверенность от 0,50": confidence >= .5,
    }
    return {name: quality(table.y[mask], probabilities[mask]) for name, mask in groups.items()}


def _switch_rate(table, probabilities):
    ok = np.isfinite(probabilities).all(axis=1)
    consecutive = ((table.symbols[:-1] == table.symbols[1:]) &
                   (np.diff(table.timestamps) == MINUTE_MS) & ok[:-1] & ok[1:])
    switches = np.diff(probabilities.argmax(axis=1)) != 0
    return float(switches[consecutive].mean()) if consecutive.any() else None


def choose(records, tolerance):
    """All candidates use the same successful windows. Do not rank using wall time."""
    best = max(record["macro_f1"] for record in records)
    shortlist = [r for r in records if r["macro_f1"] >= best - tolerance]
    return min(shortlist, key=lambda r: (
        r["switch_rate"] if r["switch_rate"] is not None else 1.0,
        r["use_rd"], r["algorithm"] != "LogisticRegression", -r["macro_f1"],
    ))


def run_candidates(train, validation, config, metadata):
    records, models = [], {}
    for kind in ("logistic", "boosting"):
        for use_rd in (True, False):
            name = kind + ("-rd" if use_rd else "-no-rd")
            print(f"Fitting {name} on {len(train.y)} eligible train windows", flush=True)
            selected = selected_names(use_rd)
            start = time.perf_counter()
            model = _fit(_pipeline(kind, config), model_inputs(train.x, selected), train.y)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = batch_probabilities({"pipeline": model, "selected_features": selected}, validation)
            predict_seconds = time.perf_counter() - start
            score = quality(validation.y, probabilities)
            if score["macro_f1"] is None:
                raise ValidationError("No validation answers")
            records.append({
                **metadata, "candidate": name, "algorithm": type(model["model"]).__name__,
                "use_rd": use_rd, "parameters": model["model"].get_params(),
                "preprocessing": "StandardScaler" if kind == "logistic" else "none",
                "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                "switch_rate": _switch_rate(validation, probabilities), **score,
            })
            models[name] = model
    winner = choose(records, config["macro_f1_tolerance"])
    return records, winner, models[winner["candidate"]]
