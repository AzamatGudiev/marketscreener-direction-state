"""Train on chronological 1m data and publish a validation-only handoff."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import MajorityBaseline, RulesBaseline, baselines_bundle_state
from .common import ValidationError, load_json, sha256_file, write_json
from .evaluation import evaluate_suite, load_evaluation_config, markdown_report
from .experiment_report import write_report
from .experiments import diagnostics, run_candidates, train_probe
from .features import FEATURE_SCHEMA_VERSION
from .model_bundle import (
    ROOT, TOLERANCE, check_baselines, definitions, environment, input_hashes, load_bundle, selected_names,
)
from .predict import batch_probabilities, check_replay, export_predictions
from .splits import SplitPlan
from .training_data import build_tables


def _inputs(root, config, fixture):
    if (config["schema_version"] != "1.0.0" or config["feature_lookback_steps"] != 64
            or config["fit_preprocessing_on"] != "train_only" or config["select_model_on"] != "validation_only"
            or config["test_access_during_selection"] is not False or config["class_weight"] != "balanced"
            or config["boosting"]["early_stopping"] is not False or not 1 <= config["workers"] <= 8
            or config["train_probe_rows"] < 1 or not 0 <= config["macro_f1_tolerance"] < 1):
        raise ValidationError("Unsupported training or holdout policy")
    for key in ("history", "labels", "model_directory", "prediction_directory", "split_config", "evaluation_config"):
        if (Path(config[key]).is_absolute() or ".." in Path(config[key]).parts
                or not (root / config[key]).resolve().is_relative_to(root.resolve())):
            raise ValidationError(f"{key} must remain in this checkout")
    if any((root / "manifests/releases").glob("*.json")):
        raise ValidationError("A release already exists. Reproduce in a separate development checkout.")
    split = load_json(root / config["split_config"])
    plan = SplitPlan.from_dict(split)
    evaluation = load_evaluation_config(root / config["evaluation_config"])
    if (evaluation["primary_metric"] != "covered.macro_f1" or split["label_horizon_bars"] != 10
            or split["embargo_minutes_after_start"] != 10):
        raise ValidationError("Incompatible metric, horizon or embargo")
    dataset = load_json(root / "manifests/dataset-manifest.json")
    if fixture:
        if dataset.get("data_origin") != "synthetic_fixture" or root.resolve() == ROOT:
            raise ValidationError("Fixture training requires an isolated synthetic dataset")
    elif dataset["dataset_version"] != "marketscreener-2026-10-v1" or dataset.get("data_origin") == "synthetic_fixture":
        raise ValidationError("Unsupported dataset, use the separate demo for synthetic inputs")
    hashes = input_hashes(root, config)
    if not fixture:
        baseline_report = root / "reports/validation-baselines/evaluation.json"
        if baseline_report.exists() and hashes["labels"] != load_json(baseline_report)["labels_sha256"]:
            raise ValidationError("labels.csv differs from the participant 3 validation corpus")
    metadata = {
        **definitions(root), "environment": environment(), "input_sha256": hashes,
        "model_version": "synthetic-demo-v1" if fixture else config["model_version"],
        "dataset_version": dataset["dataset_version"], "seed": config["seed"],
        "data_origin": "synthetic_fixture" if fixture else "market",
    }
    return plan, metadata


def _baselines(root, train, fixture):
    majority = MajorityBaseline().fit(train.y.tolist())
    rules = RulesBaseline()
    if not fixture:
        supplied = load_json(root / "manifests/baseline-params.json")
        check_baselines(supplied)
        if (majority.to_state() != supplied["majority"]
                or len(train.y) != supplied["train_source"]["n_train_labels"]):
            raise ValidationError("Train frequencies disagree with participant 3")
        rules = RulesBaseline.from_state(supplied["rules"])
    state = baselines_bundle_state(majority, rules, feature_schema_version=FEATURE_SCHEMA_VERSION)
    check_baselines(state)
    return state


def fit_candidates(root, config, metadata, tables):
    real_train, validation = tables["train"], tables["validation"]
    fixture = metadata["data_origin"] == "synthetic_fixture"
    baselines = _baselines(root, real_train, fixture)
    if not fixture and len(validation.y) != 1_600_697:
        raise ValidationError("Validation coverage differs from the agreed v1 dataset")
    info = {k: metadata[k] for k in ("data_origin", "dataset_version", "feature_schema_version",
                                      "label_definition_version", "seed")}
    info["n_train"] = len(real_train.y)
    with threadpool_limits(limits=config["workers"]):
        probe = train_probe(real_train, config)
        records, winner, model = run_candidates(real_train, validation, config, info)
    manifest = {
        **metadata, "baselines": baselines, "selected_candidate": winner["candidate"],
        "algorithm": winner["algorithm"], "use_rd": winner["use_rd"],
        "selected_features": selected_names(winner["use_rd"]),
        "preprocessing": winner["preprocessing"], "parameters": winner["parameters"],
    }
    return manifest, model, records, probe


def publish(root, config, validation, manifest, model, records, probe):
    """Keep earlier outputs untouched if training, reload or validation fails."""
    scratch = root / ".build"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as name:
        stage = Path(name)
        inputs = ("manifests/feature-schema.json", "manifests/label-definition.json",
                  "templates/model-card.template.json")
        for path in inputs:
            (stage / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(root / path, stage / path)
        card = _evaluate_model(root, stage, config, validation, manifest, model, records, probe)
        for source in stage.rglob("*"):
            relative = source.relative_to(stage)
            if source.is_file() and relative.as_posix() not in inputs:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
    return card


def _evaluate_model(root, stage, config, validation, manifest, model, records, probe):
    """Round-trip the selected pipeline before using it for any handoff CSV."""
    directory = stage / config["model_directory"]
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "model.joblib"
    original = {**manifest, "pipeline": model}
    with threadpool_limits(limits=config["workers"]):
        before = batch_probabilities(original, validation)
    joblib.dump(original, artifact, compress=3)
    manifest = {**manifest, "artifact_sha256": sha256_file(artifact)}
    write_json(stage / "manifests/model-manifest.json", manifest)
    fixture = manifest["data_origin"] == "synthetic_fixture"
    restored = load_bundle(artifact, root=stage, allow_fixture=fixture)
    with threadpool_limits(limits=config["workers"]):
        after = batch_probabilities(restored, validation)
    if (not np.allclose(before, after, atol=TOLERANCE, rtol=0, equal_nan=True)
            or not np.array_equal(before.argmax(axis=1), after.argmax(axis=1))):
        raise ValidationError("Serialization changed validation probabilities or classes")
    replay = check_replay(restored, validation, after)
    replay["artifact_sha256"] = manifest["artifact_sha256"]
    write_json(directory / "validation-replay.json", replay)
    paths = export_predictions(stage / config["prediction_directory"], "validation", restored, validation, after)
    report_dir = stage / "reports/validation/experiment-1"
    report_dir.mkdir(exist_ok=True, parents=True)
    print("Running the shared validation evaluator for all three CSVs", flush=True)
    evaluation = evaluate_suite(root / config["labels"], paths, root / config["split_config"],
                                root / config["evaluation_config"], "validation",
                                "fixture_smoke" if fixture else "development")
    write_json(report_dir / "evaluation.json", evaluation)
    (report_dir / "evaluation.md").write_text(markdown_report(evaluation), encoding="utf-8")
    return finish(stage, config, manifest, records, probe, evaluation, diagnostics(validation, after))


def finish(root, config, manifest, records, probe, evaluation, slices):
    result = evaluation["results"]["model"]["overall"]
    score = result["covered"]["macro_f1"]
    winner = next(r for r in records if r["candidate"] == manifest["selected_candidate"])
    if (abs(score - winner["macro_f1"]) > 1e-12 or result["coverage"] != winner["coverage"]
            or result["covered"]["confusion_matrix"] != winner["confusion_matrix"]):
        raise ValidationError("Candidate and independent validation metrics disagree")
    for r in records:
        r["selected"] = r["candidate"] == winner["candidate"]
    experiment_dir = root / "reports/participant-4"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with (experiment_dir / "experiments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for r in records:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in r.items()})
    fixture = manifest["data_origin"] == "synthetic_fixture"
    reason = (
        f"При общем покрытии {result['coverage']:.2%} лучший Macro F1 среди кандидатов "
        f"составил {max(r['macro_f1'] for r in records):.5f}. В пределах {config['macro_f1_tolerance']} "
        "от лучшего результата приоритет у меньшей доли смен между соседними ответами, "
        "затем у варианта без RD и более дешёвой линейной модели. "
        f"Выбранный вариант дал Macro F1 {score:.5f}. "
        f"Пакетный прогноз по таблице validation занял {winner['predict_seconds']:.2f} с без расчёта признаков."
    )
    if any(v["covered_macro_f1_difference"] < 0 for v in evaluation["comparisons"].values()):
        reason += " Хотя бы один базовый метод выше по Macro F1. Преимущество ML не подтверждено."
    card = {
        **load_json(root / "templates/model-card.template.json"), **manifest,
        "status": "fixture_only" if fixture else "selected_on_validation", "owner": "participant_4",
        "training_command": ("python scripts/participant4_demo.py" if fixture
                             else "python -m marketscreener.train --config configs/training.json"),
        "split_config": config["split_config"], "train_probe": probe,
        "train_counts": manifest["baselines"]["majority"]["class_counts"],
        "selection_reason": reason, "validation_metrics": result, "comparisons": evaluation["comparisons"],
        "validation_slices": slices, "validation_index_sha256": evaluation["results"]["model"]["eligible_corpus_sha256"],
        "validation_csv_sha256": {k: v["prediction_file_sha256"] for k, v in evaluation["results"].items()},
        "final_test_metrics": None, "probabilities_calibrated": False,
        "limitations": [
            "Выбор сделан по validation. Test остаётся у тимлида до фиксации релиза.",
            "Вероятности при балансировке классов не калибровались. Низкая уверенность не означает NEUTRAL.",
            "Исторический RD может отличаться от динамического. Доступность RD на закрытии требует проверки.",
            "Время свечи принято за начало минуты UTC. Прогноз доступен только на закрытии.",
            "Одна общая модель для инструментов, без памяти о предыдущем ответе. Возможны частые смены класса.",
        ],
    }
    if fixture:
        card["limitations"].insert(0, "Искусственные данные служат только для проверки кода.")
    write_json(root / "manifests/model-card.json", card)
    write_report(root, evaluation, card, records, slices)
    return card


def train(root, config_path, *, fixture=False):
    root = Path(root)
    config = load_json(config_path)
    plan, metadata = _inputs(root, config, fixture)
    print("Joining history and labels for train and validation", flush=True)
    tables = build_tables(root / config["history"], root / config["labels"], plan,
                          ("train", "validation"), workers=config["workers"])
    fitted = fit_candidates(root, config, metadata, tables)
    del tables["train"]
    return publish(root, config, tables["validation"], *fitted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    args = parser.parse_args(argv)
    try:
        card = train(ROOT, args.config)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(card["model_version"], card["selected_candidate"], card["artifact_sha256"])


if __name__ == "__main__":
    main()
