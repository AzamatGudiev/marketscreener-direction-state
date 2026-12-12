"""Run python scripts/participant4_demo.py for an isolated synthetic replay."""

import csv
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEMO_VERSION = "synthetic-demo-v1"


def _candles(rng, start, size, offset):
    """Vary trend, noise, volume and RD independently of the future label."""
    from marketscreener.common import MINUTE_MS

    price = 40.0 + offset * 8
    result = []
    for i in range(size):
        direction = (0, 1, 0, -1)[(i // 35 + offset) % 4]
        opening = price
        price *= 1 + direction * 0.00055 + rng.gauss(0, 0.00048)
        high = max(opening, price) * (1 + rng.random() * 0.0003)
        low = min(opening, price) * (1 - rng.random() * 0.0003)
        volume = 0 if i % 9 == 0 else rng.lognormvariate(3, 0.7)
        rd = math.sin(i / 16 + offset) + rng.gauss(0, 0.2)
        result.append((start + i * MINUTE_MS, price, True, rd, opening, high, low, price, volume))
    return result


def prepare_demo(root: Path) -> None:
    """Populate an empty scratch directory or refresh this script's own demo."""
    from marketscreener.common import load_json, utc_ms, write_json
    from marketscreener.data.prepare import write_segment
    from marketscreener.records import LABEL_COLUMNS
    from marketscreener.training_data import HISTORY_COLUMNS

    root = Path(root).absolute()
    manifest = root / "manifests/dataset-manifest.json"
    if root.resolve() == PROJECT or root.is_symlink() or root.is_junction():
        raise ValueError("Demo needs a separate local directory")
    if root.exists() and any(root.iterdir()):
        marker = load_json(manifest) if manifest.is_file() else {}
        if (marker.get("dataset_version") != DEMO_VERSION or marker.get("data_origin") != "synthetic_fixture"
                or any(p.is_symlink() or p.is_junction() for p in root.rglob("*"))):
            raise ValueError("Refusing to overwrite an unrelated directory or follow links")

    config = load_json(PROJECT / "configs/training.json")
    for key in ("history", "labels", "model_directory", "prediction_directory", "split_config", "evaluation_config"):
        if not (root / config[key]).resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{key} must stay in the demo directory")
    config["workers"] = 1
    for path in ("configs/split.json", "configs/evaluation.json", "manifests/feature-schema.json",
                 "manifests/label-definition.json", "templates/model-card.template.json",
                 "docs/metrics.md", "docs/temporal-validation.md"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / path, root / path)
    write_json(root / "configs/training.json", config)
    split = load_json(root / "configs/split.json")
    definition = load_json(root / "manifests/label-definition.json")
    rng = random.Random(config["seed"])
    directory = root / "data/derived"
    directory.mkdir(parents=True, exist_ok=True)
    audit = {"classes": Counter(), "exclusion_reasons": Counter()}
    total = 0
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as history, \
            (directory / "labels.csv").open("w", newline="", encoding="utf-8") as labels:
        hw, lw = csv.writer(history), csv.writer(labels)
        hw.writerow(HISTORY_COLUMNS)
        lw.writerow(LABEL_COLUMNS)
        for offset, symbol in enumerate(("DEMO_A", "DEMO_B", "DEMO_C")):
            for name, size in (("train", 450), ("validation", 250)):
                rows = _candles(rng, utc_ms(split[name]["start"]), size, offset)
                write_segment(lw, hw, symbol, rows, f"{symbol}:{name}", 64,
                              definition["horizon_bars"], definition["deadband"]["parameters"]["fraction"],
                              definition["persistence"]["fraction"], audit, name == "train")
                total += len(rows)
    write_json(manifest, {"dataset_version": DEMO_VERSION, "data_origin": "synthetic_fixture",
                          "rows": total})


def main():
    from marketscreener.common import sha256_file
    from marketscreener.predict import generate
    from marketscreener.train import train

    root = PROJECT / ".build/participant-4-demo"
    if root.resolve() != root:
        raise ValueError("The demo directory must stay inside the checkout")
    prepare_demo(root)
    config = root / "configs/training.json"
    print("Проверка на искусственных свечах. Рыночное качество не оценивается.")
    train(root, config, fixture=True)
    before = {name: sha256_file(root / f"data/predictions/validation-{name}.csv")
              for name in ("model", "majority", "rules")}
    paths = generate(root, config, "validation", allow_fixture=True)
    if before != {name: sha256_file(path) for name, path in paths.items()}:
        raise RuntimeError("Reloaded model did not reproduce the three validation CSVs")
    print(f"SHA-256 трёх CSV совпали после повторной загрузки. Демо в {root}")


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT / "src"))
    main()
