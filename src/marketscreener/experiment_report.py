"""Publish validation-only diagnostics from participant 1's evaluator."""

import csv
from html import escape
from pathlib import Path

from .common import CLASS_NAMES, ValidationError


METHODS = {"model": "Модель", "majority": "Частый класс", "rules": "Правило"}


def _number(value, spec=".4f"):
    return "—" if value is None else format(value, spec)


def _accuracy(metric):
    return metric["end_to_end"]["accuracy_with_missing_as_wrong"]


def _table(title, headers, rows):
    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "| --- " * len(headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |")
    return [*lines, ""]


def _charts(directory, metrics, period, origin):
    """Portable vector graphics with data source and scope on each slide."""
    ink, muted, green = "#152e45", "#465f72", "#087865"

    def label(x, y, value, size=20, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')

    def box(x, y, width, height, color, opacity=1):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" '
                   f'fill="{color}" opacity="{opacity}"/>')

    def start(title):
        svg.clear()
        svg.append('<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="550" '
                   'viewBox="0 0 1100 550" font-family="Arial, sans-serif">')
        svg.append(f"<title>{escape(title + ' · ' + origin)}</title>")
        box(0, 0, 1100, 550, "#f7fafc")
        label(44, 44, f"1m   /   {origin}   /   {period} UTC", 19, green, 700)
        label(44, 98, title, 36, ink, 700)

    def finish(name, note):
        label(44, 475, note, 18)
        label(44, 514, "Источник данных — marketscreener.evaluation.evaluate_suite   ·   validation", 17, muted)
        (directory / name).write_text("\n".join([*svg, "</svg>", ""]), encoding="utf-8")

    svg = []
    start("Три метода на одних и тех же окнах")
    for x, name in [(44, "Метод"), (252, "Macro F1  ·  от 0 до 1"), (732, "Accuracy"), (920, "Покрытие")]:
        label(x, 166, name, 19, muted, 700)
    for i, (method, name) in enumerate(METHODS.items()):
        m = metrics[method]
        y = 229 + i * 84
        score = m["covered"]["macro_f1"]
        label(44, y, name, 24, ink, 700)
        box(252, y - 22, 320, 24, "#dce6ec")
        box(252, y - 22, 320 * (score or 0), 24, (green, "#677e98", "#3069a4")[i])
        label(593, y, _number(score), 23, ink, 700)
        label(732, y, _number(_accuracy(m)), 23)
        label(920, y, _number(m["coverage"], ".2%"), 23)
    finish("comparison.svg", "Macro F1 учитывает только полученные ответы. В сквозной accuracy пропуски считаются ошибками.")

    start("Какие классы путает модель")
    covered = metrics["model"]["covered"]
    labels = covered["class_order"]
    label(44, 164, "Эталон ↓   Прогноз →", 18, muted, 700)
    for i, row in enumerate(covered["confusion_matrix"]):
        y = 180 + i * 86
        label(380 + 270 * i, 164, labels[i], 20, muted, 700, "middle")
        label(44, y + 46, labels[i], 22, ink, 700)
        for j, count in enumerate(row):
            x = 380 + 270 * j
            fraction = count / sum(row) if sum(row) else None
            box(x - 129, y, 258, 78, green if i == j else "#dc6544", .07 + .42 * (fraction or 0))
            label(x, y + 33, f"{count:,}".replace(",", " "), 27, ink, 700, "middle")
            label(x, y + 61, _number(fraction, ".1%"), 19, ink, 400, "middle")
    finish("confusion.svg", "В ячейках число ответов и доля внутри строки. Зелёная диагональ показывает верные прогнозы.")


def _symbol_report(path, results, origin):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["origin", "symbol", "method", "expected", "coverage", "macro_f1", "accuracy_e2e",
                         "false_switch_rate", "missed_switch_rate", "mean_delay_minutes"])
        for symbol in sorted(results["model"]["by_symbol"]):
            for name in METHODS:
                m = results[name]["by_symbol"][symbol]
                events = m["state_changes"]
                writer.writerow([origin, symbol, name, m["expected_examples"], m["coverage"],
                                 m["covered"]["macro_f1"], _accuracy(m), events["false_switch_rate"],
                                 events["missed_switch_rate"], events["mean_detection_delay_minutes"]])


def write_report(root: Path, evaluation: dict, card: dict, experiments: list[dict], slices: dict) -> None:
    """Write a Markdown card, two SVG figures and all validation symbols."""
    if evaluation["split"] != "validation" or evaluation.get("is_real_final_model_evaluation"):
        raise ValidationError("Participant 4 reports only accept validation results")
    fixture = card["data_origin"] == "synthetic_fixture" or evaluation["run_kind"] == "fixture_smoke"
    origin = "Проверка на искусственных данных" if fixture else "Валидация на рыночных данных"
    results = evaluation["results"]
    metrics = {name: results[name]["overall"] for name in METHODS}
    model = metrics["model"]
    covered = model["covered"]
    days = sorted(results["model"]["by_day"])
    period = days[0] if len(days) == 1 else f"{days[0]} — {days[-1]}"
    directory = root / "reports" / "participant-4"
    directory.mkdir(parents=True, exist_ok=True)
    _charts(directory, metrics, period, origin)
    _symbol_report(directory / "by-symbol.csv", results, origin)

    def counts(values):
        return ", ".join(f"{key} ({n})" for key, n in values.items()) or "нет"

    lines = [
        "# Состояние рынка на 1m", "", f"**{origin} · {period} UTC.** Финальная оценка test проводится отдельно.", "",
        f"Выбран `{card['selected_candidate']}` ({card['algorithm']}). {card['selection_reason']}", "",
        f"Число пригодных окон — {model['expected_examples']}. Ответов модели — {model['predicted_examples']}. "
        f"Статусы по ожидаемому индексу — {counts(model['status_counts'])}.", "",
        "![Сравнение методов](participant-4/comparison.svg)", "",
    ]
    lines += _table("Сравнение на validation", ["Метод", "Macro F1", "Покрытие", "Сквозная accuracy", "Log loss", "Brier"], (
        (METHODS[k], _number(m["covered"]["macro_f1"]), _number(m["coverage"], ".2%"), _number(_accuracy(m)),
         _number(m["covered"]["log_loss"]), _number(m["covered"]["mean_multiclass_brier"]))
        for k, m in metrics.items()))
    for method in ("majority", "rules"):
        delta = evaluation["comparisons"][method]["covered_macro_f1_difference"]
        if delta is not None:
            lines += [f"Разница Macro F1 модели относительно метода «{METHODS[method]}» составляет **{delta:+.4f}**.", ""]
    lines += ["Macro F1 усредняет F1 трёх классов среди ответов OK. При разном покрытии наборы ответов могут "
              "отличаться. Сквозная accuracy учитывает пропуски как ошибки. Прочерк означает отсутствие оценки.", ""]
    lines += _table("Эксперименты на CPU", ["Кандидат", "RD", "Обучение, с", "Прогноз, с", "Macro F1", "Покрытие", "Accuracy", "Доля смен"], (
        (e["candidate"], "да" if e["use_rd"] else "нет", _number(e["fit_seconds"], ".2f"),
         _number(e["predict_seconds"], ".2f"), _number(e["macro_f1"]), _number(e["coverage"], ".2%"),
         _number(e["accuracy"]), _number(e["switch_rate"], ".2%")) for e in experiments))
    lines += ["Доля смен рассчитана среди соседних минутных ответов одного инструмента. "
              "Ниже ложные смены оцениваются отдельно по совпадениям с эталоном.", ""]
    for algorithm in sorted({e["algorithm"] for e in experiments}):
        variants = [e for e in experiments if e["algorithm"] == algorithm and e["macro_f1"] is not None]
        if len(variants) == 2 and variants[0]["use_rd"] != variants[1]["use_rd"]:
            without, with_rd = sorted(variants, key=lambda e: e["use_rd"])
            delta = with_rd["macro_f1"] - without["macro_f1"]
            lines += [f"Для `{algorithm}` разница Macro F1 между вариантами с RD и без RD равна **{delta:+.4f}**.", ""]
    lines += _table("Классы и ошибки", ["Метод", "Эталон", "Ожидалось", "Ответов", "Precision", "Recall", "F1",
                                      "Прогнозы −1 / 0 / 1"], (
        (METHODS[k], label, p["support_expected"], p["support_covered"], _number(p["precision"]),
         _number(p["recall"]), _number(p["f1"]), " / ".join(map(str, row)))
        for k, m in metrics.items() for label, row in zip(m["covered"]["class_order"],
                                                           m["covered"]["confusion_matrix"], strict=True)
        for p in [m["covered"]["per_class"][label]]))
    lines += ["![Матрица ошибок модели](participant-4/confusion.svg)", ""]
    labels = covered["class_order"]
    largest, i, j = max((n, i, j) for i, row in enumerate(covered["confusion_matrix"])
                        for j, n in enumerate(row) if i != j)
    if largest:
        lines += [f"Самая частая ошибка по числу ответов — прогноз {labels[j]} при эталоне {labels[i]} "
                  f"(число окон — {largest}). Частота зависит и от распространённости класса.", ""]
    lines += [f"Средняя максимальная вероятность — {_number(covered['mean_max_probability'])}. "
              f"Число ответов по интервалам уверенности — {counts(covered['confidence_histogram'])}. "
              "Калибровка требует отдельной проверки.", ""]
    lines += _table("Смена состояний", ["Метод", "Серия, мин", "Смены", "Ложные", "Доля ложных", "Доля пропусков", "Задержка, мин"], (
        (METHODS[k], _number(m["predicted_state_durations"]["mean_minutes"], ".2f"), s["predicted_switches"],
         s["false_switches"], _number(s["false_switch_rate"], ".2%"), _number(s["missed_switch_rate"], ".2%"),
         _number(s["mean_detection_delay_minutes"], ".2f"))
        for k, m in metrics.items() for s in [m["state_changes"]]))
    changes = model["state_changes"]
    lines += [f"По эталону средняя серия длится {_number(model['true_state_durations']['mean_minutes'], '.2f')} мин, "
              f"всего смен — {changes['true_switches']}. Короткие серии указывают на частую смену класса. "
              "Постоянный прогноз пропускает все смены. Задержка усредняет только совпадения с переходом "
              f"в тот же класс за последние {changes['match_window_minutes']} мин. Более ранний прогноз "
              "без совпадения тоже считается ложным.", ""]
    lines += _table("Macro F1 по дням", ["День UTC", "Окон", *METHODS.values(), "Покрытие модели"], (
        (day, results["model"]["by_day"][day]["expected_examples"],
         *(_number(results[k]["by_day"][day]["covered"]["macro_f1"]) for k in METHODS),
         _number(results["model"]["by_day"][day]["coverage"], ".2%")) for day in days))
    symbols = results["model"]["by_symbol"]
    lines += [f"[Показатели по инструментам](participant-4/by-symbol.csv) · всего {len(symbols)}.", ""]
    for grouping, name in [(results["model"]["by_day"], "по дням"), (symbols, "по инструментам")]:
        scores = sorted((m["covered"]["macro_f1"], key) for key, m in grouping.items() if m["predicted_examples"])
        if len(scores) >= 2:
            lines += [f"Macro F1 модели {name} меняется от {scores[0][0]:.4f} (`{scores[0][1]}`) "
                      f"до {scores[-1][0]:.4f} (`{scores[-1][1]}`).", ""]
    if slices:
        lines += _table("Дополнительные срезы модели", ["Условие", "Окон", "Macro F1", "Accuracy"], (
            (key, v["count"], _number(v["macro_f1"]), _number(v["accuracy"])) for key, v in slices.items()))
    train = {CLASS_NAMES[int(k)]: v for k, v in card["train_counts"].items()}
    lines += [
        "## Данные и воспроизведение", "",
        f"- Версии данных, меток и схемы — `{card['dataset_version']}`, `{card['label_definition_version']}`, "
        f"`{card['feature_schema_version']}`.",
        f"- Распределение классов train — {counts(train)}.",
        f"- Исключения при отборе validation — {counts(results['model']['excluded_counts'])}.",
        f"- Выбранные признаки ({len(card['selected_features'])} из {len(card['feature_names'])}) — "
        + ", ".join(f"`{feature}`" for feature in card["selected_features"]) + ".",
        f"- Модель `{card['model_version']}`, seed {card['seed']}, SHA-256 `{card['artifact_sha256']}`.",
        f"- Обучение — `{card['training_command']}`.",
        "- [Определения метрик](../docs/metrics.md) и [разбиение по времени](../docs/temporal-validation.md).",
        "", "## Ограничения", "",
        "Перекрывающиеся окна зависимы. Короткие истории дают меньше наблюдений и могут сильнее "
        "влиять на разброс метрик. Классификация направления не оценивает доходность.", "",
        *(f"- {note}" for note in card["limitations"]), "",
    ]
    (directory.parent / "model-card.md").write_text("\n".join(lines), encoding="utf-8")
