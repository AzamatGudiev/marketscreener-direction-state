# Передача участника 3 — признаки и baseline

Код, схема, параметры baseline, тесты и validation-оценка находятся в
репозитории. Большие CSV прогнозов (`data/predictions/`) в Git не хранятся:
их воспроизводит команда ниже.

## Что брать

| Кому | Файлы | Как использовать |
| --- | --- | --- |
| Участник 4 | `src/marketscreener/features.py`, `baselines.py`, `baseline_export.py`, `manifests/feature-schema.json`, `manifests/baseline-params.json` | Собрать окно → `compute_features` → обучить модель. Baseline state включить в `artifacts/model.joblib`. CSV majority/rules можно пересобрать экспортером. |
| Участник 5 | `assemble_window` / `window_from_matrix`, `compute_features`, `fixtures/features/reference-vector.json` | На том же окне должен получиться тот же вектор `feature_values` и тот же порядок имён. |
| Участник 1 | `reports/features-baselines.md`, `reports/validation-baselines/`, тесты | Независимая проверка причинности и baseline-метрик без основной модели. |
| Участник 6 | отчёт + этот handoff | Простыми словами: признаки только из прошлого окна 64; majority = самый частый класс train; rules = доходность close за 10 минут vs порог. |

## Публичный интерфейс

```python
from marketscreener.features import assemble_window, compute_features, FEATURE_NAMES
from marketscreener.baselines import MajorityBaseline, RulesBaseline
from marketscreener.common import load_json

window = assemble_window(candles_64)          # один symbol + segment_id, без дыр
vector = compute_features(window)             # FeatureVector
assert vector.names == FEATURE_NAMES

params = load_json("manifests/baseline-params.json")
majority = MajorityBaseline.from_state(params["majority"]).predict()
rules = RulesBaseline.from_state(params["rules"]).predict_window(window)
# probabilities всегда (p_sell_hold, p_neutral, p_buy_hold)
```

Нормализацию признаков участник 4 учит только на train и кладёт в bundle.
Сырой вектор до нормализации всегда считает общая функция выше.

`fixtures/features/reference-vector.json` содержит искусственное окно для
публичной проверки интерфейса. Реальное окно экспортируется только локально
в `data/derived/feature-reference.json` и передаётся внутри команды.
CLI экспортера допускает train/validation; финальный test проводится только
после фиксации релиза по общему протоколу.

## Воспроизведение baseline на validation

```sh
PYTHONPATH=src python -m marketscreener.baseline_export --split validation
PYTHONPATH=src python scripts/project.py evaluate \
  --labels data/derived/labels.csv \
  --predictions data/predictions/validation-rules.csv \
  --majority data/predictions/validation-majority.csv \
  --split validation --run-kind development \
  --output reports/validation-baselines --overwrite
PYTHONPATH=src python -m unittest tests.test_features_baselines tests.test_baseline_export -v
```

В этом development-отчёте слот `model` = rules-v1 (основной ML ещё нет).
Сравнение показывает, что rules лучше majority по primary metric Macro F1.

## Зафиксированные факты

- Схема: `direction-features-v1` (19 признаков, окно 64, без label/signal_barrier/future).
- Majority `majority-v1`: класс NEUTRAL, обучен на 4 461 767 eligible train.
- Rules `rules-v1`: `ret_10`, deadband `0.0005` (стартовый; менять только на train/validation).
- Validation: 1 600 697 примеров, покрытие 100%, gaps/invalid у rules = 0.
- Эталон для сервиса: `fixtures/features/reference-vector.json` (symbol `0G`).
