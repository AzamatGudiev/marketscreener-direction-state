# Признаки и baseline (участник 3)

Статус: draft для интеграции с участниками 4 и 5.  
Версия схемы признаков: `direction-features-v1`.  
Код: `src/marketscreener/features.py`, `src/marketscreener/baselines.py`.  
Манифест: `manifests/feature-schema.json`.

## Входы

Используются производные участника 2:

- `data/derived/history.csv` — `symbol,timestamp,rd_value,open,high,low,close,volume,segment_id`
- `data/derived/labels.csv` — включая `eligible` и `exclusion_reason`
- общие границы `configs/split.json` через `SplitPlan.reason`

`eligible=true` означает полное окно 64, непрерывное будущее для метки и валидные
значения. Обучение majority и подбор порога rules допускаются только на
train / validation после `SplitPlan.reason`; test не используется для настройки.

## Окно

- 64 закрытые минутные свечи одного `symbol` и одного `segment_id`
- порядок oldest → newest
- колонки матрицы: `rd_value, open, high, low, close, volume`
- разрыв по времени или смена сегмента отклоняют окно
- ключ прогноза — `window_end_timestamp` последней свечи; `as_of = timestamp + 60000`

## Признаки

19 причинных признаков внутри окна: доходности close на лагоах 1/3/5/10/20/32,
среднее и std однобарных доходностей, средние и последние range/body, динамика
объёма, последний RD и его изменения, положение close в диапазоне последней
свечи. Формулы и обработка нулей зафиксированы в `feature-schema.json`.

Запрещено: будущие бары после конца окна, `label`, `signal_barrier`.

Обучаемая нормализация — зона участника 4 (`fit_on=train_only`, параметры в
`artifacts/model.joblib`). Сервис применяет сохранённые параметры, а сырой
вектор всегда считает общей функцией `compute_features`.

## Baseline

### Majority `majority-v1`

Частоты классов только на пригодном train. Прогноз — константный класс с
эмпирическими вероятностями `(p_sell_hold, p_neutral, p_buy_hold)`.  
Правило ничьей: `NEUTRAL`, затем `SELL_HOLD`, затем `BUY_HOLD`.

### Rules `rules-v1`

`ret = close[-1]/close[-1-lag] - 1`, стартовые параметры `lag=10`,
`deadband=0.0005` (как ориентир разметки, не копия метки).  
`BUY` если `ret > deadband`, `SELL` если `ret < -deadband`, иначе `NEUTRAL`.  
Вероятности one-hot. Порог можно уточнить хелпером `select_rules_deadband` на
train/validation вместе с участником 4.

Состояние обоих методов сериализуется через `baselines_bundle_state(...)` для
включения в общий bundle.

## Validation без основной модели

Прогон официальным оценщиком участника 1 на eligible validation
(1 600 697 примеров, покрытие 100%). В отчёте слот `model` временно занят
`rules-v1`, потому что обучаемой модели ещё нет.

| Метод | Macro F1 | Accuracy (e2e) | Комментарий |
| --- | ---: | ---: | --- |
| majority-v1 | 0.1902 | 0.3993 | Всегда NEUTRAL; высокий accuracy из-за доли NEUTRAL |
| rules-v1 | 0.3127 | 0.3178 | Лучше majority по primary metric Macro F1 (+0.1225) |

Per-class F1 rules: SELL 0.344, NEUTRAL 0.255, BUY 0.339.  
Полный отчёт: `reports/validation-baselines/`.  
Команда воспроизведения: `docs/participant-3-handoff.md`.

Вывод для защиты: признаки и сборка окна работают на реальных данных без
пропусков; прозрачный rules уже полезнее no-skill majority по Macro F1.
Это не заменяет сравнение с ML участника 4 и не использует test.

## Проверки

```sh
PYTHONPATH=src python -m unittest tests.test_features_baselines tests.test_baseline_export -v
```

Покрыто: рост / падение / flat, нулевой объём, gap и смена сегмента, неизменность
признаков при добавлении будущих строк, порядок признаков, round-trip состояния
baseline, экспорт CSV и порядок вероятностей классов.

## Передача дальше

| Кому | Что |
| --- | --- |
| Участник 4 | `features.py`, `baselines.py`, схема, `baselines_bundle_state`, согласование deadband и нормализации |
| Участник 5 | `assemble_window` / `window_from_matrix` + `compute_features`; тот же порядок признаков |
| Участник 1 | описание причинности и версии методов |
| Участник 6 | этот отчёт + простые формулировки признаков/baseline |

Фактические частоты eligible train (`SplitPlan.reason` is None), n=4 461 767:

| Класс | Count | Share |
| --- | ---: | ---: |
| SELL_HOLD (-1) | 1 376 529 | 30.85% |
| NEUTRAL (0) | 1 786 770 | 40.05% |
| BUY_HOLD (1) | 1 298 468 | 29.10% |

Выбранный majority-класс: **NEUTRAL**. Состояние сохранено в
`manifests/baseline-params.json` для включения участником 4 в bundle.
