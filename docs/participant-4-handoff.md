# Участник 4 · модель направления на 1m

Версия `direction-v1` выбрана на validation. [Карточка и графики](../reports/model-card.md) ·
[Таблица экспериментов](../reports/participant-4/experiments.csv) ·
[Параметры поставки](../manifests/model-manifest.json) ·
[Метрики и ограничения](../manifests/model-card.json).

Используются `direction-labels-v1` участника 2 и `direction-features-v1` участника 3.
Проверено с кодом признаков и baseline из коммита `2bcc8ec`. Для установки нужны
`features.py`, `baselines.py`, `manifests/feature-schema.json` и `manifests/baseline-params.json`
из этой версии или их согласованный эквивалент. Копировать файлы других участников
поверх более свежего checkout не нужно.

## Среда

Запуск из корня проекта, Python 3.12, CPU. Проверено на Windows с Python 3.12.14.
Общая версия для CI записана в `.python-version`. Зависимости зафиксированы в
`requirements.txt`. Bootstrap команды создаёт окружение без pip, поэтому есть
отдельный шаг `ensurepip`. Если уже установлены Python 3.12 и pip, можно начать
с установки зависимостей в активированном окружении.

**PowerShell**

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "src"
py -3.12 scripts/bootstrap.py
$python = ".\.venv\Scripts\python.exe"
& $python -m ensurepip
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python scripts/project.py reproduce --mode smoke
```

**Linux и macOS**

```sh
python3.12 scripts/bootstrap.py
. .venv/bin/activate
export PYTHONPATH=src
python -m ensurepip
python -m pip install -r requirements.txt
python -m pip check
python scripts/project.py reproduce --mode smoke
```

Далее `python` означает интерпретатор этого окружения. В PowerShell используйте
`& $python` вместо `python`. Для проверки только кода без приватных данных выполните
`python scripts/participant4_demo.py`. Демо создаёт искусственные свечи, получает
метки от генератора участника 2, обучает четыре варианта и сверяет SHA-256 трёх CSV
после перезагрузки. Все результаты остаются в `.build/participant-4-demo/`.
В CI без ML-зависимостей модельные тесты пропускаются. Для приёмки нужны
установленные зависимости и запуск без пропусков модельных тестов.

## Участнику 5 · запуск уже обученной модели

1. Получить по закрытому каналу `artifacts/model.joblib` и
   `artifacts/validation-replay.json`. Первый файл содержит обученный комплект,
   второй — три реальных окна validation с временем воспроизведения и эталонными
   ответами. Для такого запуска весь датасет не нужен.
2. Сверить версию и SHA-256 с владельцем модели. Joblib допускает выполнение
   кода при загрузке, поэтому загружать можно только доверенный файл.
3. Выполнить проверку. Она сверяет контрольную сумму, манифест, карточку,
   локальные схемы, версии библиотек и ответ на каждом окне.

```sh
python scripts/verify_participant4.py --sha256 8ec512305094150a31c0535acb4be8751ac76194c40abb3610f1089645e98881
```

Это хеш переданного артефакта. При новом обучении сверять актуальный хеш из
карточки. Пример загрузки и воспроизведения из корня проекта при `PYTHONPATH=src`:

```python
from marketscreener.common import load_json
from marketscreener.model_bundle import load_bundle, predict_ready

bundle = load_bundle()  # один раз на старте сервиса
case = load_json("artifacts/validation-replay.json")["examples"][0]
result = predict_ready(bundle, case["request"], now_ms=case["now_ms"])
assert result["prediction"] == case["expected"]["prediction"]
assert all(abs(a - b) <= 1e-10 for a, b in zip(
    result["probabilities"], case["offline_probabilities"], strict=True
))
```

`load_bundle(root=...)` принимает путь к корню комплекта с `artifacts/` и
`manifests/`. В обычном режиме исключает демонстрационную модель. Ошибку старта
нужно отображать в readiness и не выдавать прогноз. Версия Python должна
совпадать до minor, версии библиотек — в точности. Признаки и классы
проверяются по порядку. Внутри bundle находятся sklearn Pipeline, имена
признаков до и после отбора, версии определений, входные хеши и состояния
`baselines.majority` и `baselines.rules`.

`predict_ready` принимает **один** элемент в полном [входном конверте](contracts.md).
Для пакета сначала проверьте весь запрос через `validate_request`, включая дубли.
Затем для каждого разрешённого элемента передайте копию конверта с
`items=[item]`. Реальные времена всех 64 точек обязательны. В рабочем запуске
не подставляйте сохранённое время. Пример выше использует явные исторические часы.

- Общая функция участника 3 вычисляет 19 признаков. Воспроизведение использует
  только сохранённый Pipeline без повторного обучения. Классы и вероятности
  следуют порядку SELL_HOLD (−1), NEUTRAL (0), BUY_HOLD (1).
- Функция возвращает поля модели, включая `status`, `reason`, обе временные
  привязки, версии, класс, вероятности и максимальную вероятность `confidence`.
  Сервис добавляет `schema_version`, `generated_at` и `processing_id` согласно
  [схеме ответа](../schemas/prediction.schema.json).
- При WARMUP, STALE или INVALID используйте причину валидатора. Для
  неподходящего запроса функция возбуждает `ValidationError`. Ошибка модели
  требует отказа, класс и вероятности остаются пустыми. Низкая уверенность
  корректного ответа сохраняется для анализа.
- Проверка `offline_vs_ready` охватывает путь от окна до модели. Транспорт,
  идемпотентность, перезапуск, тестовый получатель и реальный
  `reports/service-integration.json` остаются в зоне участника 5.

## Повторное обучение

В отдельной рабочей копии поместить производные CSV участника 2 в
`data/derived/history.csv` и `data/derived/labels.csv`. Если вместо них есть
оригинальный пакет по пути из `configs/data.json`, сначала выполнить
`python -m marketscreener.data.prepare --config configs/data.json`.
При получении файлов .gz распаковать их без изменения кодировки и перевода строк.
Входные хеши есть в `manifests/model-manifest.json`. Не открывать и не сохранять
эти CSV через редактор таблиц.

```sh
python scripts/project.py validate labels data/derived/labels.csv
python -m marketscreener.train --config configs/training.json
python -m marketscreener.predict --split validation
python scripts/verify_participant4.py
```

Обучение включает первичный экспорт и проверку общим оценщиком. Отдельная
команда `predict` пересчитывает прогнозы из сохранённого файла. Она нужна и
для общего `configs/pipeline.json`. В нём сохранилась прежняя нумерация
владельцев, команды совместимы с распределением на шесть участников.
При наличии релиза в `manifests/releases/` используйте отдельную копию для
экспериментов. Повторять обучение поверх зафиксированного артефакта нельзя.

### Как устроен эксперимент

- Сопоставляются отсортированные ключи `symbol,timestamp` и сегменты.
  Проверка формата и хеширование охватывают полные файлы. Таблицы признаков
  и целевых значений для выбора создаются только для train и validation.
  Признаки берутся из 64 закрытых свечей одного непрерывного участка.
  `signal_barrier` отсутствует во входной схеме.
- Train охватывает 1–15 октября 2026 UTC, validation — 17–21 октября.
  Решение доступно через минуту после начала бара, метка — ещё через 10 минут.
  `SplitPlan.reason` исключает первые 10 минут validation/test и метки,
  достигающие конца интервала. Это защищает границы при горизонте 10.
  [Подробности разбиения](temporal-validation.md).
- Сначала проверяются первые 20 000 пригодных train-строк в порядке
  ключей. Для v1 это инструмент `0G`. Затем обе модели обучаются заново
  на всех пригодных инструментах. Веса `balanced` вычисляются на train.
  У логистической регрессии StandardScaler обучается внутри Pipeline.
  Деревья используют исходные единицы, ранняя остановка отключена.
- Для каждой модели сравниваются все признаки и вариант с исключением
  четырёх `rd_*` из входа классификатора. Общая схема остаётся одинаковой.
  Свойства тестовой выборки в этих решениях не участвуют.
- Приоритет — Macro F1 на общем покрытии. В пределах 0,001 от максимума
  предпочтительна меньшая доля смен между соседними минутными ответами,
  затем вариант без RD и логистическая регрессия. Время прогонов записано
  для сопоставления затрат. Прямую частоту смен в журнале следует отличать
  от доли ложных смен у оценщика, которая требует сопоставления с эталоном.
- Majority заново проверяется по train. Для rules сохранена согласованная
  версия участника 3 с лагом 10 и порогом 0,0005. Это изменение цены за
  прошедшие 10 минут. Параметры не перенастраивались.

## Участнику 1 · независимая проверка

Получить из закрытой поставки `artifacts/`, три `data/predictions/validation-*.csv`
и полный отчёт `reports/validation/experiment-1/`. Для независимой оценки
достаточно исходных меток, трёх прогнозов и кода оценщика. Каталог для новой
оценки должен быть свободен.

```sh
python scripts/project.py split --labels data/derived/labels.csv --split validation --output data/derived/validation-index.csv
python scripts/project.py validate predictions data/predictions/validation-model.csv
python scripts/project.py validate predictions data/predictions/validation-majority.csv
python scripts/project.py validate predictions data/predictions/validation-rules.csv
python scripts/project.py evaluate --labels data/derived/labels.csv --predictions data/predictions/validation-model.csv --majority data/predictions/validation-majority.csv --rules data/predictions/validation-rules.csv --split validation --output reports/validation/independent-check
```

Контрольный размер каждого файла — 1 600 697 прогнозов без заголовка.
В карточке есть SHA-256 каждого CSV. Полный `evaluation.json` включает все
группы дней и инструментов, гистограммы и сопоставления событий.

### После фиксации релиза

Это отдельный этап **только по запросу тимлида**. Участник 3 и тимлид
подтверждают схему и переводят её статус из draft в frozen. Сама смена
статуса не меняет контрольный отпечаток формул в загрузчике. Любые изменения
содержания требуют повторного согласования. После проверки сервиса участник 1
выполняет [протокол freeze](final-evaluation.md) для `direction-v1`,
`majority-v1`, `rules-v1`. В неизменённой копии с теми же байтами файлов
и окончаниями строк выполнить последовательно:

```sh
python scripts/project.py verify-release manifests/releases/direction-v1.json
python -m marketscreener.predict --split test --release manifests/releases/direction-v1.json
```

Генератор проверит зафиксированные файлы, версии и SHA-256 истории. Три
`test-*.csv` получает только тимлид для `final_holdout`. При расхождении хешей
остановиться и сверить исходную копию релиза. Подбор после test запрещён.
Исходные данные, реальные окна, модель, прогнозы и локальные отчёты из
игнорируемых каталогов в Git не добавляются.
