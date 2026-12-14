# Сервис инференса (участник 5)

Сервис принимает окно из 64 закрытых минутных свечей во внутреннем формате
([схема запроса](../schemas/input.schema.json)) и возвращает прогноз по
[схеме ответа](../schemas/prediction.schema.json). Внешний API MarketScreener
пока не подтверждён, поэтому проверен только внутренний контракт и локальный получатель.

```
запрос -> validate_request (участник 1) -> predict_ready (участник 4)
          └ общая функция признаков (участник 3) -> модель -> ответ -> тестовый получатель
```

Сервис не содержит своей копии признаков или модели: он вызывает тот же путь,
который участник 4 сверил с офлайн-прогнозами.

## Подготовка

Python 3.12, из корня проекта. Модель и данные в Git не хранятся, их передают отдельно.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# от участника 4: artifacts/model.joblib, artifacts/validation-replay.json
# от участника 2 (только для сквозного теста): data/derived/history.csv
```

Ожидаемый SHA-256 модели записан в `configs/service.json` (`model_sha256`), его можно
переопределить переменной `MARKETSCREENER_MODEL_SHA256`. Если модели нет, она повреждена
или не совпадает хеш, версия Python или библиотек, сервис запускается, но `/ready`
отвечает 503 с причиной, а прогнозы получают статус `MODEL_UNAVAILABLE`.

## Запуск и остановка

```sh
PYTHONPATH=src .venv/bin/python -m marketscreener.service --config configs/service.json
# исторические окна проверяются с фиксированными часами воспроизведения:
PYTHONPATH=src .venv/bin/python -m marketscreener.service --now 2026-10-17T12:01:00Z
```

Остановка: Ctrl+C или SIGTERM. Журнал пишется в консоль, одна JSON-строка на окно:
processing_id, инструмент, окно, версия модели, статус, причина, время обработки.

## Демонстрация

Во втором терминале, сервис запущен с `--now 2026-10-17T12:01:00Z`:

```sh
curl localhost:8080/health          # процесс жив
curl localhost:8080/ready           # модель и схемы загружены, версии и SHA-256
curl -X POST localhost:8080/predict --data-binary @fixtures/contracts/ready-request.json
```

`ready-request.json` — искусственное окно TEST_A, не рыночные данные. Ответ содержит
класс, вероятности в порядке SELL_HOLD, NEUTRAL, BUY_HOLD, confidence (максимальная
вероятность, оценка модели, а не гарантия точности), версии и processing_id.

Отказы (класс и вероятности пустые, причина заполнена):

| Что показать | Как получить | Статус |
| --- | --- | --- |
| Окно устарело | запустить сервис с `--now 2026-10-17T12:03:01Z` | `STALE` |
| Пропущена минута, NaN, неверные колонки | изменить файл запроса | `INVALID` |
| Источник прислал неполную историю | `state: "WARMUP"` с причиной | `WARMUP` |
| Нет модели | переименовать `artifacts/model.joblib` и перезапустить | `MODEL_UNAVAILABLE`, `/ready` = 503 |
| Неразборчивый запрос | `curl -X POST localhost:8080/predict --data '{oops'` | HTTP 400 |

Результат у получателя (сохраняются только OK, один раз на ключ
symbol, timeframe, window_end_timestamp, model_version):

```sh
PYTHONPATH=src .venv/bin/python -m marketscreener.receiver
```

Повторная отправка того же окна не создаёт дубль, в том числе после перезапуска
сервиса: получатель хранит данные в `.build/service/receiver.sqlite`. Временные ошибки
записи повторяются до 3 раз с паузой 0.2, 0.4 с; ошибочный результат повторно не отправляется.

## Проверки

```sh
PYTHONPATH=src .venv/bin/python -m unittest tests.test_service -v
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_service_integration.py -v
```

`test_service.py` работает без ML-библиотек и идёт в CI. Сквозной тест берёт реальные
окна из `artifacts/validation-replay.json` и `data/derived/history.csv`, сравнивает ответ
сервиса с офлайн-прогнозом участника 4 (допуск 1e-10; если есть
`data/predictions/validation-model.csv`, то и с ним) и записывает
`reports/service-integration.json`. Без модели или данных тест пропускается и отчёт
не трогает; `passed=true` ставится только если прошли все сценарии.

## Новая версия модели и откат

Новая модель: положить новый `artifacts/model.joblib` с её манифестом, записать её
SHA-256 в `configs/service.json`, перезапустить сервис и сквозной тест. Откат: вернуть
прежние файлы и хеш, перезапустить. Ключ получателя включает model_version, поэтому
прогнозы разных версий не смешиваются.

## Ограничения и открытые вопросы

- Только внутренний контракт; транспорт и поля платформы (signal, rating, price, source)
  добавит отдельный адаптер после получения спецификации API.
- Для WARMUP без точек схема ответа требует целое `window_end_timestamp`, а у пустого окна
  его нет: сервис отдаёт `null`. Нужно решение владельца контракта.
- При отсутствии модели версии в ответе берутся из `manifests/model-manifest.json`.
- Отказы возвращаются клиенту и пишутся в журнал, получатель хранит только OK.
