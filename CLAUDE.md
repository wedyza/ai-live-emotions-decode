# CLAUDE.md — манифест разработки ai-live-emotions-decode

Распознавание **видимой мимики** на видео/вебкамере. Конвейер из 4 Python-сервисов в одном uv-workspace,
связанных через RabbitMQ и MinIO (S3). Язык документации, комментариев и коммитов — русский (идентификаторы — английские).

```
backend --do_face_capture--> cv-service --analyze_msg--> ai-service --create_alert--> notification-service
   │  (кадры *.jpg в S3)        │ (YuNet, кропы *_fN.png в S3)  │ (ONNX-классификатор эмоций)
```

| Путь | Что это |
|---|---|
| `libs/common` | **Контракты и общий код**: `messages.py`, `face_preprocessing.py`, `broker.py`, `storage.py`, `settings.py` |
| `backend` | FastAPI: `POST /videos`, `/webcam`; режет видео на кадры, кладёт в S3, публикует `FaceCaptureMessage` |
| `cv-service` | YuNet (`src/model/weights/*.onnx`), bbox + 5 точек, кропы лиц в S3 |
| `ai-service` | Классификатор эмоций (ONNX + policy), формирует `AlertMessage` |
| `notification-service` | Потребитель алертов (Telegram — TODO) |
| `models/` | Runtime-веса, метаданные, policy, model cards, `checksums.json` |
| `tools/` | CLI: `project.py` (запуск/проверка), обучение, бенчмарки, проверки экспорта |
| `notebooks/` | `01_build_dataset`, `02_train_eval` — исследовательская часть |
| `reports/` | Метрики/протоколы экспериментов (только JSON/MD + разрешённые `.npz`) |
| `tests/` | unittest |

## Команды

```bash
uv sync --all-packages --python 3.12 --locked                 # runtime + dev (basedpyright)
uv sync --all-packages --group training --python 3.12 --locked # + torch/timm/onnx для обучения
uv run --no-sync python -m unittest discover -s tests -v       # тесты
uv run --no-sync basedpyright                                  # типы (конфиг в [tool.pyright] корня)
uv run --no-sync python tools/project.py check [--model X]     # checksums + синтетический инференс
uv run --no-sync python tools/project.py infra                 # только инфраструктура в Docker
uv run --no-sync python tools/project.py start --model reliable
docker compose up -d --build --wait                            # всё целиком в Docker
uv run --no-sync python tools/verify_pipeline.py --model reliable  # реальный кадр → YuNet → ONNX; нужен datasets/faces_landmarks
```

Платформа разработки — Windows (PowerShell/Git Bash); код и пути должны оставаться кроссплатформенными
(`common.paths.project_root()/project_path()`, никаких абсолютных путей автора).
**Не запускать** одновременно `project.py start` и контейнеры сервисов: они делят очереди и порт 8000.

## Контракты (нарушать нельзя без явного решения команды)

### К1. Сообщения брокера — `libs/common/src/common/messages.py`
- Единственный источник правды о формате между сервисами. Свои dict/JSON-схемы в сервисах не заводить.
- Сообщения `frozen`; имя очереди — `QUEUE: ClassVar[str]`. Очереди: `do_face_capture`, `analyze_msg`, `create_alert`.
- Изменения **только обратно совместимые**: новые поля — опциональные с default (`None`), существующие
  поля не переименовывать, не удалять, не менять тип/семантику. Старые сообщения без новых полей обязаны
  обрабатываться (пример: `crop_s3_key`/`crop_mode` → ai-service режет лицо из кадра сам).
- Координаты (`bbox`, `landmarks`) — **пиксели полного кадра**, никогда не относительно кропа.
  `landmarks` — ровно 5 точек в порядке YuNet: правый глаз, левый глаз, нос, правый и левый угол рта.
- Очереди объявляются только через `RabbitConnection.declare_queue` (durable + `<queue>.dlq`).
  Невалидное сообщение или исключение в handler → reject в DLQ, не requeue. Handler должен быть идемпотентным.

### К2. Хранилище S3 (бакет `frames`)
- Кадр: `<video_id>/<NNNNNN>.jpg`. Кроп лица: `<video_id>/<NNNNNN>_f<i>.png` (PNG, без потерь).
- Кроп записывается в S3 **до** публикации `AnalyzeMessage`, который на него ссылается.
- Из async-кода — только `S3Storage.get_async/put_async`; синхронный boto3 в event loop не вызывать.

### К3. Препроцессинг лица — `common.face_preprocessing`
- `prepare_face` — **одна функция для обучения и инференса**. Обучение, бенчмарки и сервисы не реализуют
  свою обрезку/выравнивание.
- Режимы версионированы строками: `ALIGNED = "yunet5_similarity_v1"` (224×224, similarity по 5 точкам),
  `BBOX = "bbox without margin or alignment"`. Изменение поведения режима = **новый режим** (`..._v2`),
  старый не трогать: на нём обучены опубликованные веса.
- Вход/выход — `uint8` RGB. Для `ALIGNED` без 5 точек — `ValueError`, тихого fallback на bbox нет.
- `CV_FACE_CROP` должен совпадать с `crop` модели ai-service; при расхождении ai-service режет сам и пишет
  одно предупреждение — это деградация производительности, не ошибка.

### К4. Модели — `models/<name>/`
- Комплект: `model.onnx` + `model.onnx.json` (classes, img_size, mean/std, input=RGB, resize, crop, output=logits)
  + `MODEL_CARD.md`; для reliable-профиля ещё `policy.json`. Части комплекта не подменяются по отдельности.
- Порядок классов — HSEmotion-8: `anger, contempt, disgust, fear, happiness, neutral, sadness, surprise`.
- Любой файл в `models/` (и веса YuNet) зарегистрирован в `models/checksums.json` (SHA-256);
  `project.py check` и ai-service падают при несовпадении. Меняешь файл → обнови checksum **осознанно**.
- **Default профиль — `reliable` (`models/emotion_reliable`).** Новая модель не становится default
  автоматически: только после прохождения заранее зафиксированного release gate и решения команды.
- Не править `crop` в метаданных старых весов, чтобы включить новый режим.
- Алиасы `--model` (`reliable, variant1, expanded, adapted, experimental, pretrained, aligned`) живут в
  `tools/project.py`; новый профиль добавляется туда же и в `docs/`.

### К5. Конфигурация
- Каждый сервис — `pydantic-settings` с префиксом (`BACKEND_`, `CV_`, `AI_`, `NOTIFY_`) и `__` для вложенных
  (`AI_RABBIT__PREFETCH_COUNT`). Общие блоки — `common.settings.RabbitSettings/S3Settings`.
- Секреты — `SecretStr`, только из env/`.env`. `.env` не коммитится; новые переменные — в `.env.example`
  / `config.example.env` и в `docker-compose.yaml`.

## ML-протокол (честность метрик)

1. **Разбиения фиксируются до обучения** (seed, хэши в `reports/**/sources.json`/`protocol.json`).
   Train / selection / calibration / policy-fit / test не пересекаются; точные дубликаты удаляются между сплитами.
2. **Test (PrivateTest, holdout) смотрится один раз** — после заморозки весов, температуры и порогов.
   Посмотренный test больше не называется независимым; для новой итерации нужен новый holdout.
3. Selective-режим: **precision среди ответов всегда публикуется вместе с coverage** (и Wilson lower bound).
   «91% среди ответов» ≠ «91% accuracy». Для несбалансированных классов — macro-F1 / balanced accuracy, per-class.
4. Release gate формулируется **до** оценки. Не прошёл — default не меняется (см. `VALIDATION.md` про expanded).
5. Экспорт PyTorch → ONNX проверяется численно (`tools/verify_export.py`, `consensus_check_export.py`):
   max abs diff логитов и совпадение решений фиксируются в отчёте.
6. Результат эксперимента = JSON в `reports/<эксперимент>/` + запись в MODEL_CARD/отчёт с ограничениями
   (домен данных, отсутствие subject ID, неизвестное пересечение с pretraining).
7. Воспроизводимость: зафиксированные seed, версии из `uv.lock`, данные скачиваются скриптами с проверкой
   SHA-256 (`tools/fetch_*.py`), рабочие каталоги через `EMO_*_DIR`.
8. Формулировки: модель описывает **категории видимой мимики**, а не внутреннее состояние/здоровье человека.

## Что не коммитить

Фото лиц, видео, датасеты (`datasets/`), чекпоинты `*.pth` (кроме явно разрешённых в `.gitignore`),
`.venv*`, `.env`, архивы. В `reports/` — только `*.json`, `*.md` и перечисленные `.npz`.
Ноутбуки коммитить без тяжёлых outputs и без изображений лиц.

## Стиль кода

- Python 3.12, типизация обязательна в `*/src` (basedpyright без новых ошибок); generic-синтаксис PEP 695.
- Async-сервисы: CPU/IO-тяжёлое — в `asyncio.to_thread`. Инференс сериализован lock'ом (модели не thread-safe).
- Сервис при старте загружает модель и **падает явно** на отсутствующих/битых весах до приёма сообщений.
- Новый сервисный код использует `common.broker`, `common.storage`, `common.lifecycle.run_consumer`.
- Тесты — `unittest` в `tests/`; любые изменения контрактов К1–К4 сопровождаются тестом
  (обратная совместимость сообщений, совпадение кропов cv/ai, checksums, политика отказов).

## Git

- Ветка по умолчанию — `master`; работа ведётся в feature-ветках (`feat/...`, `<имя>/...`), слияние через PR.
  В `master` напрямую не коммитить и не пушить; merge решает команда.
- Коммит не делается без запроса пользователя.

## Проектные скиллы (`.claude/skills/`)

- `ml-experiment` — обучение/оценка по протоколу выше.
- `model-release` — добавление или замена модели в `models/` (экспорт, метаданные, checksums, gate).
- `contract-change` — изменение `messages.py`, S3-ключей или режимов препроцессинга.
- `verify-pipeline` — полный прогон проверок перед PR.

Подробности: `docs/models.md`, `docs/datasets.md`, `docs/reliability.md`, `docs/landmarks.md`, `RELIABILITY_REPORT_RU.md`,
`CONSENSUS_REPORT_RU.md`, `VALIDATION.md`.
