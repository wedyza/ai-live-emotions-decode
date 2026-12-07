---
name: ml-experiment
description: Провести ML-эксперимент (обучение, дообучение головы, бенчмарк, сравнение моделей эмоций) по протоколу проекта — фиксированные сплиты, test один раз, precision+coverage, отчёт в reports/. Использовать при любой работе в notebooks/, tools/train_*, tools/consensus_*, tools/benchmark_*.
---

# ML-эксперимент по протоколу проекта

## 0. Окружение
```bash
uv sync --all-packages --group training --python 3.12 --locked
```
Данные — только через скрипты со сверкой SHA-256: `tools/fetch_quality_benchmark.py`, `tools/fetch_consensus_data.py`.
Каталоги — через `EMO_BENCHMARK_DIR` / `EMO_CONSENSUS_DIR` (по умолчанию `datasets/…`, не в git).

## 1. До обучения — записать план
Создай `reports/<exp>/protocol.json`:
- гипотеза и что меняется относительно базовой модели (сравнение «при прочих равных»);
- источники данных + хэши, seed, правила дедупликации;
- сплиты: train / selection / calibration / policy-fit / holdout-test — непересекающиеся;
- **release gate** заранее: метрика, порог, с чем сравниваем (обычно текущий `models/emotion_reliable`).

## 2. Препроцессинг
Только `common.face_preprocessing.prepare_face` с тем же режимом (`yunet5_similarity_v1` или `BBOX`), что и
в сервисе; лица — через тот же YuNet (`cv-service/src/model/yunet.py`). Своих кропов/ресайзов не писать.
Нужен новый способ выравнивания → новый версионированный режим (см. скилл `contract-change`).

## 3. Обучение и выбор
- Подбор гиперпараметров/чекпоинта — только на selection; температура — на calibration (минимизация NLL);
  пороги отказа — на policy-fit (макс. coverage при Wilson lower bound ≥ цели).
- Фиксируй seed, `torch.backends` детерминизм где возможно, версии из uv.lock.
- Классы — порядок HSEmotion-8; contempt в FER-данных без меток → отказ.

## 4. Заморозка → test
Заморозь веса + `policy.json` + метаданные, сохрани хэши. Только потом один прогон на holdout-test.
Test, использованный для решений, в следующих итерациях не называть независимым.

## 5. Отчёт
`reports/<exp>/*.json`: raw-метрики (accuracy, macro-F1, balanced accuracy, per-class, confusion matrix) и
selective-метрики (precision среди ответов **вместе с** coverage, Wilson CI, per-class predicted precision).
Указать ограничения: домен (напр. FER2013 48×48 grayscale ↑ 256), нет subject ID, возможное пересечение с pretraining.
Коммитятся только `.json`/`.md` (см. `.gitignore`); никаких изображений лиц и `.pth`.

## 6. Дальше
Модель прошла gate и нужна в runtime → скилл `model-release`. Не прошла — зафиксировать отрицательный результат
в отчёте; default не меняется.
