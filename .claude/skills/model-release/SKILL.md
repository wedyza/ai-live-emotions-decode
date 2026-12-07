---
name: model-release
description: Добавить или заменить модель эмоций в models/ — ONNX-экспорт, проверка экспорта, model.onnx.json, policy.json, MODEL_CARD, checksums.json, алиас в tools/project.py, тесты. Использовать при любом изменении файлов в models/ или смене default-модели ai-service.
---

# Релиз модели в models/

Правило: комплект (`model.onnx` + `model.onnx.json` [+ `policy.json`] + `MODEL_CARD.md`) меняется целиком,
default (`reliable`) меняется только после пройденного gate и решения команды.

## Шаги
1. **Новый каталог** `models/emotion_<name>/` — существующие комплекты не перезаписывать.
2. **Экспорт ONNX**: вход `[1,3,H,W]` float32 RGB, выход — logits по 8 классам HSEmotion
   (`anger, contempt, disgust, fear, happiness, neutral, sadness, surprise`), batch 1.
3. **Метаданные** `model.onnx.json` по образцу `models/emotion_reliable/model.onnx.json`:
   `classes, img_size, mean, std, input: "RGB", resize, crop, batch_size, output: "logits", adaptation`.
   `crop` — ровно тот режим `common.face_preprocessing`, на котором обучали.
4. **Проверка экспорта**: `tools/verify_export.py` / `tools/consensus_check_export.py` — max abs diff логитов
   PyTorch vs ONNX и совпадение решений; результат в `reports/<exp>/export_check.json`.
5. **policy.json** (для reliable-профиля): temperature, пороги, `supported_classes`, `require_flip_agreement`,
   статистика калибровки. Формат должен читаться `ai-service/src/ai_service/reliable_emotion_model.py`
   (поддерживаются policy v1 и v2 — не ломать).
6. **MODEL_CARD.md**: источник backbone, данные, протокол, precision+coverage на holdout, per-class слабости,
   ограничения, лицензия данных (AffectNet/FER — research only).
7. **Checksums**: добавить SHA-256 всех новых файлов в `models/checksums.json`:
   ```bash
   uv run --no-sync python -c "import hashlib,sys;[print(p, hashlib.sha256(open(p,'rb').read()).hexdigest()) for p in sys.argv[1:]]" models/emotion_<name>/*
   ```
8. **Подключение**: алиас в `tools/project.py` (`--model`), при необходимости путь в `ai-service/config.py`,
   `.env.example`/`config.example.env`, `docker-compose.yaml`, `docs/models.md`, README. Помнить про `CV_FACE_CROP`.
9. **Проверки**: скилл `verify-pipeline` (`project.py check --model <alias>`, unittest, при наличии данных `verify_pipeline.py`).
10. Смена default — отдельный PR со ссылкой на release gate.

Docker-образ ai-service копирует `models/` — проверь, что `.dockerignore` не исключает новые файлы.
