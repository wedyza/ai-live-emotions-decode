---
name: contract-change
description: Изменить межсервисный контракт — common/messages.py, очереди RabbitMQ, ключи S3, режимы common/face_preprocessing, переменные окружения сервисов. Гарантирует обратную совместимость и согласованность всех сервисов.
---

# Изменение контракта

## Сообщения (`libs/common/src/common/messages.py`)
- Только добавление **опциональных** полей с default. Не переименовывать/удалять/менять тип или единицы.
- Координаты — пиксели полного кадра; landmarks — 5 точек в порядке YuNet.
- Смена имени очереди = новая очередь + период двойной поддержки; DLQ `<queue>.dlq` создаётся автоматически
  через `RabbitConnection.declare_queue`.
- Пройти по всем producer/consumer: `grep -rn "<MessageClass>" */src libs tools tests`.
- Тест: старый JSON без нового поля валидируется и обрабатывается (`Model.model_validate_json`).

## Ключи S3
Формат `<video_id>/<NNNNNN>.jpg`, кропы `<video_id>/<NNNNNN>_f<i>.png`. Объект пишется до публикации ссылки на него.
Меняя формат — обнови `docs/models.md` и README (раздел MinIO).

## Режимы препроцессинга (`common/face_preprocessing.py`)
- Существующий режим **не меняется** ни на пиксель — добавляется новая константа (`yunet5_similarity_v2`).
- Обновить `Literal` в `cv-service/src/cv_service/config.py` (`face_crop`), маппинг в `tools/project.py`,
  `.env.example`/`config.example.env`, `docker-compose.yaml`.
- `tests/test_face_crops.py`: кроп cv-service (OpenCV) == кроп ai-service (PIL) побайтно.

## Настройки
Префикс сервиса + `__`; секреты — `SecretStr`; переменная добавляется в `docker-compose.yaml` и example-env.

## Финал
`uv run --no-sync basedpyright` без новых ошибок, unittest зелёные, описание изменения контракта в PR.
