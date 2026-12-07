---
name: verify-pipeline
description: Полная проверка проекта перед PR или после изменений в сервисах/моделях — типы, unittest, checksums и инференс, реальный кадр через YuNet+ONNX, опционально end-to-end в Docker.
---

# Проверка перед PR

Выполнять по порядку, сообщать фактический вывод (провал — не скрывать).

```bash
uv sync --all-packages --python 3.12 --locked
uv run --no-sync basedpyright
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python tools/project.py check                    # default reliable
uv run --no-sync python tools/project.py check --model variant1   # и затронутые профили
# если есть локальный датасет datasets/faces_landmarks (не в git):
uv run --no-sync python tools/verify_pipeline.py --model reliable
```

End-to-end (если менялись сервисы, брокер, S3, Docker):
```bash
docker compose up -d --build --wait
# POST видео в http://localhost:8000/videos (curl -F file=@sample.mp4 ...)
docker compose logs --tail 100 cv-service ai-service notification-service
```
Проверить: в MinIO `frames` появились `*.jpg` и `*_fN.png`; в RabbitMQ пусты `*.dlq`; в логах ai-service нет
предупреждения о расхождении crop mode. Затем `docker compose down`.
Не запускать одновременно с `tools/project.py start` (общие очереди и порт 8000).

Видео/фото для проверки не коммитить.
