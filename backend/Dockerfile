# Этап 1: Сборка и обучение модели
FROM python:3.11-slim as builder

WORKDIR /app

RUN pip install --no-cache-dir uv

# Копируем файл зависимостей
COPY backend/requirements.txt .
RUN uv pip install --system -r requirements.txt

# Копируем код бэкенда в папку backend, чтобы работали импорты Python вида "backend.main"
COPY backend/ ./backend

# Копируем конфигурацию Alembic и файлы миграций для базы данных
COPY alembic.ini .
COPY migrations/ ./migrations

# Запускаем обучение модели через Python-модуль
RUN python -m backend.train_model

# Этап 2: Финальный легковесный образ
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app /app

EXPOSE 8000