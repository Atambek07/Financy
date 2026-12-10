# Financy — Credit Scoring API

REST API для оценки вероятности кредитного дефолта. Две модели скоринга: эвристическая на правилах (логистическая сигмоида с ручными весами) и логистическая регрессия, обученная на синтетических данных. Версии моделей хранятся в БД, предсказания журналируются и кэшируются в Redis.

## Стек

Python 3.11, Django 5.2, Django REST Framework, drf-spectacular (Swagger), Redis (кэш), SQLite, Docker Compose.

## Признаки заявки

`salary`, `debts`, `loan_amount`, `loan_term`, `age`, `credit_history` (0–1), `employment_years`, `health_score` (0–1).

## Эндпоинты

| Метод | Путь | Что делает |
|---|---|---|
| GET/POST/DELETE | `/applications/` | Кредитные заявки |
| GET | `/applications/{id}/predictions/` | Предсказания по заявке |
| POST | `/predict/` | Вероятность дефолта для заявки |
| POST | `/train/` | Обучить новую версию модели |
| GET | `/model-versions/` | Версии модели, активация одной из них |
| GET | `/predictions/` | Журнал предсказаний |
| GET | `/health/` | Проверка состояния |
| GET | `/api/docs/` | Swagger UI |

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker run -d -p 6379:6379 redis:7-alpine   # кэш
cd credit_scoring
python manage.py migrate
python manage.py runserver
```

Swagger: http://127.0.0.1:8000/api/docs/

Переменные окружения: `DJANGO_SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `REDIS_URL`, `RATE_LIMIT_MAX_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`.

## Лицензия

[MIT](LICENSE)
