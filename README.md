# KZ Price Intelligence

AI-backend для анализа цен на товары с ответами на естественном языке.
Числа считает **SQL**, контекст ищет **RAG (pgvector)**, а **LLM** выбирает инструменты и формирует ответ с подтверждающими данными.

> Статус: **фаза 1** — каркас, БД, синтетические данные, SQL-аналитика, REST API, тесты, CI.
> Дальше: фаза 2 (RAG), фаза 3 (LLM-оркестратор), фаза 4 (Streamlit), фаза 5 (GCP).

## Архитектура (фаза 1)

```
FastAPI (api/v1) ─► AnalyticsService ─► Repositories ─► PostgreSQL 16 + pgvector
                         │
                         └─► Redis cache (версионные ключи, опционален)
```

| Слой | Каталог | Ответственность |
|---|---|---|
| API | `app/api` | HTTP, валидация (Pydantic v2), коды ошибок |
| Use cases | `app/analytics`, `app/ingestion` | История цен, падения цен, цена/производительность, загрузка цен |
| Data access | `app/repositories` | Весь SQL: оконные функции, CTE, upsert |
| Модели | `app/db` | SQLAlchemy 2.0 (async), миграции Alembic |
| Кэш | `app/cache` | Redis; инвалидация через счётчик версии данных |
| Данные | `app/seed` | Детерминированный генератор синтетической истории цен |

Окна вида «последние N дней» отсчитываются от последнего дня в данных (`as_of`), поэтому демо-данные не «устаревают».

> Данные синтетические: магазины вымышленные (`*.example`), цены сгенерированы и не отражают реальный рынок.

## Быстрый старт (Docker)

```powershell
docker compose up -d --build
```
```powershell
docker compose run --rm api python -m app.seed
```

PostgreSQL из compose доступен на хосте по порту **5433** (чтобы не конфликтовать с локально установленным PostgreSQL на 5432).

- Swagger UI: http://localhost:8000/docs
- Readiness: http://localhost:8000/health/ready

## Локальная разработка

```powershell
docker compose up -d db redis
```
```powershell
cd backend; python -m venv .venv; .\.venv\Scripts\pip install -e ".[dev]"
```
```powershell
.\.venv\Scripts\alembic upgrade head; .\.venv\Scripts\python -m app.seed; .\.venv\Scripts\uvicorn app.main:app --reload
```

## Тесты и линтинг

```powershell
cd backend; $env:TEST_DATABASE_URL="postgresql+asyncpg://kzprice:kzprice@localhost:5433/kzprice_test"; .\.venv\Scripts\pytest -v
```
```powershell
cd backend; .\.venv\Scripts\ruff check .; .\.venv\Scripts\ruff format --check .
```

- `tests/unit` — генератор, статистика, кэш (без БД).
- `tests/integration` — реальный Postgres: схема строится миграциями Alembic (downgrade → upgrade), затем сид и проверка всех эндпоинтов. Без `TEST_DATABASE_URL` эти тесты пропускаются.

CI (`.github/workflows/ci.yml`): Ruff → pytest с сервисом `pgvector/pgvector:pg16` → сборка Docker-образа.

## API v1

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/api/v1/products?q=iphone 18&category=&brand=` | Поиск товаров (все слова должны совпасть) |
| GET | `/api/v1/products/categories` | Список категорий |
| GET | `/api/v1/products/{id}` | Карточка товара |
| GET | `/api/v1/products/{id}/prices?days=90` | История цен: дневной минимум, по магазинам, статистика |
| GET | `/api/v1/analytics/price-drops?min_drop_pct=10&days=30&category=` | Товары, подешевевшие на N% |
| GET | `/api/v1/analytics/best-value?category=smartphone` | Рейтинг «цена за балл производительности» |
| POST | `/api/v1/prices` | Upsert наблюдений цен (идемпотентно по товар/магазин/день), сброс кэша |
| GET | `/health`, `/health/ready` | Liveness / readiness (БД обязательна, Redis опционален) |

Пример: «Как изменилась цена на iPhone 18 за последние три месяца?»

```powershell
curl "http://localhost:8000/api/v1/products?q=iphone%2018%20128"
```
```powershell
curl "http://localhost:8000/api/v1/products/1/prices?days=90"
```
