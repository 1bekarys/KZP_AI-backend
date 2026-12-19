# KZ Price Intelligence

AI-backend для анализа цен на товары с ответами на естественном языке.
Числа считает **SQL**, контекст ищет **RAG (pgvector)**, а **LLM** выбирает инструменты и формирует ответ с подтверждающими данными.

> Статус: **фаза 4** — SQL-аналитика, собственный RAG-пайплайн, LLM-оркестратор (без LangChain) и UI на Streamlit.
> Дальше: фаза 5 (GCP).

## Архитектура

```
Streamlit UI (frontend/) ── httpx ──► FastAPI REST API (те же эндпоинты, что и для внешних клиентов)

FastAPI (api/v1) ─► AnalyticsService ─► Repositories ─► PostgreSQL 16 + pgvector
      │                  └─► Redis cache (версионные ключи, опционален)
      │
      ├─► POST /documents ─► arq queue (Redis) ─► worker: chunk → embed → store
      ├─► POST /rag/search ─► embed query → pgvector kNN → context builder [S1..Sn]
      │
      └─► POST /ask ─► Orchestrator ⇄ Claude (tool use)
                          ├─ SQL tools: search_products, get_price_history,
                          │             find_price_drops, rank_best_value   → evidence Q#
                          ├─ RAG tool:  search_documents                   → evidence D#
                          └─ structured answer (JSON) → grounding check → cited response
```

| Слой | Каталог | Ответственность |
|---|---|---|
| API | `app/api` | HTTP, валидация (Pydantic v2), коды ошибок |
| Use cases | `app/analytics`, `app/ingestion` | История цен, падения цен, цена/производительность, загрузка цен |
| Data access | `app/repositories` | Весь SQL: оконные функции, CTE, upsert |
| Модели | `app/db` | SQLAlchemy 2.0 (async), миграции Alembic |
| Кэш | `app/cache` | Redis; инвалидация через счётчик версии данных |
| LLM | `app/llm` | Инструменты, цикл tool use, промпты, клиент Anthropic, grounding-проверка |
| RAG | `app/rag` | Чанкинг, эмбеддинги, индексация, поиск, сборка контекста |
| Воркер | `app/workers` | arq: асинхронная индексация документов |
| UI | `frontend/kzp_ui` | Streamlit + Plotly; ходит только в REST API |
| Данные | `app/seed` | Синтетическая история цен и markdown-документы (`app/seed/docs`) |

Окна вида «последние N дней» отсчитываются от последнего дня в данных (`as_of`), поэтому демо-данные не «устаревают».

> Данные синтетические: магазины вымышленные (`*.example`), цены сгенерированы и не отражают реальный рынок.

## LLM-оркестратор (`POST /api/v1/ask`)

Модель — `claude-opus-5-5` через официальный SDK `anthropic`. Цикл tool use написан вручную (без фреймворков), чтобы каждый шаг попадал в trace.

1. **Вопрос и дата данных** уходят модели. Системный промпт статичен, поэтому он вместе со списком инструментов кэшируется (prompt caching).
2. **Модель выбирает инструменты.** Схемы аргументов строятся из Pydantic через `anthropic.transform_schema` и передаются со `strict: true`. Модель не пишет SQL: каждый инструмент вызывает готовый use case (`AnalyticsService`, `Retriever`). Ошибки инструментов (несуществующий товар, неверные аргументы) возвращаются модели как `is_error`, а не роняют запрос.
3. **У каждого результата есть id доказательства:** `Q#` для SQL-данных, `D#` для чанков документов. Числа модель может брать только из `Q#`, документы — только для объяснений.
4. **Финальный ответ — structured output** (`output_config.format`, JSON-схема `LLMAnswer`): текст с цитатами `[Q1]`, intent, `product_ids`, список доказательств, уверенность, ограничения. Ответ валидируется Pydantic.
5. **Grounding-проверка** (`llm/grounding.py`): каждое число в ответе (цены, проценты) должно найтись в результатах инструментов, в их аргументах или в самом вопросе, с учётом округления и знака. Ссылки на несуществующие `Q#`/`D#` тоже ловятся. При провале модель получает одну попытку исправить ответ (`LLM_GROUNDING_RETRIES`).
6. **Ответ API** содержит текст, цитаты с аргументами инструментов и текстом чанков, отчёт grounding, сырые SQL-данные для графиков (`data`), токены и задержку. С `debug=true` добавляется trace: каждый вызов LLM (stop_reason, токены, cache read, мс) и каждый вызов инструмента с входом и выходом.

Защитные механизмы: лимит раундов инструментов (`LLM_MAX_TOOL_ROUNDS`; на последнем раунде инструменты отключаются через `tool_choice: none`), обработка `refusal` и `max_tokens`, server-side refusal fallback (`fallbacks: "default"`, можно отключить через `LLM_REFUSAL_FALLBACK=false`), кэш ответов в Redis, который сбрасывается при обновлении цен. Без учётных данных `/ask` отвечает 503 с понятным сообщением.

**Учётные данные.** Локально: `ant auth login` (вход через браузер в Claude Console) или `ANTHROPIC_API_KEY`. Для Docker: `ANTHROPIC_API_KEY=...` в `./.env`. В облаке — Secret Manager (фаза 5).

## RAG-пайплайн (своя реализация)

| Этап | Модуль | Как устроен | Как посмотреть |
|---|---|---|---|
| 1. Чанкинг | `rag/chunking.py` | Разделы по markdown-заголовкам → абзацы → предложения → окна слов; жадная упаковка до `CHUNK_MAX_TOKENS`, overlap из последних предложений, слияние мелкого хвоста | `POST /api/v1/rag/chunk-preview` |
| 2. Эмбеддинги | `rag/embeddings.py` | `VoyageEmbedder` (`voyage-4`, 1024d, `input_type` query/document, батчи, retry на 429/5xx) или офлайн `HashingEmbedder`. К тексту чанка добавляется заголовок «документ — раздел» | `query_embedding_preview` в trace |
| 3. Хранение | `rag/indexer.py` | `chunks.embedding vector(1024)`, HNSW-индекс `vector_cosine_ops`; у каждого вектора сохраняется модель, поиск идёт только по векторам текущей модели | `GET /api/v1/documents/{id}` |
| 4. Поиск | `rag/retriever.py` | Cosine kNN в pgvector + фильтры (`product_id`, `doc_type`) + порог `min_score`; эмбеддинги запросов кэшируются в Redis | `POST /api/v1/rag/search` |
| 5. Контекст | `rag/context.py` | Сортировка по score, дедупликация, бюджет токенов, метки `[S1]..[Sn]` для ссылок на источники | `context` в trace |

RAG не считает статистику: числа отдаёт только SQL-аналитика.

**Эмбеддинги.** По умолчанию используется `hashing` — он работает без ключей, детерминирован и подходит для CI, но учитывает только лексическое совпадение. Для настоящего семантического поиска создайте `./.env` (он в `.gitignore`):

```
EMBEDDING_PROVIDER=voyage
VOYAGE_API_KEY=...
```

После смены провайдера переиндексируйте документы: `docker compose run --rm api python -m app.seed`.

## UI (Streamlit)

Отдельный сервис `frontend/`: в БД и к LLM не ходит, работает только через REST API.

| Раздел | Что показывает |
|---|---|
| Вопрос | Вопрос к `/ask`: ответ с цитатами, бейджи уверенности и grounding-проверки, графики по SQL-данным, на которые ссылается ответ. Вкладка **Trace**: таймлайн шагов (LLM-раунды, SQL- и RAG-инструменты), токены, аргументы и результаты каждого инструмента |
| История цен | Цена по магазинам и минимум по рынку за 30–365 дней, изменение, минимум и максимум |
| Снижение цен | Товары, подешевевшие на N% за период |
| Цена / производительность | Рейтинг «₸ за балл производительности» |
| RAG-поиск | Каждый этап retrieval: вектор запроса, kNN в pgvector, score против `min_score`, итоговый контекст `[S#]` |

У каждого графика есть таблица с теми же данными. Цвета магазинов фиксированы (магазин везде одного цвета), палитра проверена на различимость при дальтонизме. Без `ANTHROPIC_API_KEY` раздел «Вопрос» показывает понятное сообщение, остальные разделы работают.

## Быстрый старт (Docker)

```powershell
docker compose up -d --build
```
```powershell
docker compose run --rm api python -m app.seed
```

PostgreSQL из compose доступен на хосте по порту **5433** (чтобы не конфликтовать с локально установленным PostgreSQL на 5432).

- UI: http://localhost:8501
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

UI локально (API должен работать на :8000):

```powershell
cd frontend; python -m venv .venv; .\.venv\Scripts\pip install -e ".[dev]"; .\.venv\Scripts\streamlit run app.py
```

## Тесты и линтинг

```powershell
cd backend; $env:TEST_DATABASE_URL="postgresql+asyncpg://kzprice:kzprice@localhost:5433/kzprice_test"; .\.venv\Scripts\pytest -v
```
```powershell
cd backend; .\.venv\Scripts\ruff check .; .\.venv\Scripts\ruff format --check .
```

- `tests/unit` — генератор, статистика, кэш, чанкер, эмбеддеры (Voyage через `httpx.MockTransport`), контекст, grounding, параметры запроса к Claude (без БД и сети).
- `tests/integration` — реальный Postgres + pgvector: схема строится миграциями Alembic (downgrade → upgrade), затем сид цен и документов и проверка всех эндпоинтов, включая RAG и `/ask`. `/ask` тестируется со скриптовым LLM (`tests/fakes.py`): он вызывает настоящие инструменты на настоящей БД и отвечает по их результатам, так что проверяются цикл, grounding с повторной попыткой, ошибки инструментов, лимит раундов, refusal и 503. Без `TEST_DATABASE_URL` эти тесты пропускаются.

```powershell
cd frontend; .\.venv\Scripts\pytest -v; .\.venv\Scripts\ruff check .
```

- `frontend/tests` — построение графиков и таблиц, клиент API (`httpx.MockTransport`), smoke-тесты всех страниц через Streamlit `AppTest` с подменённым клиентом (включая ответ `/ask` с графиками и Trace и сообщение при 503).

CI (`.github/workflows/ci.yml`): backend (Ruff → pytest с сервисом `pgvector/pgvector:pg16`) и frontend (Ruff → pytest) → сборка обоих Docker-образов.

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
| POST | `/api/v1/documents` | Загрузить документ (202); индексация асинхронно, дубликаты по хэшу → 200 |
| GET | `/api/v1/documents`, `/documents/{id}`, `/documents/stats` | Статус индексации, чанки документа, сводка |
| POST / DELETE | `/api/v1/documents/{id}/reindex`, `/documents/{id}` | Переиндексация / удаление |
| POST | `/api/v1/rag/chunk-preview` | Как текст будет разбит на чанки (ничего не сохраняет) |
| POST | `/api/v1/rag/search` | Поиск с полным trace: вектор запроса, кандидаты, score, контекст, тайминги |
| POST | `/api/v1/ask` | Вопрос на естественном языке → ответ с цитатами `[Q#]`/`[D#]`, grounding и данными для графиков; `debug=true` добавляет trace |
| GET | `/health`, `/health/ready` | Liveness / readiness (БД обязательна, Redis опционален) |

Пример: «Как изменилась цена на iPhone 18 за последние три месяца?»

```powershell
curl.exe "http://localhost:8000/api/v1/products?q=iphone%2018%20128"
```
```powershell
curl.exe "http://localhost:8000/api/v1/products/1/prices?days=90"
```

Пример RAG: «Почему iPhone 18 Pro дороже?»

```powershell
curl.exe -X POST http://localhost:8000/api/v1/rag/search -H "Content-Type: application/json" -d '{\"query\": \"Почему iPhone 18 Pro дороже?\", \"top_k\": 3}'
```

Пример LLM: вопрос на естественном языке (нужен `ANTHROPIC_API_KEY`)

```powershell
curl.exe -X POST http://localhost:8000/api/v1/ask -H "Content-Type: application/json" -d '{\"question\": \"Какой смартфон самый выгодный по цене/производительности?\", \"debug\": true}'
```
