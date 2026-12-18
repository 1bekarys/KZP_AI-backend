from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "KZ Price Intelligence"
    environment: str = "local"  # local | test | prod
    log_level: str = "INFO"
    log_json: bool = False  # JSON logs for Cloud Logging

    database_url: str = "postgresql+asyncpg://kzprice:kzprice@localhost:5433/kzprice"
    db_pool_size: int = 5
    db_echo: bool = False

    redis_url: str | None = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 300

    cors_origins: list[str] = ["*"]

    # --- RAG ---
    # "voyage": Voyage AI API (needs VOYAGE_API_KEY). "hashing": offline, deterministic,
    # lexical-only embeddings for tests/CI and running without keys.
    embedding_provider: Literal["voyage", "hashing"] = "hashing"
    voyage_api_key: SecretStr | None = None
    voyage_model: str = "voyage-4"
    embedding_batch_size: int = 64
    chunk_max_tokens: int = 300
    chunk_overlap_tokens: int = 50
    rag_top_k: int = 5
    rag_min_score: float = 0.2
    rag_context_max_tokens: int = 2000
    # "inline": index in a FastAPI background task. "queue": enqueue to the arq worker.
    ingest_mode: Literal["inline", "queue"] = "inline"


@lru_cache
def get_settings() -> Settings:
    return Settings()
