from functools import lru_cache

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
