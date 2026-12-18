"""JSON cache over Redis with a global data version for cheap invalidation.

Keys embed the current data version; ingesting prices bumps the version, so stale
analytics stop being read without scanning/deleting keys. Redis is optional:
if it is unavailable the service works uncached.
"""

import json
import logging
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)

_VERSION_KEY = "kzprice:data_version"


class Cache:
    def __init__(self, redis: Redis | None, ttl_seconds: int = 300):
        self.redis = redis
        self.ttl = ttl_seconds

    @classmethod
    def from_url(cls, url: str | None, ttl_seconds: int) -> "Cache":
        if not url:
            return cls(None, ttl_seconds)
        return cls(Redis.from_url(url, decode_responses=True, socket_timeout=1.0), ttl_seconds)

    async def close(self) -> None:
        if self.redis is not None:
            await self.redis.aclose()

    async def ping(self) -> bool:
        if self.redis is None:
            return False
        try:
            return bool(await self.redis.ping())
        except RedisError:
            return False

    async def _version(self) -> str:
        assert self.redis is not None
        return await self.redis.get(_VERSION_KEY) or "0"

    async def key(self, namespace: str, **params: Any) -> str | None:
        if self.redis is None:
            return None
        try:
            version = await self._version()
        except RedisError:
            return None
        parts = ",".join(f"{k}={params[k]}" for k in sorted(params))
        return f"kzprice:v{version}:{namespace}:{parts}"

    async def get_json(self, key: str | None) -> Any | None:
        if self.redis is None or key is None:
            return None
        try:
            raw = await self.redis.get(key)
        except RedisError as exc:
            log.warning("cache get failed: %s", exc)
            return None
        return json.loads(raw) if raw else None

    async def set_json(self, key: str | None, value: Any, ttl: int | None = None) -> None:
        if self.redis is None or key is None:
            return
        try:
            await self.redis.set(key, json.dumps(value, ensure_ascii=False), ex=ttl or self.ttl)
        except RedisError as exc:
            log.warning("cache set failed: %s", exc)

    async def invalidate_all(self) -> None:
        if self.redis is None:
            return
        try:
            await self.redis.incr(_VERSION_KEY)
        except RedisError as exc:
            log.warning("cache invalidate failed: %s", exc)
