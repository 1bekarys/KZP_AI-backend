from app.cache.redis_cache import Cache


async def test_disabled_cache_is_noop():
    cache = Cache(None)
    key = await cache.key("drops", pct=10)
    assert key is None
    await cache.set_json(key, {"a": 1})
    assert await cache.get_json(key) is None
    assert await cache.ping() is False
    await cache.invalidate_all()
