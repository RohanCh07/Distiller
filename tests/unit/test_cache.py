"""StoreCache: fresh values without a query, changes seen at once, one load per burst."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from distiller.gateway import cache as cache_module
from distiller.gateway.cache import StoreCache


class Loader:
    def __init__(self, value="v"):
        self.value, self.calls = value, 0

    def __call__(self):
        self.calls += 1
        return self.value


def _cache(seconds=60.0):
    store = SimpleNamespace(version=object())
    return store, StoreCache(store, seconds)


def test_a_value_is_loaded_once_until_it_expires():
    _, cache = _cache(seconds=0.05)
    load = Loader()
    assert [cache.get("k", load) for _ in range(5)] == ["v"] * 5 and load.calls == 1
    time.sleep(0.06)
    cache.get("k", load)
    assert load.calls == 2


def test_a_change_in_the_store_is_seen_at_once():
    store, cache = _cache()
    load = Loader("shadow")
    assert cache.get("mode", load) == "shadow"
    load.value, store.version = "serve", object()
    assert cache.get("mode", load) == "serve"


def test_a_change_during_a_load_is_not_hidden_by_the_older_value():
    store, cache = _cache()

    def slow_load():
        store.version = object()  # someone switches the mode while we read the old one
        return "old"

    cache.get("mode", slow_load)
    assert cache.get("mode", Loader("new")) == "new"


def test_failed_loads_are_not_cached():
    _, cache = _cache()
    with pytest.raises(ZeroDivisionError):
        cache.get("k", lambda: 1 / 0)
    assert cache.get("k", Loader()) == "v"


def test_waiting_requests_share_one_load():
    _, cache = _cache()
    go_on = threading.Event()
    load = Loader()

    def slow_load():
        go_on.wait(5)
        return load()

    async def main():
        waiting = [asyncio.create_task(cache.aget("k", slow_load)) for _ in range(20)]
        await asyncio.sleep(0)
        go_on.set()
        return await asyncio.gather(*waiting)

    assert asyncio.run(main()) == ["v"] * 20 and load.calls == 1


def test_unknown_keys_cannot_fill_the_memory(monkeypatch):
    monkeypatch.setattr(cache_module, "MAX_ENTRIES", 10)
    _, cache = _cache()
    for i in range(100):
        cache.get(("key", i), Loader(None))
    assert len(cache._entries) <= 10
