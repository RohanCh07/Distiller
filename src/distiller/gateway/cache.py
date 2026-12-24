"""A small read-through cache in front of the database (task modes, API keys)."""

import asyncio
import time
from collections.abc import Callable, Hashable
from typing import Any

from fastapi.concurrency import run_in_threadpool

MAX_ENTRIES = 10_000  # callers can send any number of unknown keys


class StoreCache:
    """Entries expire after `seconds`, or at once when a mode or key changes through this
    process (the store then gets a new `version`). Failed loads are not cached."""

    def __init__(self, store, seconds: float):
        self.store = store
        self.seconds = seconds
        self._entries: dict[Hashable, tuple[float, object, Any]] = {}
        self._loading: dict[Hashable, asyncio.Task] = {}

    def _fresh(self, key: Hashable) -> tuple[bool, Any]:
        expires, version, value = self._entries.get(key, (0.0, None, None))
        return expires > time.monotonic() and version is self.store.version, value

    def get(self, key: Hashable, load: Callable[[], Any]) -> Any:
        """For worker threads: load() runs right here on a miss."""
        fresh, value = self._fresh(key)
        if fresh:
            return value
        version = self.store.version  # read before loading: a change during load() must win
        value = load()
        if len(self._entries) >= MAX_ENTRIES:
            self._entries.clear()
        self._entries[key] = (time.monotonic() + self.seconds, version, value)
        return value

    async def aget(self, key: Hashable, load: Callable[[], Any]) -> Any:
        """For the event loop: a miss loads in a thread, once however many requests wait."""
        fresh, value = self._fresh(key)
        if fresh:
            return value
        flight = (key, self.store.version)
        task = self._loading.get(flight)
        if task is None:
            task = asyncio.create_task(run_in_threadpool(self.get, key, load))
            self._loading[flight] = task
            task.add_done_callback(lambda _: self._loading.pop(flight, None))
        return await asyncio.shield(task)
