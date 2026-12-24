"""Handle concurrent requests together: one model pass, one database transaction.

Used for student answers, call logging and the checks that follow them.

An item that arrives while nothing is running is handled at once; items that arrive while a
batch is running form the next batch. So a quiet gateway adds no delay, and the busier it
gets, the bigger (and cheaper per item) the batches. Work that no request waits for, such as
logging, can also `linger` a moment first to collect more.

The batch function blocks (a model, a database driver), so it runs in a worker thread and
the event loop stays free. The thread takes batch after batch until nothing is waiting: the
model never idles while the event loop is busy with other requests.
"""

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Generic, TypeVar

from fastapi.concurrency import run_in_threadpool

In = TypeVar("In")
Out = TypeVar("Out")


class Overloaded(RuntimeError):
    """Too many items are already waiting."""


class Batcher(Generic[In, Out]):
    """fn takes a list and returns one result per item, in order.

    max_size     most items per batch
    max_waiting  beyond this many waiting items, submit() raises Overloaded
    linger       seconds to collect items before each batch
    retry_singly if a batch fails, run its items one by one, so one bad item cannot
                 take the others down with it
    """

    def __init__(
        self,
        fn: Callable[[list[In]], list[Out]],
        max_size: int,
        max_waiting: int,
        linger: float = 0,
        retry_singly: bool = False,
    ):
        self.fn = fn
        self.max_size = max_size
        self.max_waiting = max_waiting
        self.linger = linger
        self.retry_singly = retry_singly
        self._waiting: deque[tuple[In, asyncio.Future]] = deque()
        self._lock = threading.Lock()  # guards _waiting and _running together
        self._running = False  # a worker thread is running, or about to
        self._worker: asyncio.Task | None = None

    async def submit(self, item: In) -> Out:
        if len(self._waiting) >= self.max_waiting:
            raise Overloaded(f"{len(self._waiting)} items are already waiting")
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        with self._lock:
            self._waiting.append((item, result))
            start, self._running = not self._running, True
        if start:
            self._worker = loop.create_task(self._start())
        return await result

    async def _start(self) -> None:
        try:
            await run_in_threadpool(self._work, asyncio.get_running_loop())
        except Exception as e:  # no thread to be had: nobody may wait forever
            with self._lock:
                stranded = list(self._waiting)
                self._waiting.clear()
                self._running = False
            _deliver(stranded, error=e)

    # ---------- in the worker thread ----------

    def _work(self, loop: asyncio.AbstractEventLoop) -> None:
        while batch := self._next_batch():
            try:
                loop.call_soon_threadsafe(_deliver, batch, self._run(batch))
            except Exception as e:
                if not self.retry_singly or len(batch) == 1:
                    loop.call_soon_threadsafe(_deliver, batch, None, e)
                    continue
                for entry in batch:
                    try:
                        loop.call_soon_threadsafe(_deliver, [entry], self._run([entry]))
                    except Exception as single:
                        loop.call_soon_threadsafe(_deliver, [entry], None, single)

    def _next_batch(self) -> list[tuple[In, asyncio.Future]]:
        if self.linger and len(self._waiting) < self.max_size:
            time.sleep(self.linger)
        with self._lock:
            size = min(len(self._waiting), self.max_size)
            self._running = size > 0
            return [self._waiting.popleft() for _ in range(size)]

    def _run(self, batch: list[tuple[In, asyncio.Future]]) -> list[Out]:
        results = self.fn([item for item, _ in batch])
        if len(results) != len(batch):
            raise RuntimeError(f"batch of {len(batch)} returned {len(results)} results")
        return results


def _deliver(
    batch: list[tuple[In, asyncio.Future]],
    results: list[Out] | None = None,
    error: Exception | None = None,
) -> None:
    for i, (_, future) in enumerate(batch):
        if future.done():  # the caller went away
            continue
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(results[i])
