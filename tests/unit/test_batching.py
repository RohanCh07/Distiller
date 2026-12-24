"""Batcher: items that arrive while a batch runs form the next one; errors stay contained."""

import asyncio
import threading
import time

import pytest

pytest.importorskip("fastapi")

from distiller.gateway.batching import Batcher, Overloaded


def _gather(batcher, items, **kw):
    async def main():
        return await asyncio.gather(*(batcher.submit(i) for i in items), **kw)

    return asyncio.run(main())


def test_a_burst_is_one_batch_with_results_in_order():
    calls = []

    def double(xs):
        calls.append(xs)
        return [x * 2 for x in xs]

    assert _gather(Batcher(double, 64, 100), range(10)) == [i * 2 for i in range(10)]
    assert calls == [list(range(10))]


def test_items_arriving_during_a_batch_form_the_next_one():
    calls, running, go_on = [], threading.Event(), threading.Event()

    def fn(xs):
        calls.append(xs)
        running.set()
        go_on.wait(5)
        return xs

    async def main():
        b = Batcher(fn, 64, 100)
        first = asyncio.create_task(b.submit(0))
        await asyncio.to_thread(running.wait, 5)  # the first item did not wait for company
        rest = [asyncio.create_task(b.submit(i)) for i in range(1, 6)]
        await asyncio.sleep(0)
        go_on.set()
        return await asyncio.gather(first, *rest)

    assert asyncio.run(main()) == list(range(6))
    assert calls == [[0], [1, 2, 3, 4, 5]]


def test_max_size():
    sizes = []
    b = Batcher(lambda xs: sizes.append(len(xs)) or xs, max_size=4, max_waiting=100)
    assert _gather(b, range(10)) == list(range(10))
    assert sizes == [4, 4, 2]


def test_a_failed_batch_fails_every_caller():
    def boom(xs):
        raise ValueError("model crashed")

    out = _gather(Batcher(boom, 8, 100), range(3), return_exceptions=True)
    assert [type(e) for e in out] == [ValueError] * 3
    # A function that loses results is an error, never a wrong answer for someone else.
    out = _gather(Batcher(lambda xs: xs[:1], 8, 100), range(3), return_exceptions=True)
    assert [type(e) for e in out] == [RuntimeError] * 3


def test_retry_singly_isolates_the_bad_item():
    def fn(xs):
        if 2 in xs:
            raise ValueError("bad item")
        return xs

    out = _gather(Batcher(fn, 8, 100, retry_singly=True), range(4), return_exceptions=True)
    assert out[:2] == [0, 1] and out[3] == 3 and isinstance(out[2], ValueError)


def test_overload_is_refused_at_once():
    def slow(xs):
        time.sleep(0.05)
        return xs

    out = _gather(Batcher(slow, 1, max_waiting=2), range(5), return_exceptions=True)
    assert out[:2] == [0, 1] and [type(e) for e in out[2:]] == [Overloaded] * 3


def test_a_caller_that_goes_away_does_not_disturb_the_others():
    async def main():
        b = Batcher(lambda xs: time.sleep(0.02) or xs, 8, 100)
        gone, stays = asyncio.create_task(b.submit(1)), asyncio.create_task(b.submit(2))
        await asyncio.sleep(0)
        gone.cancel()
        return await stays, await b.submit(3)

    assert asyncio.run(main()) == (2, 3)
