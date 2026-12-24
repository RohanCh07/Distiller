"""The gateway's runtime state: config, store, teacher client, loaded students, queues.

One `Gateway` object per app. Routes and routing receive it; nothing lives in closures.
"""

import asyncio
import json
import logging
from collections.abc import Coroutine
from typing import Any

import httpx
from fastapi.concurrency import run_in_threadpool

from distiller.gateway import quality
from distiller.gateway.batching import Batcher
from distiller.gateway.cache import StoreCache
from distiller.gateway.config import GatewayConfig, Mode, TaskSettings
from distiller.gateway.teacher_client import TeacherClient

log = logging.getLogger("distiller.gateway")
LOG_LINGER_SECONDS = 0.01  # collect calls this long before writing them together
SHUTDOWN_SECONDS = 10  # time given to logging and audits still running at shutdown


class Gateway:
    def __init__(self, config: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None):
        perf = config.performance
        self.config = config
        self.store = config.open_store()
        self.teacher = TeacherClient(config.teacher, transport)
        self.cache = StoreCache(self.store, perf.cache_seconds)
        self.students: dict[str, Any] = {}  # task -> loaded student
        self.loaded_from: dict[str, str] = {}  # task -> model_dir currently loaded
        self.background: set[asyncio.Task] = set()
        self.last_touch: dict[str, float] = {}  # API key name -> when last_used_ts was written
        self._answers: dict[str, tuple[Any, Batcher]] = {}  # task -> (student, its queue)

        # Database work, after the answer is sent: many rows per transaction.
        size, waiting = perf.log_batch_size, perf.log_max_waiting
        writes = {"linger": LOG_LINGER_SECONDS, "retry_singly": True}
        self.new_calls = Batcher(self.store.log_calls, size, waiting, **writes)
        self.call_updates = Batcher(self._update_calls, size, waiting, **writes)
        # (task, source) with a new comparison: promote or demote? Checked once per batch.
        self.compared = Batcher(self._act_on_agreement, size, waiting)

    # ---------- modes ----------

    def _mode(self, stored: dict[str, str], task: str) -> Mode:
        if task in stored:
            return Mode(stored[task])
        settings = self.config.tasks.get(task)
        return settings.mode if settings else Mode.observe

    def mode_of(self, task: str) -> Mode:
        """For worker threads. On the event loop, use current_mode()."""
        return self._mode(self.cache.get("modes", self.store.modes), task)

    async def current_mode(self, task: str) -> Mode:
        return self._mode(await self.cache.aget("modes", self.store.modes), task)

    # ---------- students ----------

    async def answer(self, task: str, text: str):
        """The task's student answer. Raises batching.Overloaded if too many are waiting."""
        student = self.students[task]
        if hasattr(student, "answer_async"):  # a model server: it batches by itself
            return await student.answer_async(text)
        owner, queue = self._answers.get(task, (None, None))
        if owner is not student:  # first use, or a new model was loaded
            perf = self.config.performance
            size = min(perf.student_batch_size, getattr(student, "max_batch", 1))
            queue = Batcher(student.answer, size, perf.student_max_waiting)
            self._answers[task] = (student, queue)
        return await queue.submit(text)

    def load_student(self, name: str, force: bool = False) -> bool:
        """(Re)load a task's student if its model_dir changed. True if a new model loaded."""
        from distiller.serving.registry import load_student

        settings = self.config.tasks[name]
        model_dir = _resolve_model_dir(name, settings)
        if not model_dir or (not force and self.loaded_from.get(name) == str(model_dir)):
            return False
        try:
            new = load_student(model_dir, settings.serving)
        except Exception:  # a broken model must not stop the gateway or replace a good one
            log.exception("could not load student for %s from %s", name, model_dir)
            return False
        reloading = name in self.students
        self.students[name] = new  # swap: requests in flight keep the old object
        self.loaded_from[name] = str(model_dir)
        log.info("loaded student for %s from %s", name, model_dir)
        if reloading:
            # Start fresh drift/promotion windows for the new model (once across instances).
            best = settings.runs_dir / name / "best.json"
            if self.store.mode_changed_at(name) < (best.stat().st_mtime if best.exists() else 0):
                self.store.set_mode(name, self.mode_of(name).value, reason=f"new model {model_dir}")
        return True

    def load_students(self) -> None:
        for name in self.config.tasks:
            self.load_student(name)

    async def watch_models(self) -> None:
        """Pick up new best.json files written by `distiller train` or the retrain worker."""
        while True:
            await asyncio.sleep(self.config.retrain.reload_seconds)
            for name, settings in self.config.tasks.items():
                if str(settings.model_dir) == "best":
                    try:
                        await run_in_threadpool(self.load_student, name)
                    except Exception:
                        log.exception("model reload check failed for %s", name)

    # ---------- background work ----------

    def spawn(self, work: Coroutine) -> None:
        task = asyncio.create_task(work)
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    def _update_calls(self, batch: list[tuple[int, dict]]) -> list[None]:
        self.store.update_calls(batch)
        return [None] * len(batch)

    def _act_on_agreement(self, batch: list[tuple[str, str]]) -> list[None]:
        for task, source in set(batch):
            quality.act_on_agreement(self.store, self.config, task, source)
        return [None] * len(batch)

    async def aclose(self) -> None:
        if self.background:
            await asyncio.wait(self.background, timeout=SHUTDOWN_SECONDS)
        await self.teacher.aclose()
        for student in self.students.values():
            if hasattr(student, "aclose"):
                await student.aclose()


def _resolve_model_dir(task: str, settings: TaskSettings):
    if settings.model_dir is None:
        return None
    if str(settings.model_dir) == "best":
        best = settings.runs_dir / task / "best.json"
        return json.loads(best.read_text())["model_dir"] if best.exists() else None
    return settings.model_dir
