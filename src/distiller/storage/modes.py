"""Task modes (off/observe/shadow/serve) and the event log."""

import time
from typing import Any


class ModesMixin:
    def get_mode(self, task: str) -> str | None:
        row = self._run("SELECT mode FROM task_modes WHERE task = ?", (task,), fetch="one")
        return row["mode"] if row else None

    def modes(self) -> dict[str, str]:
        """Every stored mode, by task. Tasks without one use their mode in distiller.yaml."""
        rows = self._run("SELECT task, mode FROM task_modes", fetch="all")
        return {r["task"]: r["mode"] for r in rows}

    def set_mode(
        self, task: str, mode: str, reason: str = "manual", expect: str | None = None
    ) -> bool:
        """Set a task's mode. With expect, only if the stored mode is expect (or unset).

        The conditional form makes concurrent gateways safe: when two instances detect
        the same drift, only one demotion (and one event) happens. Returns True if changed.
        """
        now = time.time()
        sql = (
            "INSERT INTO task_modes (task, mode, ts) VALUES (?, ?, ?) "
            "ON CONFLICT(task) DO UPDATE SET mode = excluded.mode, ts = excluded.ts"
        )
        params: list[Any] = [task, mode, now]
        if expect is not None:
            sql += " WHERE task_modes.mode = ?"
            params.append(expect)
        changed = self._run(sql, params, fetch="rowcount")
        self.version = object()
        if changed:
            self.add_event(task, "mode", f"{mode} ({reason})", ts=now)
        return bool(changed)

    def mode_changed_at(self, task: str) -> float:
        row = self._run("SELECT ts FROM task_modes WHERE task = ?", (task,), fetch="one")
        return row["ts"] if row else 0.0

    # ---------- events ----------

    def add_event(self, task: str, kind: str, detail: str, ts: float | None = None) -> None:
        self._run(
            "INSERT INTO events (ts, task, kind, detail) VALUES (?, ?, ?, ?)",
            (ts or time.time(), task, kind, detail),
        )

    def events(self, limit: int = 20, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            return self._run(
                "SELECT * FROM events WHERE kind = ? ORDER BY ts DESC LIMIT ?",
                (kind, limit),
                fetch="all",
            )
        return self._run("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,), fetch="all")
