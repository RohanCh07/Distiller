"""Logged gateway calls: write, update, read, export."""

import json
import time
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

from distiller.storage.base import CONTENT_FIELDS

CALL_COLUMNS = (
    "ts", "task", "mode", "route", "audited", "input", "request", "teacher_output",
    "student_output", "student_confidence", "agree", "teacher_ms", "student_ms",
    "prompt_tokens", "completion_tokens", "model", "api_key", "streamed", "account",
)  # fmt: skip
INSERT_CALL = (
    f"INSERT INTO calls ({', '.join(CALL_COLUMNS)}) "
    f"VALUES ({', '.join('?' * len(CALL_COLUMNS))}) RETURNING id"
)


class CallsMixin:
    def log_call(self, **fields: Any) -> int:
        return self.log_calls([fields])[0]

    def log_calls(self, batch: list[dict[str, Any]]) -> list[int]:
        """Insert many calls in one transaction; returns their ids in order."""
        rows = []
        for fields in batch:
            if unknown := fields.keys() - set(CALL_COLUMNS):
                raise TypeError(f"unknown call fields: {sorted(unknown)}")
            fields = self._protect({"ts": time.time(), "audited": 0, **fields})
            rows.append(tuple(fields.get(c) for c in CALL_COLUMNS))
        return self._run_many(INSERT_CALL, rows, returning=True)

    def update_call(self, call_id: int, **fields: Any) -> None:
        self.update_calls([(call_id, fields)])

    def update_calls(self, batch: list[tuple[int, dict[str, Any]]]) -> None:
        """Set fields on many calls: [(call id, {column: value}), ...]."""
        self._update_rows([(call_id, self._protect(fields)) for call_id, fields in batch])

    def _update_rows(self, batch: list[tuple[int, dict[str, Any]]]) -> None:
        by_columns: dict[tuple[str, ...], list[tuple]] = defaultdict(list)
        for call_id, fields in batch:
            if fields:
                by_columns[tuple(fields)].append((*fields.values(), call_id))
        for columns, rows in by_columns.items():
            sets = ", ".join(f"{c} = ?" for c in columns)
            self._run_many(f"UPDATE calls SET {sets} WHERE id = ?", rows)

    def get_call(self, call_id: int) -> dict[str, Any] | None:
        row = self._run("SELECT * FROM calls WHERE id = ?", (call_id,), fetch="one")
        return self._reveal(row) if row else None

    def _pages(self, columns: str, where: str, params: list, size: int = 1000) -> Iterator[list]:
        """Matching calls, oldest first, one page at a time: logs can outgrow memory."""
        last = 0
        while True:
            rows = self._run(
                f"SELECT {columns} FROM calls WHERE id > ? AND {where} ORDER BY id LIMIT ?",
                [last, *params, size],
                fetch="all",
            )
            if rows:
                yield rows
            if len(rows) < size:
                return
            last = rows[-1]["id"]

    def iter_calls(
        self, task: str | None = None, task_prefix: str | None = None, since_ts: float = 0
    ) -> Iterator[dict[str, Any]]:
        """Decrypted call rows, oldest first."""
        where, params = "ts >= ?", [since_ts]
        if task is not None:
            where += " AND task = ?"
            params.append(task)
        if task_prefix is not None:
            where += " AND task LIKE ?"
            params.append(task_prefix + "%")
        for page in self._pages("*", where, params):
            for row in page:
                yield self._reveal(row)

    def export_training_rows(self, task: str) -> Iterator[dict[str, Any]]:
        """Logged teacher answers in chat format, ready for `distiller train`."""
        where = "task = ? AND teacher_output IS NOT NULL"
        for page in self._pages("id, request, teacher_output", where, [task]):
            for r in map(self._reveal, page):
                messages = json.loads(r["request"]) if r["request"] else []
                messages = [m for m in messages if m.get("role") != "assistant"]
                answer = {"role": "assistant", "content": r["teacher_output"]}
                yield {"messages": [*messages, answer]}

    def rename_task(self, old: str, new: str) -> int:
        """Move logged calls to another task name (used by task discovery)."""
        return self._run("UPDATE calls SET task = ? WHERE task = ?", (new, old), fetch="rowcount")

    def rotate_encryption(self) -> int:
        """Re-encrypt every stored content value with the current first key."""
        if not self.cipher:
            raise ValueError("no encryption key configured")
        n = 0
        for page in self._pages(f"id, {', '.join(CONTENT_FIELDS)}", "1 = 1", []):
            changed = []
            for row in page:
                new = {f: self.cipher.rotate(row[f]) for f in CONTENT_FIELDS if row[f] is not None}
                if new:
                    changed.append((row["id"], new))
            self._update_rows(changed)
            n += len(changed)
        return n
