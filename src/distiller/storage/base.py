"""Store core: the schema, and the one write/read path for customer content.

Backends:
- SQLite (default): `database: distiller.db`. One file, no extra service. WAL mode and a
  busy timeout let several gateway processes on one machine share it.
- Postgres: `database: postgresql://user:pass@host/db` (needs `distiller[postgres]`).
  Use it when gateways run on more than one machine.

Customer content (input, request, outputs) passes through one write path, where it is
PII-scrubbed and encrypted if configured, and one read path, where it is decrypted.
"""

import json
from pathlib import Path
from typing import Any

from distiller.security.crypto import FieldCipher
from distiller.security.pii import Scrubber
from distiller.storage.connection import Database
from distiller.storage.schema import CALL_COLUMNS_ADDED, KEY_COLUMNS_ADDED, SCHEMA

CONTENT_FIELDS = ("input", "request", "teacher_output", "student_output")


class StoreBase(Database):
    def __init__(
        self,
        url: str | Path,
        cipher: FieldCipher | None = None,
        scrubber: Scrubber | None = None,
    ):
        super().__init__(url)
        self.cipher = cipher
        self.scrubber = scrubber
        # A new object on every mode or key change made through this store, so in-process
        # caches (the gateway's) can drop stale entries at once instead of waiting.
        self.version = object()
        self._init_schema()

    @property
    def path(self) -> Path:
        return Path(self.url)

    def query(self, sql: str, params=()) -> list[dict[str, Any]]:
        """Read-only SQL with ? placeholders (admin tools and tests)."""
        return self._run(sql, params, fetch="all")

    def _init_schema(self) -> None:
        ddl = SCHEMA.format(
            ID="BIGSERIAL PRIMARY KEY" if self.postgres else "INTEGER PRIMARY KEY AUTOINCREMENT",
            FLOAT="DOUBLE PRECISION" if self.postgres else "REAL",
        )
        for stmt in filter(str.strip, ddl.split(";")):
            self._run(stmt)
        for table, added in (("calls", CALL_COLUMNS_ADDED), ("api_keys", KEY_COLUMNS_ADDED)):
            have = set(self._columns(table))
            for col, typ in added.items():
                if col not in have:
                    self._run(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")

    def _columns(self, table: str) -> list[str]:
        if self.postgres:
            rows = self._run(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                (table,),
                fetch="all",
            )
            return [r["column_name"] for r in rows]
        return [r["name"] for r in self._run(f"PRAGMA table_info({table})", fetch="all")]

    # ---------- content protection ----------

    def _protect(self, fields: dict[str, Any]) -> dict[str, Any]:
        out = dict(fields)
        if isinstance(out.get("request"), (list, dict)):
            req = out["request"]
            if self.scrubber and isinstance(req, list):
                req = self.scrubber.scrub_messages(req)
            out["request"] = json.dumps(req, ensure_ascii=False)
        elif self.scrubber and isinstance(out.get("request"), str):
            try:
                out["request"] = json.dumps(
                    self.scrubber.scrub_messages(json.loads(out["request"])), ensure_ascii=False
                )
            except (ValueError, TypeError):
                out["request"] = self.scrubber.scrub(out["request"])
        for f in CONTENT_FIELDS:
            if f in out and isinstance(out[f], str):
                if self.scrubber and f != "request":
                    out[f] = self.scrubber.scrub(out[f])
                if self.cipher:
                    out[f] = self.cipher.encrypt(out[f])
        return out

    def _reveal(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.cipher:
            for f in CONTENT_FIELDS:
                if f in row:
                    row[f] = self.cipher.decrypt(row[f])
        return row
