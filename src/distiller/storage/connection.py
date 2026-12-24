"""Running SQL on SQLite or Postgres from many threads.

SQLite: one connection per thread. Reads run side by side (WAL mode); writes take turns.
Postgres: a small pool of connections shared by all threads, so the number of
connections does not grow with traffic. Connections that broke are replaced.
"""

import queue
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

PG_MAX_CONNECTIONS = 8  # per gateway process


def is_postgres(url: str | Path) -> bool:
    return str(url).startswith(("postgres://", "postgresql://"))


class ConnectionLost(RuntimeError):
    """The Postgres connection broke during a query, e.g. because the server restarted."""


class _PostgresPool:
    def __init__(self, url: str, size: int = PG_MAX_CONNECTIONS):
        self.url = url
        self._slots = threading.BoundedSemaphore(size)
        self._idle: queue.LifoQueue = queue.LifoQueue()

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Postgres needs: pip install 'distiller[postgres]'") from e
        return psycopg.connect(self.url, autocommit=True, row_factory=dict_row)

    def _drop_idle(self) -> None:
        while True:
            try:
                self._idle.get_nowait().close()
            except queue.Empty:
                return

    @contextmanager
    def connection(self) -> Iterator[Any]:
        with self._slots:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                conn = self._connect()
            try:
                yield conn
            finally:
                if conn.closed:  # the idle ones are most likely dead too
                    self._drop_idle()
                else:
                    self._idle.put(conn)

    def run(self, sql: str, params, fetch: str | None):
        with self.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    return _fetch(cur, fetch)
            except Exception as e:
                if conn.closed:
                    raise ConnectionLost(str(e)) from e
                raise


class Database:
    """SQL with `?` placeholders on either backend. Rows come back as plain dicts."""

    def __init__(self, url: str | Path):
        self.url = str(url)
        self.postgres = is_postgres(url)
        if self.postgres:
            self._pool = _PostgresPool(self.url)
        else:
            Path(self.url).parent.mkdir(parents=True, exist_ok=True)
            self._local = threading.local()
            self._write_lock = threading.Lock()

    def _sqlite(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.url, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            # Safe with WAL: a power cut can lose the last moments of logs, never corrupt.
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    @contextmanager
    def _sqlite_write(self) -> Iterator[sqlite3.Connection]:
        """One transaction: commit on success, roll back on error."""
        with self._write_lock, self._sqlite() as conn:
            yield conn

    def _run(self, sql: str, params=(), fetch: str | None = None):
        """Execute one statement. fetch: None | 'one' | 'all' | 'rowcount'."""
        reading = sql.lstrip()[:6].upper() in ("SELECT", "PRAGMA")
        if self.postgres:
            sql = sql.replace("?", "%s")
            try:
                return self._pool.run(sql, params, fetch)
            except ConnectionLost:
                if not reading:  # a write may have gone through before the connection broke
                    raise
                return self._pool.run(sql, params, fetch)
        if reading:
            return _fetch(self._sqlite().execute(sql, params), fetch)
        with self._sqlite_write() as conn:
            return _fetch(conn.execute(sql, params), fetch)

    def _run_many(self, sql: str, rows: list[tuple], returning: bool = False) -> list:
        """One statement for many rows, in one transaction. returning: first column per row."""
        if self.postgres:
            # Pipelined by psycopg: one network round trip for the batch, not one per row.
            with (
                self._pool.connection() as conn,
                conn.pipeline(),
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.executemany(sql.replace("?", "%s"), rows, returning=returning)
                out = []
                while returning:
                    out.append(next(iter(cur.fetchone().values())))
                    if not cur.nextset():
                        break
                return out
        with self._sqlite_write() as conn:
            if returning:
                return [conn.execute(sql, row).fetchone()[0] for row in rows]
            conn.executemany(sql, rows)
            return []


def _fetch(cur, fetch: str | None):
    if fetch == "one":
        row = cur.fetchone()
        return _plain(row) if row is not None else None
    if fetch == "all":
        return [_plain(r) for r in cur.fetchall()]
    if fetch == "rowcount":
        return cur.rowcount
    return None


def _plain(row) -> dict[str, Any]:
    """Row -> dict with plain Python numbers (Postgres AVG returns Decimal)."""
    d = dict(row)
    for k, v in d.items():
        if isinstance(v, Decimal):
            d[k] = float(v)
    return d
