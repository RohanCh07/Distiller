"""Tables, for SQLite and Postgres, and columns added since the first release."""

# {ID}, {FLOAT} differ between SQLite and Postgres. Everything else is portable SQL.
SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id {ID},
    ts {FLOAT} NOT NULL,
    task TEXT NOT NULL,
    mode TEXT NOT NULL,
    route TEXT NOT NULL,
    audited INTEGER NOT NULL DEFAULT 0,
    input TEXT,
    request TEXT,
    teacher_output TEXT,
    student_output TEXT,
    student_confidence {FLOAT},
    agree INTEGER,
    teacher_ms {FLOAT},
    student_ms {FLOAT},
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    model TEXT
);
CREATE INDEX IF NOT EXISTS calls_task_ts ON calls(task, ts);
CREATE INDEX IF NOT EXISTS calls_compared ON calls(task, id) WHERE agree IS NOT NULL;
CREATE TABLE IF NOT EXISTS task_modes (task TEXT PRIMARY KEY, mode TEXT NOT NULL, ts {FLOAT});
CREATE TABLE IF NOT EXISTS events (ts {FLOAT}, task TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS api_keys (
    id {ID},
    name TEXT NOT NULL UNIQUE,
    key_hash TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    created_ts {FLOAT} NOT NULL,
    revoked_ts {FLOAT},
    last_used_ts {FLOAT}
);
CREATE TABLE IF NOT EXISTS accounts (
    name TEXT PRIMARY KEY,
    share REAL NOT NULL,
    min_monthly_usd REAL NOT NULL DEFAULT 0,
    teacher_usd_per_1m_in REAL NOT NULL,
    teacher_usd_per_1m_out REAL NOT NULL,
    student_usd_per_1k REAL NOT NULL DEFAULT 0,
    created_ts {FLOAT} NOT NULL
);
CREATE TABLE IF NOT EXISTS invoices (
    account TEXT NOT NULL,
    period TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    detail TEXT NOT NULL,
    created_ts {FLOAT} NOT NULL,
    PRIMARY KEY (account, period)
);
CREATE TABLE IF NOT EXISTS retrain_jobs (
    id {ID},
    task TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    detail TEXT,
    created_ts {FLOAT} NOT NULL,
    started_ts {FLOAT},
    finished_ts {FLOAT}
);
"""

# Columns added after the first release: added to existing databases on start-up.
CALL_COLUMNS_ADDED = {"api_key": "TEXT", "streamed": "INTEGER", "account": "TEXT"}
KEY_COLUMNS_ADDED = {"account": "TEXT"}
