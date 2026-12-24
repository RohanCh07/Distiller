"""Hosted tier: accounts, usage per billing period, invoices."""

import json
import time
from typing import Any


class AccountsMixin:
    def add_account(self, name: str, **terms: Any) -> None:
        cols = ["name", "created_ts", *terms]
        self._run(
            f"INSERT INTO accounts ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [name, time.time(), *terms.values()],
        )

    def get_account(self, name: str) -> dict[str, Any] | None:
        return self._run("SELECT * FROM accounts WHERE name = ?", (name,), fetch="one")

    def list_accounts(self) -> list[dict[str, Any]]:
        return self._run("SELECT * FROM accounts ORDER BY name", fetch="all")

    def usage(self, account: str, start_ts: float, end_ts: float) -> list[dict[str, Any]]:
        """Per task: calls by route and average teacher tokens, for one billing period."""
        return self._run(
            """
            SELECT task,
                   COUNT(*) AS calls,
                   SUM(CASE WHEN route = 'student' THEN 1 ELSE 0 END) AS student_calls,
                   SUM(CASE WHEN route <> 'student' THEN 1 ELSE 0 END) AS teacher_calls,
                   AVG(prompt_tokens) AS teacher_prompt_tokens,
                   AVG(completion_tokens) AS teacher_completion_tokens
            FROM calls WHERE account = ? AND ts >= ? AND ts < ?
            GROUP BY task ORDER BY task
            """,
            (account, start_ts, end_ts),
            fetch="all",
        )

    def save_invoice(
        self, account: str, period: str, amount: float, detail: dict, replace: bool
    ) -> bool:
        exists = self._run(
            "SELECT 1 AS x FROM invoices WHERE account = ? AND period = ?",
            (account, period),
            fetch="one",
        )
        if exists and not replace:
            return False
        if exists:
            self._run("DELETE FROM invoices WHERE account = ? AND period = ?", (account, period))
        self._run(
            "INSERT INTO invoices (account, period, amount_usd, detail, created_ts) VALUES (?, ?, ?, ?, ?)",
            (account, period, amount, json.dumps(detail), time.time()),
        )
        return True

    def invoices(self, account: str | None = None) -> list[dict[str, Any]]:
        if account is None:
            return self._run("SELECT * FROM invoices ORDER BY period, account", fetch="all")
        return self._run(
            "SELECT * FROM invoices WHERE account = ? ORDER BY period", (account,), fetch="all"
        )
