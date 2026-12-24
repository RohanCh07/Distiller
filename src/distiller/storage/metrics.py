"""Read-only aggregates for the dashboard, drift checks and promotion."""

from typing import Any


class MetricsMixin:
    def recent_agreement(
        self, task: str, window: int, audited_only: bool = True
    ) -> tuple[int, float]:
        """(samples, agreement) over the last `window` compared requests since the last mode change.

        audited_only=True: serve-mode audits (drift). False: shadow comparisons (promotion).
        """
        cond = "audited = 1" if audited_only else "mode = 'shadow'"
        rows = self._run(
            f"SELECT agree FROM calls WHERE task = ? AND {cond} AND agree IS NOT NULL "
            "AND ts > ? ORDER BY id DESC LIMIT ?",
            (task, self.mode_changed_at(task), window),
            fetch="all",
        )
        if not rows:
            return 0, 1.0
        return len(rows), sum(r["agree"] for r in rows) / len(rows)

    def stats(self, account: str | None = None) -> list[dict[str, Any]]:
        where, params = ("WHERE account = ?", (account,)) if account is not None else ("", ())
        q = """
        SELECT task,
               COUNT(*) AS calls,
               SUM(CASE WHEN route = 'student' THEN 1 ELSE 0 END) AS served_by_student,
               SUM(CASE WHEN route = 'fallback' THEN 1 ELSE 0 END) AS fallbacks,
               SUM(CASE WHEN route = 'teacher' THEN 1 ELSE 0 END) AS teacher_only,
               AVG(CASE WHEN mode = 'shadow' THEN agree END) AS shadow_agreement,
               SUM(CASE WHEN mode = 'shadow' AND agree IS NOT NULL THEN 1 ELSE 0 END)
                   AS shadow_samples,
               AVG(CASE WHEN audited = 1 THEN agree END) AS audit_agreement,
               SUM(CASE WHEN audited = 1 AND agree IS NOT NULL THEN 1 ELSE 0 END)
                   AS audit_samples,
               AVG(teacher_ms) AS teacher_ms,
               AVG(CASE WHEN route = 'student' THEN student_ms END) AS student_ms,
               AVG(prompt_tokens + completion_tokens) AS teacher_tokens_per_call,
               AVG(prompt_tokens) AS teacher_prompt_tokens,
               AVG(completion_tokens) AS teacher_completion_tokens
        FROM calls {where} GROUP BY task ORDER BY calls DESC
        """
        return self._run(q.replace("{where}", where), params, fetch="all")

    def timeseries(
        self, bucket_seconds: int = 3600, since_ts: float = 0, account: str | None = None
    ) -> list[dict[str, Any]]:
        """Calls per task, time bucket and route (for dashboard charts)."""
        q = """
        SELECT task, CAST(ts / ? AS INTEGER) * ? AS bucket, route, COUNT(*) AS calls,
               AVG(agree) AS agreement
        FROM calls WHERE ts >= ? {acct} GROUP BY task, bucket, route ORDER BY bucket
        """
        params: list[Any] = [bucket_seconds, bucket_seconds, since_ts]
        q = q.replace("{acct}", "AND account = ?" if account is not None else "")
        if account is not None:
            params.append(account)
        if self.postgres:
            q = q.replace("CAST(ts / ? AS INTEGER) * ?", "FLOOR(ts / ?) * ?")
        return self._run(q, params, fetch="all")

    def call_metrics(
        self, task: str, since_ts: float, account: str | None = None, limit: int = 50_000
    ) -> list[dict[str, Any]]:
        """Numbers only (no content) for one task's recent calls, newest first."""
        sql = (
            "SELECT ts, mode, route, audited, student_confidence, agree, teacher_ms, student_ms "
            "FROM calls WHERE task = ? AND ts >= ?"
        )
        params: list[Any] = [task, since_ts]
        if account is not None:
            sql += " AND account = ?"
            params.append(account)
        params.append(limit)
        return self._run(sql + " ORDER BY id DESC LIMIT ?", params, fetch="all")

    def recent_calls(
        self,
        limit: int = 50,
        task: str | None = None,
        route: str | None = None,
        account: str | None = None,
    ) -> list[dict[str, Any]]:
        """The latest calls with their (decrypted) content, newest first."""
        sql = (
            "SELECT id, ts, task, mode, route, audited, input, teacher_output, student_output, "
            "student_confidence, agree, teacher_ms, student_ms FROM calls WHERE 1 = 1"
        )
        params: list[Any] = []
        for col, val in (("task", task), ("route", route), ("account", account)):
            if val is not None:
                sql += f" AND {col} = ?"
                params.append(val)
        params.append(limit)
        rows = self._run(sql + " ORDER BY id DESC LIMIT ?", params, fetch="all")
        return [self._reveal(r) for r in rows]
