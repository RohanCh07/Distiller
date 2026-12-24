"""Read-only numbers for the dashboard and the hosted tier's usage page."""

import math
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from distiller.gateway.auth import require_admin, scope
from distiller.gateway.state import Gateway

DASHBOARD_HTML = (Path(__file__).parent.parent / "static" / "dashboard.html").read_text(
    encoding="utf-8"
)


def router(gw: Gateway) -> APIRouter:
    r = APIRouter()
    store, config = gw.store, gw.config

    def collect_stats(account: str | None = None) -> dict:
        rows = store.stats(account)
        for row in rows:
            row["mode"] = gw.mode_of(row["task"]).value
            row["has_student"] = row["task"] in gw.students
        return {"tasks": rows, "events": store.events(), "retrain_jobs": store.retrain_jobs(10)}

    @r.get("/stats")
    def stats(request: Request) -> dict:
        caller = require_admin(gw, request)
        data = collect_stats(scope(caller))
        if scope(caller) is not None:  # account admins see their own traffic only
            mine = {t["task"] for t in data["tasks"]}
            data["events"] = [e for e in data["events"] if e["task"] in mine]
            data["retrain_jobs"] = []
        return data

    @r.get("/account/usage")
    def account_usage(request: Request, period: str | None = None, account: str | None = None):
        """Hosted tier: this month's (or period's) bill so far. Platform admins pass ?account=."""
        from distiller.hosted.billing import compute_invoice, current_period

        caller = require_admin(gw, request)
        target = scope(caller) or account
        if target is None:
            raise HTTPException(400, detail={"error": {"message": "pass ?account=<name>"}})
        try:
            return compute_invoice(store, target, period or current_period())
        except ValueError as e:
            raise HTTPException(404, detail={"error": {"message": str(e)}}) from e

    @r.get("/stats/timeseries")
    def timeseries(request: Request, hours: float = 24, bucket: int = 3600) -> dict:
        caller = require_admin(gw, request)
        bucket = max(60, bucket)
        since = time.time() - hours * 3600
        return {"bucket": bucket, "points": store.timeseries(bucket, since, account=scope(caller))}

    @r.get("/stats/task/{task}")
    def task_insights(task: str, request: Request, hours: float = 24) -> dict:
        """Confidence, calibration, agreement and latency for one task (dashboard panels)."""
        from distiller.gateway.insights import offline_routing, task_report

        caller = require_admin(gw, request)
        hours = min(max(hours, 1 / 60), 24 * 90)
        rows = store.call_metrics(task, time.time() - hours * 3600, account=scope(caller))
        report = task_report(rows, hours)
        student = gw.students.get(task)
        threshold = getattr(student, "threshold", None)
        model_dir = gw.loaded_from.get(task)
        report.update(
            task=task,
            hours=hours,
            mode=gw.mode_of(task).value,
            has_student=student is not None,
            threshold=None if threshold is None or math.isinf(threshold) else threshold,
            model_dir=model_dir,
            offline=offline_routing(model_dir),
            policy={
                "audit_rate": config.audit_rate,
                "demote_min_agreement": config.demote.min_agreement,
                "demote_window": config.demote.window,
                "promote_enabled": config.promote.enabled,
                "promote_min_agreement": config.promote.min_agreement,
            },
        )
        return report

    @r.get("/stats/recent")
    def recent_calls(
        request: Request, task: str | None = None, route: str | None = None, limit: int = 50
    ) -> dict:
        """The latest calls with inputs and both answers (admin only: this is customer content)."""
        caller = require_admin(gw, request)
        rows = store.recent_calls(
            max(1, min(limit, 500)), task=task, route=route, account=scope(caller)
        )
        caps = (("input", 2000), ("teacher_output", 1000), ("student_output", 1000))
        for row in rows:
            for f, cap in caps:
                if isinstance(row.get(f), str) and len(row[f]) > cap:
                    row[f] = row[f][:cap] + "…"
        return {"calls": rows}

    @r.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        # The page holds no data; it calls /stats with the admin key (?key= once, then
        # kept in sessionStorage), so the shell itself can be public.
        return DASHBOARD_HTML

    return r
