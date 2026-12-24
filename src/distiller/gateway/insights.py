"""Per-task numbers for the dashboard, computed from logged calls (no content needed).

Everything here comes from the calls table: confidence the student reported, whether the
teacher agreed (shadow comparisons and serve-mode audits), and latencies. Nothing is
estimated or simulated.
"""

import json
import math
from pathlib import Path
from typing import Any


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _bucket_seconds(hours: float) -> int:
    if hours <= 24:
        return 3600
    if hours <= 168:
        return 6 * 3600
    return 86400


def task_report(rows: list[dict[str, Any]], hours: float) -> dict[str, Any]:
    """rows: Store.call_metrics() output for one task."""
    with_conf = [r for r in rows if r["student_confidence"] is not None]
    compared = [r for r in with_conf if r["agree"] is not None]

    # Confidence histogram, 20 bins on [0, 1], by what happened to the request.
    bins = 20
    hist = [
        {"lo": i / bins, "hi": (i + 1) / bins, "student": 0, "fallback": 0, "shadow": 0}
        for i in range(bins)
    ]
    for r in with_conf:
        i = min(bins - 1, max(0, int(r["student_confidence"] * bins)))
        kind = r["route"] if r["route"] in ("student", "fallback") else "shadow"
        hist[i][kind] += 1

    # Reliability: does the student's confidence match how often the teacher agrees?
    rel_bins = 10
    reliability = []
    for i in range(rel_bins):
        lo, hi = i / rel_bins, (i + 1) / rel_bins
        group = [
            r
            for r in compared
            if lo <= r["student_confidence"] < hi
            or (i == rel_bins - 1 and r["student_confidence"] >= 1)
        ]
        if group:
            reliability.append(
                {
                    "lo": lo,
                    "hi": hi,
                    "n": len(group),
                    "confidence": _mean([r["student_confidence"] for r in group]),
                    "agreement": _mean([r["agree"] for r in group]),
                }
            )
    ece = None
    if compared:
        ece = sum(b["n"] * abs(b["confidence"] - b["agreement"]) for b in reliability) / len(
            compared
        )

    # What-if: for each cut-off, the share of requests the student would keep and how
    # often the teacher agreed with it on those (compared requests only).
    confs = sorted(r["student_confidence"] for r in with_conf)
    cmp_sorted = sorted((r["student_confidence"], r["agree"]) for r in compared)
    whatif = []
    n_all, n_cmp = len(confs), len(cmp_sorted)
    j_all = j_cmp = 0
    agree_suffix = [0] * (n_cmp + 1)
    for k in range(n_cmp - 1, -1, -1):
        agree_suffix[k] = agree_suffix[k + 1] + cmp_sorted[k][1]
    for step in range(101):
        t = step / 100
        while j_all < n_all and confs[j_all] < t:
            j_all += 1
        while j_cmp < n_cmp and cmp_sorted[j_cmp][0] < t:
            j_cmp += 1
        kept_cmp = n_cmp - j_cmp
        whatif.append(
            {
                "threshold": t,
                "coverage": (n_all - j_all) / n_all if n_all else None,
                "agreement": agree_suffix[j_cmp] / kept_cmp if kept_cmp else None,
                "compared": kept_cmp,
            }
        )

    # Agreement over time, split by where the comparison came from.
    bucket = _bucket_seconds(hours)
    by_bucket: dict[tuple[int, str], list[int]] = {}
    for r in compared:
        source = "audit" if r["audited"] else "shadow" if r["mode"] == "shadow" else None
        if source is None:
            continue
        b = int(r["ts"] // bucket) * bucket
        by_bucket.setdefault((b, source), []).append(r["agree"])
    agreement_series = [
        {"bucket": b, "source": src, "n": len(v), "agreement": sum(v) / len(v)}
        for (b, src), v in sorted(by_bucket.items())
    ]

    student_ms = [r["student_ms"] for r in rows if r["student_ms"] is not None]
    teacher_ms = [r["teacher_ms"] for r in rows if r["teacher_ms"] is not None]
    served = sum(1 for r in rows if r["route"] == "student")
    return {
        "calls": len(rows),
        "served_by_student": served,
        "fallbacks": sum(1 for r in rows if r["route"] == "fallback"),
        "with_confidence": len(with_conf),
        "compared": len(compared),
        "agreement": _mean([r["agree"] for r in compared]),
        "ece": ece,
        "latency": {
            "student_p50": _percentile(student_ms, 0.5),
            "student_p95": _percentile(student_ms, 0.95),
            "teacher_p50": _percentile(teacher_ms, 0.5),
            "teacher_p95": _percentile(teacher_ms, 0.95),
        },
        "confidence_histogram": hist,
        "reliability": reliability,
        "whatif": whatif,
        "agreement_bucket": bucket,
        "agreement_series": agreement_series,
    }


def offline_routing(model_dir: str | Path | None) -> dict[str, Any] | None:
    """The threshold and held-out test curve saved by `distiller train` (routing.json)."""
    if not model_dir:
        return None
    path = Path(model_dir) / "routing.json"
    try:
        routing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {
        "threshold": routing.get("threshold"),
        "test_curve": routing.get("test_curve") or [],
        "calibration": (routing.get("calibration") or {}).get("method"),
    }
