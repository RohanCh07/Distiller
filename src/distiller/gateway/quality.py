"""After the answer is sent: log the call, compare student and teacher, act on the result.

    shadow  the teacher answered; the student now answers too, and agreement is logged
    serve   the student answered; for a small random share (audits) the teacher answers too

Agreement then decides the task's mode: shadow -> serve when it is high enough (if
promotion is on), serve -> shadow when it drops (drift). All of this runs in the
background, so it can neither slow down nor break a request.
"""

import json
import logging
import random
import time
from typing import TYPE_CHECKING, Any

from distiller.data.io import serialize_output
from distiller.eval.metrics import is_correct
from distiller.gateway.batching import Overloaded
from distiller.gateway.config import GatewayConfig, Mode
from distiller.gateway.openai_format import answer_fields, parse_sse
from distiller.gateway.teacher_client import TeacherReply
from distiller.spec import TaskSpec, TaskType
from distiller.storage.db import Store

if TYPE_CHECKING:
    from distiller.gateway.routing import Call
    from distiller.gateway.state import Gateway

log = logging.getLogger("distiller.gateway")


# ---------- logging, then comparing ----------


async def log_teacher_call(
    gw: "Gateway", call: "Call", reply: TeacherReply, route: str, student_fields: dict[str, Any]
) -> None:
    """The teacher answered (route: teacher, or fallback if the student was not confident)."""
    fields: dict[str, Any] = {"teacher_ms": reply.ms}
    if reply.status == 200:
        fields |= parse_sse(reply.content) if reply.streamed else answer_fields(reply.content)
    fields |= {"route": route, "streamed": int(call.stream)}
    call_id = await _log(gw, {**call.log_fields(), **fields, **student_fields})
    if call_id and call.mode == Mode.shadow and reply.status == 200 and call.task in gw.students:
        await _shadow_compare(gw, call, call_id, fields.get("teacher_output"))


async def log_student_call(
    gw: "Gateway", call: "Call", output: Any, student_fields: dict[str, Any]
) -> None:
    """The student answered. Audited calls also go to the teacher."""
    audited = should_audit(gw.config)
    fields = {"route": "student", "audited": int(audited), **student_fields}
    call_id = await _log(gw, {**call.log_fields(), **fields})
    if call_id and audited:
        await _audit(gw, call, call_id, output)


async def _log(gw: "Gateway", fields: dict[str, Any]) -> int | None:
    try:
        return await gw.new_calls.submit(fields)
    except Exception as e:
        log.error("call for %s was answered but not logged: %s", fields["task"], e)
        return None


async def _shadow_compare(gw: "Gateway", call: "Call", call_id: int, teacher_output: str | None):
    try:
        spec = gw.students[call.task].spec
        start = time.perf_counter()
        answer = await gw.answer(call.task, call.text)
        ms = 1000 * (time.perf_counter() - start)
        fields = {
            "student_output": None if answer.output is None else serialize_output(answer.output),
            "student_confidence": answer.confidence,
            "student_ms": ms,
            "agree": _agreement(spec, answer.output, teacher_output or None),
        }
        await gw.call_updates.submit((call_id, fields))
        if gw.config.promote.enabled:
            await gw.compared.submit((call.task, "shadow"))
    except Overloaded:
        pass  # busy: a comparison can be skipped, a customer's request cannot
    except Exception:
        log.exception("shadow comparison failed for %s", call.task)


async def _audit(gw: "Gateway", call: "Call", call_id: int, output: Any) -> None:
    try:
        reply = await gw.teacher.chat(call.plain_body(), call.upstream_headers)
        fields: dict[str, Any] = {"teacher_ms": reply.ms}
        if reply.status == 200:
            fields |= answer_fields(reply.content)
        if fields.get("teacher_output") is not None:
            spec = gw.students[call.task].spec
            fields["agree"] = _agreement(spec, output, fields["teacher_output"])
        await gw.call_updates.submit((call_id, fields))
        await gw.compared.submit((call.task, "audit"))
    except Exception:
        log.exception("audit failed for %s", call.task)


def _agreement(spec: TaskSpec, student_output: Any, teacher_output: str | None) -> int | None:
    """1 or 0, or None when the teacher gave no usable answer to compare with."""
    if teacher_output is None:
        return None
    gold: Any = teacher_output.strip()
    if spec.type == TaskType.extraction:
        try:
            gold = json.loads(teacher_output)
        except json.JSONDecodeError:
            return None
        if gold is None:
            return None
    return int(is_correct(spec, student_output, gold))


# ---------- what agreement leads to ----------


def should_audit(config: GatewayConfig) -> bool:
    """Send a small random share of student-served requests to the teacher too."""
    return random.random() < config.audit_rate


def act_on_agreement(store: Store, config: GatewayConfig, task: str, source: str) -> None:
    """Called after new comparisons for a task. source: 'shadow' or 'audit'."""
    if source == "shadow":
        if check_promotion(store, config, task):
            log.warning("task %s auto-promoted to serve", task)
    elif check_drift(store, config, task):
        log.warning("task %s auto-demoted to shadow", task)
        if config.retrain.enabled:
            store.enqueue_retrain(task, "drift demotion")


def check_promotion(store: Store, config: GatewayConfig, task: str) -> bool:
    """Promote shadow -> serve once shadow agreement is high enough. Returns True if promoted."""
    p = config.promote
    if not p.enabled:
        return False
    samples, agreement = store.recent_agreement(task, p.window, audited_only=False)
    if samples < p.min_samples or agreement < p.min_agreement:
        return False
    reason = f"auto-promoted: shadow agreement {agreement:.1%} over {samples} requests"
    return store.set_mode(task, Mode.serve.value, reason=reason, expect=Mode.shadow.value)


def check_drift(store: Store, config: GatewayConfig, task: str) -> bool:
    """Demote serve -> shadow when audited agreement falls below the floor. Returns True if demoted."""
    d = config.demote
    samples, agreement = store.recent_agreement(task, d.window)
    if samples < d.min_samples or agreement >= d.min_agreement:
        return False
    # Conditional: with several gateways only the first one demotes (one event).
    reason = f"auto-demoted: audit agreement {agreement:.1%} over {samples} requests"
    return store.set_mode(task, Mode.shadow.value, reason=reason, expect=Mode.serve.value)
