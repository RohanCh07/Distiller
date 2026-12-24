"""The core of Distiller: for each request, decide who answers.

    off      teacher answers, nothing logged
    observe  teacher answers, call logged
    shadow   teacher answers; the student is compared with it in the background
    serve    student answers if it is confident, else the teacher (a fallback: new
             training data); a small share of student answers is audited by the teacher

Fails open: if anything in Distiller breaks, the request goes straight to the teacher.
What happens after the answer (logging, comparing, promoting) is in quality.py.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi.responses import JSONResponse, Response, StreamingResponse

from distiller.data.io import input_from_messages, serialize_output
from distiller.gateway import quality
from distiller.gateway.batching import Overloaded
from distiller.gateway.config import Mode
from distiller.gateway.identify import identify
from distiller.gateway.openai_format import student_response, student_sse
from distiller.gateway.state import Gateway

log = logging.getLogger("distiller.gateway")


@dataclass
class Call:
    """One /v1/chat/completions request on its way through the gateway."""

    raw: bytes  # the request body as the app sent it
    body: dict  # the same, parsed
    upstream_headers: dict
    api_key: str | None = None
    account: str | None = None
    ts: float = field(default_factory=time.time)
    # Filled in by _identify():
    task: str = "unassigned"
    mode: Mode = Mode.off
    text: str = ""  # what the student sees

    @property
    def stream(self) -> bool:
        return bool(self.body.get("stream"))

    def plain_body(self) -> bytes:
        """The request without streaming, for audits."""
        if not self.stream:
            return self.raw
        skip = ("stream", "stream_options")
        return json.dumps({k: v for k, v in self.body.items() if k not in skip}).encode()

    def log_fields(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "task": self.task,
            "mode": self.mode.value,
            "api_key": self.api_key,
            "account": self.account,
            "input": self.text,
            "request": self.body.get("messages") or [],
        }


async def handle_chat(gw: Gateway, call: Call, request_headers) -> Response:
    await _identify(gw, call, request_headers)
    if call.mode == Mode.off:
        return await _teacher_answers(gw, call, route=None)

    route, student_fields = "teacher", {}
    if call.mode == Mode.serve and call.task in gw.students:
        answer, student_fields = await _ask_student(gw, call)
        if answer is not None and answer.confident:
            gw.spawn(quality.log_student_call(gw, call, answer.output, student_fields))
            return _student_answers(call, answer)
        route = "fallback"
    return await _teacher_answers(gw, call, route, student_fields)


async def _identify(gw: Gateway, call: Call, request_headers) -> None:
    """Which task is this, in which mode? If that fails, the call stays in mode off."""
    try:
        messages = call.body.get("messages") or []
        task = identify(request_headers, messages, gw.config)
        text = input_from_messages(messages)
        if gw.store.scrubber:  # the student sees what training data will look like
            text = gw.store.scrubber.scrub(text)
        call.mode = await gw.current_mode(task)
        call.task, call.text = task, text
    except Exception:
        log.exception("routing failed; passing through")
        call.mode = Mode.off


async def _ask_student(gw: Gateway, call: Call) -> tuple[Any, dict[str, Any]]:
    """(answer, fields to log), or (None, {}) if the student could not answer."""
    start = time.perf_counter()
    try:
        answer = await gw.answer(call.task, call.text)
        output = None if answer.output is None else serialize_output(answer.output)
    except Overloaded:
        return None, {}  # busy: the teacher takes this one
    except Exception:
        log.exception("student failed for %s; falling back to teacher", call.task)
        return None, {}
    return answer, {
        "student_output": output,
        "student_confidence": answer.confidence,
        "student_ms": 1000 * (time.perf_counter() - start),
    }


def _student_answers(call: Call, answer) -> Response:
    headers = {"x-distiller-route": "student"}
    if call.stream:
        events = student_sse(call.task, answer.output, answer.confidence, call.body)
        return StreamingResponse(events, media_type="text/event-stream", headers=headers)
    reply = student_response(call.task, answer.output, answer.confidence)
    return JSONResponse(reply, headers=headers)


async def _teacher_answers(
    gw: Gateway, call: Call, route: str | None, student_fields: dict[str, Any] | None = None
) -> Response:
    """Ask the teacher and pass its answer on unchanged. route=None: don't log."""

    def log_call(reply) -> None:
        gw.spawn(quality.log_teacher_call(gw, call, reply, route, student_fields or {}))

    if call.stream:
        on_done = log_call if route else None
        return await gw.teacher.stream(
            call.raw, call.upstream_headers, on_done, route=route or "teacher"
        )
    reply = await gw.teacher.chat(call.raw, call.upstream_headers)
    if route:
        log_call(reply)
    headers = {"x-distiller-route": route} if route else None
    return Response(reply.content, reply.status, headers, media_type="application/json")
