"""OpenAI wire format: student answers (plain and streamed) and reading teacher answers."""

import json
import time
import uuid
from typing import Any

from distiller.data.io import serialize_output

ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def error_body(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind}}


def student_response(task: str, output: Any, confidence: float) -> dict:
    return {
        "id": f"distiller-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": f"distiller/{task}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": serialize_output(output)},
                "finish_reason": "stop",
            }
        ],
        "usage": dict(ZERO_USAGE),
        "distiller": {"route": "student", "confidence": round(confidence, 4)},
    }


def student_sse(task: str, output: Any, confidence: float, body: dict):
    """A student answer as an OpenAI chat.completion.chunk stream.

    The whole answer is computed first (we must know the confidence before we commit to
    the student), then sent in small pieces so streaming clients work unchanged.
    """
    cid = f"distiller-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    text = serialize_output(output)
    base = {"id": cid, "object": "chat.completion.chunk", "created": created}
    base["model"] = f"distiller/{task}"

    def event(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def chunk(delta: dict, finish: str | None = None, **extra) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        return event({**base, "choices": [choice], **extra})

    async def gen():
        yield chunk({"role": "assistant", "content": ""})
        for i in range(0, len(text), 16):
            yield chunk({"content": text[i : i + 16]})
        yield chunk({}, "stop", distiller={"route": "student", "confidence": round(confidence, 4)})
        if (body.get("stream_options") or {}).get("include_usage"):
            yield event({**base, "choices": [], "usage": dict(ZERO_USAGE)})
        yield "data: [DONE]\n\n"

    return gen()


def parse_sse(raw: bytes) -> dict[str, Any]:
    """Rebuild the teacher's answer (and usage, if sent) from a captured SSE stream."""
    parts: list[str] = []
    out: dict[str, Any] = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]" or not payload:
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        for choice in data.get("choices") or []:
            if choice.get("index", 0) == 0:
                parts.append((choice.get("delta") or {}).get("content") or "")
        if data.get("usage"):
            out["prompt_tokens"] = data["usage"].get("prompt_tokens")
            out["completion_tokens"] = data["usage"].get("completion_tokens")
        if data.get("model"):
            out["model"] = data["model"]
    out["teacher_output"] = "".join(parts) if parts else None
    return out


def answer_fields(content: bytes) -> dict[str, Any]:
    """What we log from a plain teacher answer. Empty if it is not a chat completion."""
    try:
        data = json.loads(content)
        usage = data.get("usage") or {}
        return {
            "teacher_output": data["choices"][0]["message"].get("content"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "model": data.get("model"),
        }
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {}
