"""The big model upstream: plain calls and relayed streams. Bodies pass through unchanged."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from fastapi.responses import JSONResponse, Response, StreamingResponse

from distiller.gateway.config import TeacherSettings
from distiller.gateway.openai_format import error_body
from distiller.http_client import async_client

log = logging.getLogger("distiller.gateway")


@dataclass
class TeacherReply:
    status: int
    content: bytes  # a JSON body, or the captured SSE stream if streamed
    ms: float
    streamed: bool = False


class TeacherClient:
    def __init__(self, settings: TeacherSettings, transport: httpx.AsyncBaseTransport | None):
        self.http = async_client(
            settings.base_url,
            settings.timeout_seconds,
            max_connections=settings.max_connections,
            transport=transport,
        )
        self.chat_url = self.http.base_url.join("chat/completions")  # parsed once, not per call

    async def aclose(self) -> None:
        await self.http.aclose()

    def _request(self, body: bytes, headers: dict) -> httpx.Request:
        headers = {"content-type": "application/json", **headers}
        return self.http.build_request("POST", self.chat_url, content=body, headers=headers)

    async def chat(self, body: bytes, headers: dict) -> TeacherReply:
        """One plain call. An unreachable teacher is a 502 in the OpenAI error shape."""
        start = time.perf_counter()
        try:
            r = await self.http.send(self._request(body, headers))
        except httpx.HTTPError as e:
            return TeacherReply(502, json.dumps(_unreachable(e)).encode(), 0.0)
        ms = 1000 * (time.perf_counter() - start)
        content = r.content
        if "json" not in r.headers.get("content-type", ""):
            try:
                json.loads(content)
            except ValueError:  # e.g. a proxy's HTML error page
                content = json.dumps({"error": {"message": r.text}}).encode()
        return TeacherReply(r.status_code, content, ms)

    async def models(self, headers: dict) -> httpx.Response:
        return await self.http.get("/models", headers=headers)

    async def stream(
        self,
        body: bytes,
        headers: dict,
        on_done: Callable[[TeacherReply], None] | None = None,
        route: str = "teacher",
    ) -> Response:
        """Relay the teacher's SSE stream unchanged; hand the captured bytes to on_done."""
        start = time.perf_counter()
        headers = {**headers, "accept-encoding": "identity"}  # we relay the bytes as they are
        try:
            upstream = await self.http.send(self._request(body, headers), stream=True)
        except httpx.HTTPError as e:
            return JSONResponse(_unreachable(e), status_code=502)

        async def relay():
            captured = bytearray()
            try:
                async for chunk in upstream.aiter_raw():
                    if on_done is not None:
                        captured += chunk
                    yield chunk
            finally:
                await upstream.aclose()
            if on_done is not None:
                ms = 1000 * (time.perf_counter() - start)
                on_done(TeacherReply(upstream.status_code, bytes(captured), ms, streamed=True))

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
            headers={"x-distiller-route": route},
        )


def _unreachable(e: httpx.HTTPError) -> dict:
    log.error("teacher unreachable: %s", e)
    return error_body(f"teacher unreachable: {e}", "bad_gateway")
