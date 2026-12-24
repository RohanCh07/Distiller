"""The OpenAI-compatible API that apps call: /v1/chat/completions and /v1/models."""

import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from distiller.gateway.auth import require_app, upstream_headers
from distiller.gateway.routing import Call, handle_chat
from distiller.gateway.state import Gateway


def router(gw: Gateway) -> APIRouter:
    r = APIRouter()

    @r.get("/health")
    async def health() -> dict:
        return {"ok": True, "students": sorted(gw.students)}

    @r.post("/v1/chat/completions")
    async def chat(request: Request):
        caller = await require_app(gw, request)
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise HTTPException(400, "the request body must be a JSON object")
        call = Call(raw, body, upstream_headers(gw, request, caller))
        if caller is not None:
            call.api_key, call.account = caller.name, caller.account
        return await handle_chat(gw, call, request.headers)

    @r.get("/v1/models")
    async def models(request: Request):
        caller = await require_app(gw, request)
        up = await gw.teacher.models(upstream_headers(gw, request, caller))
        return Response(up.content, status_code=up.status_code, media_type="application/json")

    return r
