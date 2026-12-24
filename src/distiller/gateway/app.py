"""The gateway app: an OpenAI-compatible proxy that learns which requests a small model can take.

Follow a request through these files, in this order:

    routes/openai.py   the HTTP endpoint apps call
    auth.py            who is calling: gateway keys, admin checks, hosted-tier accounts
    routing.py         the decision: student or teacher? (off / observe / shadow / serve)
    quality.py         afterwards, in the background: log, compare, audit, promote or demote

They share:

    state.py           Gateway: config, store, teacher client, loaded students, queues
    teacher_client.py  the big model upstream (plain and streamed)
    batching.py        many requests -> one model pass, one database transaction
    cache.py           task modes and API keys, kept in memory for a second
    identify.py        which task a request belongs to
    openai_format.py   OpenAI response shapes and SSE parsing

For operators: routes/admin.py, and routes/stats.py with insights.py (the dashboard).
"""

import asyncio
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from distiller.gateway.config import GatewayConfig
from distiller.gateway.routes import admin, openai, stats
from distiller.gateway.state import Gateway


def create_app(config: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """transport: optional httpx transport for the upstream API (tests use a mock)."""
    gw = Gateway(config, transport)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await run_in_threadpool(gw.load_students)
        watcher = asyncio.create_task(gw.watch_models())
        yield
        watcher.cancel()
        await gw.aclose()

    app = FastAPI(title="Distiller gateway", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def openai_style_errors(_request: Request, exc: HTTPException):
        # OpenAI SDKs expect {"error": {...}}, not FastAPI's {"detail": ...}.
        body = (
            exc.detail
            if isinstance(exc.detail, dict) and "error" in exc.detail
            else {"error": {"message": str(exc.detail), "type": "invalid_request_error"}}
        )
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    for module in (openai, admin, stats):
        app.include_router(module.router(gw))

    app.state.gateway = gw
    app.state.store = gw.store
    app.state.students = gw.students
    app.state.background = gw.background
    return app


def app_from_env() -> FastAPI:
    """App factory for multi-worker uvicorn: reads the config path from DISTILLER_CONFIG."""
    return create_app(GatewayConfig.load(os.environ.get("DISTILLER_CONFIG", "distiller.yaml")))
