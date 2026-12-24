"""How many requests per second can one gateway process handle?

Starts a fake teacher (answers after 50 ms) and a real gateway over HTTP on this machine,
then sends requests from many clients at once. In serve mode a fake student takes 5 ms per
model pass plus 0.2 ms per input, about what a small encoder needs on a GPU. So this
measures the gateway itself, not a model.

Usage:
  python scripts/bench_gateway.py                          # observe and serve, SQLite
  python scripts/bench_gateway.py --clients 500 --database postgresql://...
"""

import argparse
import asyncio
import json
import multiprocessing
import statistics
import tempfile
import time

import aiohttp
import uvicorn
from fastapi import FastAPI
from fastapi.responses import Response

from distiller.gateway.app import create_app
from distiller.gateway.config import GatewayConfig
from distiller.serving.registry import Answer
from distiller.spec import TaskSpec

TEACHER_PORT, GATEWAY_PORT = 9151, 9152
REPLY = json.dumps(
    {
        "id": "x",
        "object": "chat.completion",
        "model": "teacher",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "card_arrival"}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44},
    }
)
REQUEST = {
    "model": "teacher",
    "messages": [
        {"role": "system", "content": "Classify the bank customer message into one intent."},
        {"role": "user", "content": "my card has not arrived yet, it has been two weeks"},
    ],
}


class FakeStudent:
    max_batch = 32
    spec = TaskSpec.model_validate(
        {"name": "bench", "type": "classification", "data": {"path": "unused"}}
    )

    def answer(self, inputs: list[str]) -> list[Answer]:
        time.sleep(0.005 + 0.0002 * len(inputs))
        return [Answer("card_arrival", 0.99, True) for _ in inputs]


def run_teacher() -> None:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat() -> Response:
        await asyncio.sleep(0.05)
        return Response(REPLY, media_type="application/json")

    uvicorn.run(app, port=TEACHER_PORT, log_level="warning")


def run_gateway(mode: str, database: str) -> None:
    config = {
        "database": database,
        "audit_rate": 0,
        "teacher": {"base_url": f"http://127.0.0.1:{TEACHER_PORT}/v1"},
        "tasks": {"bench": {"mode": mode}},
    }
    app = create_app(GatewayConfig.model_validate(config))
    app.state.students["bench"] = FakeStudent()
    uvicorn.run(app, port=GATEWAY_PORT, log_level="warning")


async def measure(clients: int, seconds: float) -> dict:
    latencies: list[float] = []
    failed = 0
    connector = aiohttp.TCPConnector(limit=clients)
    async with aiohttp.ClientSession(f"http://127.0.0.1:{GATEWAY_PORT}", connector=connector) as s:
        for _ in range(100):  # wait until the gateway is up
            try:
                async with s.get("/health"):
                    break
            except aiohttp.ClientError:
                await asyncio.sleep(0.1)
        end = time.perf_counter() + seconds

        async def client() -> None:
            nonlocal failed
            while (start := time.perf_counter()) < end:
                headers = {"X-Distiller-Task": "bench"}
                async with s.post("/v1/chat/completions", json=REQUEST, headers=headers) as r:
                    await r.read()
                    failed += r.status != 200
                latencies.append(1000 * (time.perf_counter() - start))

        await asyncio.gather(*(client() for _ in range(clients)))
    cuts = statistics.quantiles(latencies, n=100)
    return {
        "requests_per_second": round(len(latencies) / seconds),
        "p50_ms": round(cuts[49], 1),
        "p99_ms": round(cuts[98], 1),
        "failed": failed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clients", type=int, default=100, help="Requests in flight at once")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--modes", default="observe,serve")
    ap.add_argument("--database", help="Default: a temporary SQLite file")
    args = ap.parse_args()

    teacher = multiprocessing.Process(target=run_teacher, daemon=True)
    teacher.start()
    with tempfile.TemporaryDirectory() as tmp:
        for mode in args.modes.split(","):
            database = args.database or f"{tmp}/{mode}.db"
            gateway = multiprocessing.Process(target=run_gateway, args=(mode, database))
            gateway.start()
            try:
                result = asyncio.run(measure(args.clients, args.seconds))
            finally:
                gateway.terminate()
                gateway.join()
            print(json.dumps({"mode": mode, "clients": args.clients, **result}))
    teacher.terminate()


if __name__ == "__main__":
    main()
