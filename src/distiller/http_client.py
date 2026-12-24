"""The async HTTP client for busy paths: the teacher API and vLLM students.

httpx's own connection pool checks every open connection on every request, which gets very
slow with hundreds of calls in flight (normal for a gateway: LLM calls take seconds). This
keeps httpx's API and uses aiohttp for the connections.
"""

import httpx


def async_client(
    base_url: str,
    timeout: float,
    max_connections: int = 1000,
    headers: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """transport: replaces the network (tests use a mock)."""
    from httpx_aiohttp import HttpxAiohttpClient

    return HttpxAiohttpClient(
        base_url=base_url.rstrip("/"),
        timeout=timeout,
        headers=headers,
        limits=httpx.Limits(max_connections=max_connections),
        transport=transport,
    )
