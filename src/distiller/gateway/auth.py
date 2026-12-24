"""Who is calling: gateway API keys (app / admin), hosted-tier accounts, upstream auth."""

import asyncio
import time

from fastapi import HTTPException, Request
from pydantic import BaseModel

from distiller.gateway.state import Gateway
from distiller.security.keys import hash_key, key_from_headers, same


class Caller(BaseModel):
    name: str
    role: str  # app | admin
    via_authorization: bool  # the key came in the Authorization header
    account: str | None = None  # hosted tier: the customer account the key belongs to


def _auth_error(status: int, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": {"message": message, "type": "invalid_api_key"}})


# ---------- app keys: /v1, on the event loop ----------


async def require_app(gw: Gateway, request: Request) -> Caller | None:
    cfg = gw.config
    key, via_auth = key_from_headers(request.headers)
    caller = _env_caller(gw, key, via_auth)
    if key and caller is None:
        digest = hash_key(key)
        row = await gw.cache.aget(("key", digest), lambda: gw.store.find_api_key(digest))
        caller = _caller(row, via_auth)
        if _needs_touch(gw, caller.name):
            gw.spawn(asyncio.to_thread(gw.store.touch_api_key, caller.name))
    if caller is None and (cfg.security.require_api_key or cfg.hosted.enabled):
        raise _auth_error(401, "missing Distiller API key (X-Distiller-Key or Bearer dk-...)")
    if cfg.hosted.enabled and caller is not None and caller.account is None:
        raise _auth_error(403, "hosted mode: this key is not attached to an account")
    return caller


def upstream_headers(gw: Gateway, request: Request, caller: Caller | None) -> dict[str, str]:
    # Never forward a Distiller key upstream: use the configured teacher key instead.
    auth = None if caller and caller.via_authorization else request.headers.get("authorization")
    if not auth and gw.config.teacher.api_key:
        auth = f"Bearer {gw.config.teacher.api_key}"
    return {"Authorization": auth} if auth else {}


# ---------- admin keys: /admin and /stats, in worker threads ----------


def require_admin(gw: Gateway, request: Request, platform: bool = False) -> Caller | None:
    """Admin key check. platform=True: also refuse account-scoped admins (hosted tier)."""
    cfg = gw.config
    key, via_auth = key_from_headers(request.headers, request.query_params)
    caller = _env_caller(gw, key, via_auth)
    if key and caller is None:
        digest = hash_key(key)
        row = gw.cache.get(("key", digest), lambda: gw.store.find_api_key(digest))
        caller = _caller(row, via_auth)
        if _needs_touch(gw, caller.name):
            gw.store.touch_api_key(caller.name)
    needed = (
        cfg.security.require_api_key
        or cfg.hosted.enabled
        or cfg.security.env_admin_keys
        or gw.cache.get("has_admin_key", gw.store.has_admin_key)
    )
    if needed and (caller is None or caller.role != "admin"):
        raise _auth_error(401 if caller is None else 403, "admin key required")
    if platform and caller is not None and caller.account is not None:
        raise _auth_error(403, "this action needs a platform admin key")
    return caller


def scope(caller: Caller | None) -> str | None:
    """The account a caller is limited to (None: sees everything)."""
    return caller.account if caller else None


# ---------- shared ----------


def _env_caller(gw: Gateway, key: str | None, via_auth: bool) -> Caller | None:
    """A bootstrap key from the environment, if this is one."""
    if not key:
        return None
    security = gw.config.security
    for role, keys in (("admin", security.env_admin_keys), ("app", security.env_app_keys)):
        if any(same(k, key) for k in keys):
            return Caller(name=f"env:{role}", role=role, via_authorization=via_auth)
    return None


def _caller(row: dict | None, via_auth: bool) -> Caller:
    """A key that is sent but unknown is always refused."""
    if row is None:
        raise _auth_error(401, "invalid or revoked Distiller API key")
    return Caller(
        name=row["name"], role=row["role"], via_authorization=via_auth, account=row.get("account")
    )


def _needs_touch(gw: Gateway, name: str) -> bool:
    """Record that a key was used at most once a minute."""
    now = time.time()
    if now - gw.last_touch.get(name, 0) <= 60:
        return False
    gw.last_touch[name] = now
    return True
