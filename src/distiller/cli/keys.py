"""Gateway API keys and the log encryption key."""

import json
from pathlib import Path

import typer

from distiller.cli.common import (
    CONFIG,
    keys_app,
)

# ---------- keys ----------


@keys_app.command("create")
def keys_create(
    name: str = typer.Argument(..., help="A label, e.g. the app that will use the key"),
    role: str = typer.Option(
        "app", help="app (call /v1) or admin (also /admin, /stats, /dashboard)"
    ),
    account: str = typer.Option(None, help="Hosted tier: attach the key to this account"),
    config: Path = CONFIG,
) -> None:
    """Create a gateway API key. It is printed once; only its hash is stored."""
    from distiller.gateway.config import GatewayConfig
    from distiller.security.keys import ROLES, generate_key, hash_key

    if role not in ROLES:
        raise typer.BadParameter(f"role must be one of {ROLES}")
    key = generate_key()
    try:
        GatewayConfig.load(config).open_store().add_api_key(name, hash_key(key), role, account)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    print(key)
    print(f"Saved {role} key {name!r}. Store it now: it cannot be shown again.", flush=True)


@keys_app.command("list")
def keys_list(config: Path = CONFIG) -> None:
    """List keys (names, roles, last use); never the keys themselves."""
    from distiller.gateway.config import GatewayConfig

    rows = GatewayConfig.load(config).open_store().list_api_keys()
    print(json.dumps(rows, indent=2))


@keys_app.command("revoke")
def keys_revoke(name: str = typer.Argument(...), config: Path = CONFIG) -> None:
    """Revoke a key by name (takes effect on the next request)."""
    from distiller.gateway.config import GatewayConfig

    if not GatewayConfig.load(config).open_store().revoke_api_key(name):
        raise typer.BadParameter(f"no active key named {name!r}")
    print(f"Revoked {name}")


@keys_app.command("encryption-key")
def keys_encryption_key() -> None:
    """Print a new key for security.encrypt_logs (put it in DISTILLER_ENCRYPTION_KEY)."""
    from distiller.security.crypto import FieldCipher

    print(FieldCipher.generate_key())


@keys_app.command("rotate-encryption")
def keys_rotate_encryption(config: Path = CONFIG) -> None:
    """Re-encrypt stored logs with the first key in DISTILLER_ENCRYPTION_KEY.

    To rotate: put the new key first and the old one after it (comma-separated), run this,
    then remove the old key.
    """
    from distiller.gateway.config import GatewayConfig

    n = GatewayConfig.load(config).open_store().rotate_encryption()
    print(f"Re-encrypted {n} rows")
