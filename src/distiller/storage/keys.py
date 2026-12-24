"""Gateway API keys (only hashes are stored)."""

import time
from typing import Any


class KeysMixin:
    def add_api_key(self, name: str, key_hash: str, role: str, account: str | None = None) -> None:
        if account is not None and self.get_account(account) is None:
            raise ValueError(f"no account named {account!r}")
        self._run(
            "INSERT INTO api_keys (name, key_hash, role, created_ts, account) VALUES (?, ?, ?, ?, ?)",
            (name, key_hash, role, time.time(), account),
        )
        self.version = object()

    def find_api_key(self, key_hash: str) -> dict[str, Any] | None:
        return self._run(
            "SELECT * FROM api_keys WHERE key_hash = ? AND revoked_ts IS NULL",
            (key_hash,),
            fetch="one",
        )

    def touch_api_key(self, name: str) -> None:
        self._run("UPDATE api_keys SET last_used_ts = ? WHERE name = ?", (time.time(), name))

    def revoke_api_key(self, name: str) -> bool:
        changed = self._run(
            "UPDATE api_keys SET revoked_ts = ? WHERE name = ? AND revoked_ts IS NULL",
            (time.time(), name),
            fetch="rowcount",
        )
        self.version = object()
        return bool(changed)

    def list_api_keys(self) -> list[dict[str, Any]]:
        return self._run(
            "SELECT name, role, account, created_ts, revoked_ts, last_used_ts FROM api_keys "
            "ORDER BY id",
            fetch="all",
        )

    def has_admin_key(self) -> bool:
        return bool(
            self._run(
                "SELECT 1 AS x FROM api_keys WHERE role = 'admin' AND revoked_ts IS NULL LIMIT 1",
                fetch="one",
            )
        )
