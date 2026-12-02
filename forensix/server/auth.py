"""Scoped RBAC / multi-key authentication for ForensiX server.

Supports both legacy single keys (``api_key``, ``admin_key``) and structured
multi-key records in ``ServerConfig.api_keys``:

    {
        "secret-kyc-key": {"id": "svc-kyc", "scopes": ["detect", "read"], "tenant": "acme"},
        "secret-ops-key": {"id": "ops-admin", "scopes": ["admin"]}
    }

Scopes:
  - ``detect``    : run detections (sync, batch, URL, async) and poll own async detection jobs
  - ``read``      : read models, stats, telemetry, datasets, calibrations, fairness, identities
  - ``enroll``    : enroll or remove identities
  - ``calibrate`` : upload/delete datasets, run calibrations, drift checks, fairness, cancel jobs
  - ``admin``     : all scopes plus model load/unload and protected /metrics
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import HTTPException, Request

ALL_SCOPES = frozenset({"detect", "read", "enroll", "calibrate", "admin"})


@dataclass(frozen=True)
class Actor:
    id: str
    scopes: frozenset[str]
    tenant: str | None = None
    legacy: bool = False

    def has_scope(self, scope: str) -> bool:
        return "admin" in self.scopes or scope in self.scopes


ANONYMOUS = Actor(id="anonymous", scopes=ALL_SCOPES)


class Authenticator:
    def __init__(self, api_key: str | None = None, admin_key: str | None = None,
                 api_keys: dict[str, dict] | None = None):
        self._records: list[tuple[bytes, Actor]] = []
        if api_keys:
            for secret_val, meta in api_keys.items():
                if not secret_val:
                    continue
                actor_id = str(meta.get("id") or "key")
                scopes = frozenset(meta.get("scopes") or ("detect", "read"))
                tenant = meta.get("tenant")
                self._records.append((secret_val.encode("utf-8"), Actor(actor_id, scopes, tenant)))
        if admin_key:
            self._records.append((admin_key.encode("utf-8"), Actor("admin", ALL_SCOPES, legacy=True)))
        if api_key:
            # Backward compatibility: when admin_key is not set, api_key also acts as admin
            scopes = frozenset({"detect", "read"}) if admin_key else ALL_SCOPES
            self._records.append((api_key.encode("utf-8"), Actor("default", scopes, legacy=True)))
        self.enabled = bool(self._records)

    def authenticate(self, request: Request) -> Actor:
        if not self.enabled:
            return ANONYMOUS
        given = request.headers.get("x-api-key") or ""
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            given = auth[7:]
        given_bytes = given.encode("utf-8")
        matched: Actor | None = None
        # Constant-time scan over all keys to avoid timing leaks on key position
        for expected, actor in self._records:
            if secrets.compare_digest(given_bytes, expected) and matched is None:
                matched = actor
        if matched is None:
            raise HTTPException(401, "Missing or wrong API key")
        return matched

    def require(self, request: Request, scope: str) -> Actor:
        actor = self.authenticate(request)
        if not actor.has_scope(scope):
            code = 401 if actor.legacy else 403
            raise HTTPException(code, f"API key {actor.id!r} lacks required scope {scope!r}")
        return actor
