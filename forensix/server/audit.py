"""Structured JSONL audit logging for ForensiX server actions.

Records who performed what action on which resource (with request_id, actor id,
tenant, media sha256, and outcome) without ever logging raw secrets or media bytes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

log = logging.getLogger("forensix.audit")


class AuditLogger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        action: str,
        actor: str,
        request_id: str | None = None,
        tenant: str | None = None,
        resource: str | None = None,
        status: str = "ok",
        **extra,
    ) -> dict:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": request_id,
            "actor": actor,
            "tenant": tenant,
            "action": action,
            "resource": resource,
            "status": status,
            **{k: v for k, v in extra.items() if v is not None},
        }
        line = json.dumps(entry, default=str)
        log.info(line)
        if self.path is not None:
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return entry
