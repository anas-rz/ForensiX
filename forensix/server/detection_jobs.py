"""Asynchronous detection job queue with optional signed webhook delivery."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from forensix.server.calibration import _write_text_atomic
from forensix.server.ingest import deliver_webhook
from forensix.server.tracing import start_span

log = logging.getLogger("forensix.server.detect_jobs")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class DetectionJobs:
    """Bounded thread pool for async detection jobs (URL or uploaded file) with webhook delivery."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        max_history: int = 1000,
        persist_dir: Path | None = None,
        allow_private_urls: bool = False,
        default_webhook_secret: str | None = None,
    ):
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="detect-job")
        self._lock = threading.Lock()
        self._jobs: "OrderedDict[str, dict]" = OrderedDict()
        self._max_history = max(10, max_history)
        self._persist_dir = persist_dir
        self._allow_private_urls = allow_private_urls
        self._default_webhook_secret = default_webhook_secret
        if self._persist_dir is not None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_persisted()

    def _persist(self, job: dict) -> None:
        if self._persist_dir is None:
            return
        _write_text_atomic(self._persist_dir / f"{job['id']}.json", json.dumps(job, indent=1, default=str))

    def _load_persisted(self) -> None:
        if self._persist_dir is None or not self._persist_dir.is_dir():
            return
        items = []
        for p in sorted(self._persist_dir.glob("*.json")):
            try:
                j = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(j, dict) and "id" in j:
                if j.get("status") in ("queued", "running"):
                    j.update(status="interrupted", finished=_now(), error="Interrupted by server restart")
                    self._persist(j)
                items.append(j)
        items.sort(key=lambda j: j.get("created") or "")
        for j in items[-self._max_history :]:
            self._jobs[j["id"]] = j

    def submit(
        self,
        runner: Callable[[], dict],
        *,
        source: str,
        actor: str = "anonymous",
        tenant: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        cleanup_dir: Path | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex[:16]
        job = {
            "id": job_id,
            "status": "queued",
            "created": _now(),
            "source": source,
            "actor": actor,
            "tenant": tenant,
            "result": None,
            "error": None,
            "webhook": {"url": webhook_url, "status": "pending"} if webhook_url else None,
        }
        with self._lock:
            self._jobs[job_id] = job
            while len(self._jobs) > self._max_history:
                self._jobs.popitem(last=False)
            self._persist(job)

        secret = webhook_secret or self._default_webhook_secret

        def _work():
            with self._lock:
                job.update(status="running", started=_now())
                self._persist(job)
            try:
                with start_span("forensix.detect_job", {"job_id": job_id, "actor": actor}):
                    result = runner()
                with self._lock:
                    job.update(status="done", finished=_now(), result=result)
                    self._persist(job)
            except Exception as e:
                log.warning("async detection job %s failed: %s", job_id, e)
                with self._lock:
                    job.update(status="failed", finished=_now(), error=f"{type(e).__name__}: {e}")
                    self._persist(job)
            finally:
                if cleanup_dir is not None:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)

            if webhook_url:
                payload = {
                    "event": "detection.completed" if job["status"] == "done" else "detection.failed",
                    "job_id": job_id,
                    "status": job["status"],
                    "result": job["result"],
                    "error": job["error"],
                }
                with start_span("forensix.webhook", {"job_id": job_id}):
                    delivery = deliver_webhook(
                        webhook_url,
                        payload,
                        secret=secret,
                        delivery_id=job_id,
                        allow_private=self._allow_private_urls,
                    )
                with self._lock:
                    job["webhook"] = {"url": webhook_url, **delivery}
                    self._persist(job)

        self._pool.submit(_work)
        return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return dict(job)
        if self._persist_dir and job_id.isalnum() and (p := self._persist_dir / f"{job_id}.json").exists():
            return json.loads(p.read_text())
        return None

    def all(self, tenant: str | None = None) -> list[dict]:
        with self._lock:
            jobs = [dict(j) for j in self._jobs.values() if tenant is None or j.get("tenant") == tenant]
        return sorted(jobs, key=lambda j: j.get("created") or "", reverse=True)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
