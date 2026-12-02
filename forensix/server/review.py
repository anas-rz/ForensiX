"""SQLite-backed Human-in-the-Loop (HITL) analyst review queue & active-learning export.

Routes uncertain, conflicting, or out-of-distribution detections to human analysts,
records ground-truth resolutions, and exports resolved labels as a calibration-ready
ForensiX manifest for incremental recalibration or LoRA fine-tuning.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ReviewQueue:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    tenant TEXT,
                    filename TEXT,
                    sha256 TEXT,
                    media_kind TEXT,
                    policy TEXT,
                    verdict TEXT,
                    action TEXT,
                    risk_score REAL,
                    results_json TEXT NOT NULL,
                    verdict_json TEXT,
                    resolved_label TEXT,
                    reviewer TEXT,
                    notes TEXT
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_tenant ON reviews(tenant);")
            self._conn.commit()

    def enqueue(
        self,
        *,
        filename: str | None,
        sha256: str | None,
        media_kind: str | None,
        results: dict[str, Any],
        verdict: dict[str, Any] | None = None,
        tenant: str | None = None,
    ) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:16]
        created = _now()
        v = verdict or {}
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reviews
                  (id, status, created_at, tenant, filename, sha256, media_kind,
                   policy, verdict, action, risk_score, results_json, verdict_json)
                VALUES (?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    created,
                    tenant,
                    filename,
                    sha256,
                    media_kind,
                    v.get("policy"),
                    v.get("verdict"),
                    v.get("action"),
                    v.get("risk_score"),
                    json.dumps(results, default=str),
                    json.dumps(verdict, default=str) if verdict is not None else None,
                ),
            )
            self._conn.commit()
        return self.get(rid)  # type: ignore[return-value]

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "resolved_at": row["resolved_at"],
            "tenant": row["tenant"],
            "filename": row["filename"],
            "sha256": row["sha256"],
            "media_kind": row["media_kind"],
            "policy": row["policy"],
            "verdict": row["verdict"],
            "action": row["action"],
            "risk_score": row["risk_score"],
            "results": json.loads(row["results_json"]),
            "verdict_details": json.loads(row["verdict_json"]) if row["verdict_json"] else None,
            "resolved_label": row["resolved_label"],
            "reviewer": row["reviewer"],
            "notes": row["notes"],
        }

    def get(self, review_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list(self, *, status: str | None = None, tenant: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if tenant is not None:
            clauses.append("tenant = ?")
            params.append(tenant)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(1000, int(limit))))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM reviews{where} ORDER BY created_at DESC LIMIT ?", params
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def resolve(self, review_id: str, *, label: str, reviewer: str, notes: str | None = None) -> dict[str, Any] | None:
        norm = label.strip().lower()
        if norm not in ("real", "fake"):
            raise ValueError("Resolved label must be 'real' or 'fake'")
        resolved_at = _now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE reviews SET status = 'resolved', resolved_at = ?, resolved_label = ?, reviewer = ?, notes = ? "
                "WHERE id = ?",
                (resolved_at, norm, reviewer, notes, review_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(review_id)

    def export_manifest_csv(self, *, tenant: str | None = None) -> str:
        """Export resolved reviews as a ForensiX-compatible CSV manifest for recalibration."""
        items = self.list(status="resolved", tenant=tenant, limit=1000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["file", "label", "group", "sha256", "reviewer", "resolved_at"])
        for it in items:
            writer.writerow([
                it.get("filename") or it["id"],
                it["resolved_label"],
                it.get("sha256") or it["id"],
                it.get("sha256") or "",
                it.get("reviewer") or "",
                it.get("resolved_at") or "",
            ])
        return buf.getvalue()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
