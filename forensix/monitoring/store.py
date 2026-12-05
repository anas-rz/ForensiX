"""A durable record of every prediction, for drift tests, labelling and retraining.

One SQLite file (WAL mode, safe for one writer process with many threads). Per prediction it keeps
the model and version, the media's SHA-256 (never the media itself, unless the monitor is told to keep
novel media for labelling), the score and label, the per-input novelty p-value, the statistical media
features and, optionally, the detector's embedding (float16, ~1-2 KB). Ground truth arrives later from
analysts, chargebacks or takedowns through :meth:`PredictionStore.set_truth`.

It also keeps the drift reports and lifecycle runs, so the history of how the data and the model
changed is in one place: :meth:`timeline` gives the per-week view.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    model TEXT NOT NULL,
    version TEXT,
    sha256 TEXT,
    modality TEXT,
    score REAL,
    label TEXT,
    threshold REAL,
    verdict TEXT,
    p_value REAL,
    ood INTEGER,
    features TEXT,
    embedding BLOB,
    media_uri TEXT,
    source TEXT,
    truth TEXT,
    truth_source TEXT,
    truth_ts REAL
);
CREATE INDEX IF NOT EXISTS predictions_model_ts ON predictions (model, ts);
CREATE INDEX IF NOT EXISTS predictions_sha ON predictions (sha256);
CREATE TABLE IF NOT EXISTS drift_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, model TEXT NOT NULL, version TEXT,
    window_start REAL, window_end REAL, n INTEGER, severity TEXT, report TEXT
);
CREATE TABLE IF NOT EXISTS lifecycle_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, model TEXT NOT NULL, from_version TEXT, to_version TEXT,
    action TEXT, promoted INTEGER, report TEXT
);
"""

DAY = 86400.0


def _blob(embedding) -> bytes | None:
    if embedding is None:
        return None
    return np.asarray(embedding, np.float16).ravel().tobytes()


class PredictionStore:
    def __init__(self, path: str | Path):
        """``path`` may contain ``{hostname}``: one file per server replica (SQLite wants one writer
        process per file); combine them with :func:`merge_stores`."""
        import socket

        self.path = Path(str(path).replace("{hostname}", socket.gethostname()))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
            self._db.commit()

    def close(self):
        with self._lock:
            self._db.close()

    # -- writing ----------------------------------------------------------------------------------

    def record(self, model: str, score: float | None, *, version: str | None = None, sha256: str | None = None,
               modality: str | None = None, label: str | None = None, threshold: float | None = None,
               verdict: str | None = None, p_value: float | None = None, ood: bool | None = None,
               features: dict | None = None, embedding=None, media_uri: str | None = None,
               source: str | None = None, ts: float | None = None) -> int:
        row = (ts or time.time(), model, version, sha256, modality,
               None if score is None or not np.isfinite(score) else float(score), label, threshold, verdict,
               p_value, None if ood is None else int(ood),
               json.dumps({k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in features.items()})
               if features else None, _blob(embedding), media_uri, source)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO predictions (ts, model, version, sha256, modality, score, label, threshold, verdict,"
                " p_value, ood, features, embedding, media_uri, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
            self._db.commit()
            return int(cur.lastrowid)

    def set_truth(self, label: str, *, sha256: str | None = None, id: int | None = None,
                  source: str = "analyst") -> int:
        """Attach ground truth (``real`` / ``fake``) to every prediction of a file (by SHA-256) or to one row."""
        if label not in ("real", "fake"):
            raise ValueError("label must be 'real' or 'fake'")
        if (sha256 is None) == (id is None):
            raise ValueError("give sha256 or id")
        where, arg = ("sha256 = ?", sha256) if sha256 else ("id = ?", id)
        with self._lock:
            cur = self._db.execute(f"UPDATE predictions SET truth = ?, truth_source = ?, truth_ts = ? WHERE {where}",
                                   (label, source, time.time(), arg))
            self._db.commit()
            return cur.rowcount

    def save_drift(self, model: str, report: dict, version: str | None = None,
                   window: tuple[float, float] | None = None) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO drift_reports (ts, model, version, window_start, window_end, n, severity, report)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), model, version, *(window or (None, None)), report.get("n_window"),
                 report.get("severity"), json.dumps(report, default=float)))
            self._db.commit()
            return int(cur.lastrowid)

    def save_run(self, model: str, report: dict) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO lifecycle_runs (ts, model, from_version, to_version, action, promoted, report)"
                " VALUES (?,?,?,?,?,?,?)",
                (time.time(), model, report.get("from_version"), report.get("to_version"), report.get("action"),
                 int(bool(report.get("promoted"))), json.dumps(report, default=str)))
            self._db.commit()
            return int(cur.lastrowid)

    def purge(self, older_than_days: float) -> int:
        """Delete predictions older than ``older_than_days`` (drift reports and runs are kept)."""
        with self._lock:
            cur = self._db.execute("DELETE FROM predictions WHERE ts < ?", (time.time() - older_than_days * DAY,))
            self._db.commit()
            return cur.rowcount

    # -- reading ----------------------------------------------------------------------------------

    def _query(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def rows(self, model: str, since: float | None = None, until: float | None = None,
             version: str | None = None, labelled_only: bool = False, limit: int | None = None) -> list[dict]:
        sql, args = "SELECT * FROM predictions WHERE model = ?", [model]
        if since is not None:
            sql += " AND ts >= ?"; args.append(since)
        if until is not None:
            sql += " AND ts < ?"; args.append(until)
        if version is not None:
            sql += " AND version = ?"; args.append(version)
        if labelled_only:
            sql += " AND truth IS NOT NULL"
        sql += " ORDER BY ts"
        if limit:
            sql += f" LIMIT {int(limit)}"
        out = []
        for r in self._query(sql, args):
            d = dict(r)
            d["features"] = json.loads(d["features"]) if d["features"] else {}
            emb = d.pop("embedding")
            d["embedding"] = np.frombuffer(emb, np.float16).astype(np.float32) if emb else None
            out.append(d)
        return out

    def count(self, model: str, version: str | None = None) -> int:
        sql, args = "SELECT COUNT(*) FROM predictions WHERE model = ?", [model]
        if version is not None:
            sql += " AND version = ?"; args.append(version)
        return int(self._query(sql, args)[0][0])

    def window(self, model: str, feature_names: list[str], since: float | None = None,
               until: float | None = None, version: str | None = None) -> dict:
        """The arrays ``drift_report`` takes, for predictions in ``[since, until)``."""
        rows = self.rows(model, since, until, version)
        feats = np.array([[np.nan if r["features"].get(k) is None else r["features"][k] for k in feature_names]
                          for r in rows], np.float64).reshape(len(rows), len(feature_names))
        dims = {r["embedding"].size for r in rows if r["embedding"] is not None}
        emb = None
        if len(dims) == 1:
            d = dims.pop()
            emb = np.array([r["embedding"] if r["embedding"] is not None else np.full(d, np.nan) for r in rows])
        nan = float("nan")
        return {"features": feats, "embeddings": emb,
                "scores": np.array([nan if r["score"] is None else r["score"] for r in rows]),
                "p_values": np.array([nan if r["p_value"] is None else r["p_value"] for r in rows]),
                "truth": [r["truth"] for r in rows], "sha256": [r["sha256"] for r in rows],
                "media_uri": [r["media_uri"] for r in rows], "n": len(rows)}

    def labelling_queue(self, model: str, n: int = 50, since: float | None = None) -> list[dict]:
        """Unlabelled predictions most worth labelling: the most novel inputs first, then the ones the
        detector was least sure about (score nearest its threshold). One row per file."""
        rows = [r for r in self.rows(model, since) if r["truth"] is None]
        seen, out = set(), []
        def priority(r):
            p = r["p_value"] if r["p_value"] is not None else 1.0
            t = r["threshold"] if r["threshold"] is not None else 0.5
            margin = abs((r["score"] if r["score"] is not None else t) - t)
            return (p, margin)
        for r in sorted(rows, key=priority):
            key = r["sha256"] or r["id"]
            if key in seen:
                continue
            seen.add(key)
            out.append({k: r[k] for k in ("id", "ts", "sha256", "score", "label", "p_value", "media_uri", "source")})
            if len(out) >= n:
                break
        return out

    def drift_history(self, model: str, limit: int = 100) -> list[dict]:
        rows = self._query("SELECT * FROM drift_reports WHERE model = ? ORDER BY ts DESC LIMIT ?", (model, limit))
        return [dict(r) | {"report": json.loads(r["report"])} for r in rows]

    def runs(self, model: str, limit: int = 100) -> list[dict]:
        rows = self._query("SELECT * FROM lifecycle_runs WHERE model = ? ORDER BY ts DESC LIMIT ?", (model, limit))
        return [dict(r) | {"report": json.loads(r["report"])} for r in rows]

    def models(self) -> list[str]:
        return [r[0] for r in self._query("SELECT DISTINCT model FROM predictions ORDER BY model")]

    def timeline(self, model: str, bucket_days: float = 7, since: float | None = None) -> list[dict]:
        """Per-bucket (default weekly) summary: volume, mean score, flag rate, novelty rate, labelled
        accuracy, the model versions serving, and the worst drift severity recorded in the bucket."""
        rows = self.rows(model, since)
        if not rows:
            return []
        start = rows[0]["ts"] if since is None else since
        width = bucket_days * DAY
        buckets: dict[int, list[dict]] = {}
        for r in rows:
            buckets.setdefault(int((r["ts"] - start) // width), []).append(r)
        drifts = self.drift_history(model, limit=10_000)
        order = {"stable": 0, "insufficient": 0, "warning": 1, "shift": 2}
        out = []
        for b in sorted(buckets):
            rs = buckets[b]
            lo, hi = start + b * width, start + (b + 1) * width
            scores = [r["score"] for r in rs if r["score"] is not None]
            flags = [r["label"] == "fake" for r in rs if r["label"] in ("real", "fake")]
            ps = [r["p_value"] for r in rs if r["p_value"] is not None]
            truth = [(r["truth"], r["label"]) for r in rs if r["truth"] and r["label"] in ("real", "fake")]
            sev = [d["severity"] for d in drifts if d["window_end"] and lo < d["window_end"] <= hi]
            out.append({
                "start": time.strftime("%Y-%m-%d", time.gmtime(lo)), "n": len(rs),
                "versions": sorted({r["version"] or "" for r in rs}),
                "mean_score": round(float(np.mean(scores)), 4) if scores else None,
                "flag_rate": round(float(np.mean(flags)), 4) if flags else None,
                "novelty_rate": round(float(np.mean(np.array(ps) < 0.05)), 4) if ps else None,
                "labelled": len(truth),
                "accuracy": round(float(np.mean([t == p for t, p in truth])), 4) if truth else None,
                "drift": max(sev, key=lambda s: order.get(s, 0)) if sev else None,
            })
        return out


def merge_stores(sources, dest: str | Path) -> int:
    """Copy the predictions, drift reports and lifecycle runs of several stores (e.g. one per server
    replica: ``monitor_db: "/data/monitor/{hostname}.db"``) into ``dest``, skipping rows already
    there. Returns the number of predictions added. Run it before the weekly drift check."""
    target = PredictionStore(dest)
    added = 0
    cols = ("ts, model, version, sha256, modality, score, label, threshold, verdict, p_value, ood, features, "
            "embedding, media_uri, source, truth, truth_source, truth_ts")
    with target._lock:
        db = target._db
        for src in sources:
            if Path(src).resolve() == target.path.resolve():
                continue
            db.execute("ATTACH DATABASE ? AS src", (str(src),))
            try:
                cur = db.execute(
                    f"INSERT INTO predictions ({cols}) SELECT {cols} FROM src.predictions s WHERE NOT EXISTS "
                    "(SELECT 1 FROM predictions p WHERE p.ts = s.ts AND p.model = s.model "
                    "AND p.sha256 IS s.sha256 AND p.source IS s.source)")
                added += cur.rowcount
                # labels set on a replica after an earlier merge
                db.execute("UPDATE predictions SET truth = (SELECT s.truth FROM src.predictions s WHERE s.ts = "
                           "predictions.ts AND s.model = predictions.model AND s.sha256 IS predictions.sha256 "
                           "AND s.truth IS NOT NULL LIMIT 1) WHERE truth IS NULL AND EXISTS (SELECT 1 FROM "
                           "src.predictions s WHERE s.ts = predictions.ts AND s.model = predictions.model AND "
                           "s.sha256 IS predictions.sha256 AND s.truth IS NOT NULL)")
                for table, key in (("drift_reports", "ts, model, version, window_start, window_end, n, severity, report"),
                                   ("lifecycle_runs", "ts, model, from_version, to_version, action, promoted, report")):
                    db.execute(f"INSERT INTO {table} ({key}) SELECT {key} FROM src.{table} s WHERE NOT EXISTS "
                               f"(SELECT 1 FROM {table} t WHERE t.ts = s.ts AND t.model = s.model)")
                db.commit()
            finally:
                db.execute("DETACH DATABASE src")
    target.close()
    return added
