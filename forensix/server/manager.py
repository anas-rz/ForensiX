"""Loaded models: kept in memory, warmed up, shared safely between requests."""

import hashlib
import json
import logging
import math
import queue
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import forensix
from forensix.calibration import Calibration, CalibratedDetector
from forensix.server.calibration import CalibrationStore
from forensix.server.config import ServerConfig
from forensix.types import Prediction

log = logging.getLogger("forensix.server")

# families whose detectors batch on the device; requests to them are batched dynamically
BATCHED_FAMILIES = {"image", "audio"}
# models that only work after training, so they need a checkpoint in ServerConfig.weights
NEEDS_WEIGHTS = {"avcons", "avid", "id-motion", "person-detector"}
# Prometheus latency histogram upper bounds (seconds)
LATENCY_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0
)


@dataclass
class Entry:
    name: str
    family: str
    detector: object
    lock: threading.Lock = field(default_factory=threading.Lock)
    stats_lock: threading.Lock = field(default_factory=threading.Lock)
    batcher: "Batcher | None" = None
    load_seconds: float = 0.0
    loaded_at: float = field(default_factory=time.time)
    gallery_version: int = 0
    gallery_mtime: float | None = None
    calls: int = 0
    errors: int = 0
    cache_hits: int = 0
    busy_seconds: float = 0.0
    batches: int = 0
    batched_items: int = 0
    hist_counts: list[int] = field(default_factory=lambda: [0] * (len(LATENCY_BUCKETS) + 1))
    hist_sum: float = 0.0
    hist_total: int = 0
    hub_version: str | None = None   # the model_hub version serving, if any
    tap: object = None               # monitoring: captures the detector's embedding while it scores

    def observe_latency(self, seconds: float) -> None:
        """Record one inference latency observation into Prometheus histogram buckets (caller holds stats_lock)."""
        self.hist_sum += seconds
        self.hist_total += 1
        for i, bound in enumerate(LATENCY_BUCKETS):
            if seconds <= bound:
                self.hist_counts[i] += 1
                return
        self.hist_counts[-1] += 1


def _prediction_to_json(pred: Prediction) -> str:
    """Serialize a Prediction to JSON for cross-replica caching (Redis/Valkey)."""
    def _clean(x):
        if isinstance(x, dict):
            return {str(k): _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return _clean(x.tolist())
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, (str, int, float, bool)) or x is None:
            return x
        return str(x)

    return json.dumps({
        "model": pred.model,
        "fake_prob": _clean(pred.fake_prob),
        "threshold": _clean(pred.threshold),
        "segment_fake_probs": _clean(pred.segment_fake_probs),
        "score_type": pred.score_type,
        "details": _clean(pred.details),
    })


def _prediction_from_json(raw: bytes | str) -> Prediction:
    d = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    return Prediction(
        model=d["model"],
        fake_prob=float(d["fake_prob"]) if d["fake_prob"] is not None else float("nan"),
        threshold=float(d["threshold"]) if d["threshold"] is not None else None,
        segment_fake_probs=tuple(float(x) for x in (d.get("segment_fake_probs") or ())),
        score_type=d.get("score_type", "probability"),
        details=d.get("details") or {},
    )


class _RedisResultCache:
    """Best-effort shared result cache backed by Redis/Valkey; falls back silently on errors."""

    def __init__(self, client, ttl_s: int = 3600, prefix: str = "forensix:pred:v1:"):
        self._client = client
        self._ttl_s = max(1, int(ttl_s))
        self._prefix = prefix

    @classmethod
    def from_url(cls, url: str, ttl_s: int = 3600) -> "_RedisResultCache | None":
        try:
            import redis
        except ImportError:
            log.warning("redis_url is set, but the 'redis' package is not installed; using in-memory cache only")
            return None
        try:
            client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
            return cls(client, ttl_s=ttl_s)
        except Exception as e:
            log.warning("could not initialize Redis cache (%s); using in-memory cache only", e)
            return None

    def _rkey(self, key: tuple) -> str:
        digest = hashlib.sha256(json.dumps(key, default=str).encode("utf-8")).hexdigest()
        return f"{self._prefix}{digest}"

    def get(self, key: tuple) -> Prediction | None:
        try:
            raw = self._client.get(self._rkey(key))
            return _prediction_from_json(raw) if raw is not None else None
        except Exception as e:
            log.debug("Redis cache get failed: %s", e)
            return None

    def put(self, key: tuple, pred: Prediction) -> None:
        try:
            self._client.setex(self._rkey(key), self._ttl_s, _prediction_to_json(pred))
        except Exception as e:
            log.debug("Redis cache set failed: %s", e)


class Batcher:
    """Collects concurrent requests for one image or audio model into batches.

    A request waits at most ``wait_ms`` for others to join its batch, so a lone
    request is barely delayed while bursts share one forward pass."""

    def __init__(self, entry: Entry, max_batch: int, wait_ms: float):
        self.entry, self.max_batch, self.wait_s = entry, max_batch, wait_ms / 1000
        self.queue: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name=f"batcher-{entry.name}", daemon=True)
        self.thread.start()

    def submit(self, item) -> Future:
        future: Future = Future()
        self.queue.put((item, future))
        return future

    def stop(self) -> None:
        self.queue.put(None)

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                return
            batch = [item]
            deadline = time.monotonic() + self.wait_s
            while len(batch) < self.max_batch:
                try:
                    nxt = self.queue.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if nxt is None:
                    self.queue.put(None)  # stop after this batch
                    break
                batch.append(nxt)
            self._score(batch)

    def _score(self, batch) -> None:
        items = [p for p, _ in batch]
        with self.entry.stats_lock:
            self.entry.batches += 1
            self.entry.batched_items += len(batch)
        kwargs = {"batch_size": self.max_batch}
        if self.entry.family == "audio":
            kwargs["sample_rate"] = 16000
        with self.entry.lock:
            tap = self.entry.tap
            if tap is not None:
                tap.take()
            try:
                preds = self.entry.detector.predict_batch(items, **kwargs)
            except Exception:
                preds = None  # one bad file fails the whole batch: score one by one
            if preds is not None:
                _attach_embeddings(preds, tap.take() if tap is not None else None)
                for (_, future), pred in zip(batch, preds):
                    future.set_result(pred)
                return
            for item, future in batch:
                try:
                    if tap is not None:
                        tap.take()
                    if self.entry.family == "audio" and isinstance(item, np.ndarray):
                        pred = self.entry.detector.predict(item, sample_rate=16000)
                    else:
                        pred = self.entry.detector.predict(item)
                    _attach_embeddings([pred], tap.take() if tap is not None else None)
                    future.set_result(pred)
                except Exception as e:
                    future.set_exception(e)


def _attach_embeddings(preds: list[Prediction], rows) -> None:
    """Give each prediction the mean of its rows of tapped embeddings (``details["_embedding"]``; the
    manager moves it to the monitor). Audio clips own one row per window. Skipped if rows don't map."""
    if rows is None:
        return
    per_item = [max(1, len(p.segment_fake_probs)) for p in preds]
    if len(preds) == 1:
        per_item = [len(rows)]
    if len(rows) != sum(per_item):
        return
    i = 0
    for p, k in zip(preds, per_item):
        p.details["_embedding"] = rows[i : i + k].mean(axis=0)
        i += k


class ModelManager:
    def __init__(self, config: ServerConfig, redis_client=None):
        self.config = config
        self._entries: "OrderedDict[str, Entry]" = OrderedDict()
        self._lock = threading.Lock()
        self._loading: dict[str, threading.Lock] = {}
        self._results: "OrderedDict[tuple, Prediction]" = OrderedDict()
        self._results_lock = threading.Lock()
        if redis_client is not None:
            self._redis_cache: _RedisResultCache | None = _RedisResultCache(redis_client, config.result_cache_ttl_s)
        elif config.redis_url:
            self._redis_cache = _RedisResultCache.from_url(config.redis_url, config.result_cache_ttl_s)
        else:
            self._redis_cache = None
        # detectors stay uncalibrated; calibrations apply to their predictions, so a new
        # table takes effect without reloading the model and calibration data is scored raw
        self.store = CalibrationStore(config.calibration_dir)
        self._static = {name: Calibration.load(path) for name, path in config.calibrations.items()}
        self.hub = None
        if config.model_hub:
            from forensix.modelhub import ModelHub

            self.hub = ModelHub(config.model_hub)
        self.monitor = None
        self._embeddings: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        if config.monitor_db:
            from forensix.monitoring import Monitor

            refs = dict(config.monitor_references)
            if config.monitor_reference_dir and Path(config.monitor_reference_dir).is_dir():
                for f in Path(config.monitor_reference_dir).glob("*.npz"):
                    refs.setdefault(f.stem, str(f))
            self.monitor = Monitor(store=config.monitor_db, references=refs,
                                   store_embeddings=config.monitor_embeddings,
                                   keep_media_dir=config.monitor_keep_media_dir,
                                   bootstrap_n=config.monitor_bootstrap_n,
                                   bootstrap_dir=config.monitor_bootstrap_dir
                                   or self._default_bootstrap_dir(config.monitor_db))

    @staticmethod
    def _default_bootstrap_dir(db: str) -> str:
        import socket

        path = Path(str(db).replace("{hostname}", socket.gethostname()))
        return str(path.parent / "references" / path.stem)   # per store, so replicas don't overwrite

    def calibration(self, name: str) -> tuple[str, Calibration] | None:
        """``(version, table)`` in use for ``name``: the active fitted version, else the config's table."""
        if active := self.store.active(name):
            return f"v{active[0]}", active[1]
        if name in self._static:
            return "config", self._static[name]
        return None

    # -- loading -----------------------------------------------------------------

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._entries)

    def get(self, name: str) -> Entry:
        """The loaded model, loading it first if needed."""
        with self._lock:
            entry = self._entries.get(name)
            if entry is not None:
                self._entries.move_to_end(name)
                return entry
            load_lock = self._loading.setdefault(name, threading.Lock())
        with load_lock:  # one load per model, even with concurrent first requests
            with self._lock:
                if name in self._entries:
                    return self._entries[name]
            entry = self._load(name)
            with self._lock:
                self._entries[name] = entry
                evicted = []
                while len(self._entries) > max(1, self.config.max_loaded):
                    evicted.append(self._entries.popitem(last=False)[1])
            for old in evicted:
                self._release(old)
            return entry

    def fingerprint(self, name: str) -> str:
        """Identifies the model configuration whose raw scores a calibration is built on:
        registered weights (by hash) or your checkpoint (path, size, mtime), and load
        options; for a fusion, the table's content. Scores are only combined across
        calibration versions when this matches."""
        from forensix.server.calibration import fingerprint_of

        if name in self.config.fusions:
            return fingerprint_of({"fusion": hashlib.sha256(Path(self.config.fusions[name]).read_bytes()).hexdigest()})
        spec = forensix.get_spec(name)
        parts = {"model": name, "options": self.config.options.get(name, {}),
                 "weights": spec.weights.sha256 if spec.weights else None}
        if path := self.config.weights.get(name):
            st = Path(path).stat()
            parts["checkpoint"] = [str(Path(path).resolve()), st.st_size, st.st_mtime_ns]
        if path := self.config.probabilistic.get(name):
            parts["probabilistic"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        elif self.config.hub_probabilistic:
            parts["probabilistic"] = "hub"
        return fingerprint_of(parts)

    def family(self, name: str) -> str:
        """The model's family; ``"fusion"`` for the configured fusion tables."""
        return "fusion" if name in self.config.fusions else forensix.get_spec(name).family

    def _load(self, name: str) -> Entry:
        start = time.perf_counter()
        if name in self.config.fusions:
            detector = forensix.load_fusion(self.config.fusions[name], device=self.config.device)
        else:
            weights = self.config.weights.get(name)
            hub_files = {}
            if self.hub is not None and not weights:
                hub_files = self.hub.pull(name, self.config.hub_stage)   # {} when the model has no version
                weights = hub_files.get("weights")
                if "calibration" in hub_files and name not in self._static:
                    self._static[name] = Calibration.load(hub_files["calibration"])
                if "reference" in hub_files and self.monitor is not None and name not in self.monitor.references:
                    self.monitor.set_reference(name, hub_files["reference"])
            if name in NEEDS_WEIGHTS and not weights:
                raise LookupError(f"{name} has no pretrained weights; train it and set weights[{name!r}] "
                                  "in the server config")
            try:
                detector = forensix.load(name, device=self.config.device, weights_path=weights,
                                         **self.config.options.get(name, {}))
            except ImportError as e:  # an optional package (e.g. the provenance extra) isn't installed
                raise LookupError(str(e)) from e
            head = self.config.probabilistic.get(name) or (
                hub_files.get("probabilistic") if self.config.hub_probabilistic else None)
            if head:
                from forensix.probabilistic import load as load_head

                detector = load_head(head, detector=detector)   # refuses a head fitted on other weights
                self._static.pop(name, None)   # the head's probability is calibrated already
        family = self.family(name)
        if hasattr(detector, "precision"):
            detector.precision = self.config.precision
        entry = Entry(name, family, detector)
        if name not in self.config.fusions:
            entry.hub_version = hub_files.get("version")
        if self.monitor is not None and family in ("image", "audio", "video"):
            from forensix.monitoring.features import try_tap

            entry.tap = try_tap(detector)
        if family == "identity":
            gallery = self._gallery_path(name)
            if gallery and gallery.exists():
                detector.load_gallery(gallery)
                entry.gallery_mtime = gallery.stat().st_mtime
        if family in BATCHED_FAMILIES and self.config.max_batch > 1:
            entry.batcher = Batcher(entry, self.config.max_batch, self.config.batch_wait_ms)
        if self.config.warmup:
            self._warmup(entry)
        entry.load_seconds = round(time.perf_counter() - start, 2)
        log.info("loaded %s in %.1fs", name, entry.load_seconds)
        return entry

    def _warmup(self, entry: Entry) -> None:
        """One prediction on synthetic input, so one-time costs (CUDA kernels, lazy
        imports, cuDNN autotuning) are paid before the first real request."""
        rng = np.random.default_rng(0)
        try:
            if entry.family == "image":
                entry.detector.predict(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
            elif entry.family == "audio":
                entry.detector.predict((rng.standard_normal(32000) * 0.1).astype(np.float32), sample_rate=16000)
        except Exception as e:  # warm-up is best effort
            log.warning("warm-up of %s failed: %s", entry.name, e)

    def unload(self, name: str) -> bool:
        with self._lock:
            entry = self._entries.pop(name, None)
        if entry is None:
            return False
        self._release(entry)
        return True

    def _release(self, entry: Entry) -> None:
        # requests already holding the entry finish normally; the model is freed after them
        if entry.batcher:
            entry.batcher.stop()
        log.info("unloaded %s", entry.name)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- scoring -----------------------------------------------------------------

    def predict(self, name: str, path: Path, sha256: str, identity: str | None = None,
                raw: bool = False, media_ctx=None) -> tuple[Prediction, bool, str | None]:
        """``(prediction, from_cache, calibration_version)``; ``raw`` skips calibration.
        Blocking: call it from a worker thread."""
        pred, cached = self._predict_raw(name, path, sha256, identity, media_ctx=media_ctx)
        embedding = None
        with self._results_lock:
            embedding = self._embeddings.pop((sha256, name), None)
        cal = None if raw else self.calibration(name)
        out = pred if cal is None else CalibratedDetector(SimpleNamespace(name=name), cal[1]).calibrate(pred)
        if self.monitor is not None and not raw:   # raw: calibration jobs scoring datasets, not traffic
            out = self._observe(name, out, path, sha256, embedding)
        return out, cached, None if cal is None else cal[0]

    def _observe(self, name: str, pred: Prediction, path: Path, sha256: str, embedding) -> Prediction:
        try:
            entry = self._entries.get(name)
            summary = self.monitor.observe(name, pred, path, sha256=sha256, embedding=embedding,
                                           version=(entry.hub_version if entry else None) or "registered",
                                           source="server")
        except Exception as e:   # monitoring must never fail a prediction
            log.warning("monitoring %s failed: %r", name, e)
            return pred
        return replace(pred, details={**pred.details, "monitor": summary})

    def _predict_raw(self, name: str, path: Path, sha256: str, identity: str | None,
                     media_ctx=None) -> tuple[Prediction, bool]:
        entry = self.get(name)
        if entry.family == "identity":
            with entry.lock:
                self._sync_gallery(entry)  # before the cache key, which includes the gallery version
        key = (sha256, name, self.config.weights.get(name), identity, entry.gallery_version)
        cached = self._cache_get(key)
        if cached is not None:
            with entry.stats_lock:
                entry.cache_hits += 1
            return cached, True
        start = time.perf_counter()
        failed = False
        try:
            # Reuse request-scoped decoded image/audio arrays when available so multi-model requests decode once
            model_input = path
            if media_ctx is not None:
                if entry.family in {"image", "localization"} and media_ctx.info.kind == "image":
                    model_input = media_ctx.image_rgb()
                elif entry.family == "audio":
                    model_input = media_ctx.audio_16k()
            if entry.batcher is not None:
                pred = entry.batcher.submit(model_input).result()
            elif entry.family == "identity":
                if not identity:
                    raise ValueError(f"{name} needs an identity to check against")
                with entry.lock:
                    start = time.perf_counter()  # time the work, not the wait for the lock
                    pred = entry.detector.predict(path, identity=identity)
            elif entry.family == "audio" and isinstance(model_input, np.ndarray):
                with entry.lock:
                    start = time.perf_counter()
                    if entry.tap is not None:
                        entry.tap.take()
                    pred = entry.detector.predict(model_input, sample_rate=16000)
                    _attach_embeddings([pred], entry.tap.take() if entry.tap is not None else None)
            else:
                with entry.lock:
                    start = time.perf_counter()
                    if entry.tap is not None:
                        entry.tap.take()
                    pred = entry.detector.predict(model_input)
                    _attach_embeddings([pred], entry.tap.take() if entry.tap is not None else None)
        except Exception:
            failed = True
            raise
        finally:
            elapsed = time.perf_counter() - start
            with entry.stats_lock:
                entry.calls += 1
                entry.busy_seconds += elapsed
                entry.observe_latency(elapsed)
                if failed:
                    entry.errors += 1
        emb = pred.details.pop("_embedding", None)   # never cached or returned: handed to the monitor
        if emb is not None:
            with self._results_lock:
                self._embeddings[(sha256, name)] = emb
                while len(self._embeddings) > 1024:
                    self._embeddings.popitem(last=False)
        self._cache_put(key, pred)
        return pred, False

    def _cache_get(self, key) -> Prediction | None:
        if self.config.result_cache_size <= 0 and self._redis_cache is None:
            return None
        if self.config.result_cache_size > 0:
            with self._results_lock:
                pred = self._results.get(key)
                if pred is not None:
                    self._results.move_to_end(key)
                    return pred
        if self._redis_cache is not None:
            pred = self._redis_cache.get(key)
            if pred is not None:
                if self.config.result_cache_size > 0:
                    self._local_cache_put(key, pred)
                return pred
        return None

    def _local_cache_put(self, key, pred: Prediction) -> None:
        with self._results_lock:
            self._results[key] = pred
            while len(self._results) > self.config.result_cache_size:
                self._results.popitem(last=False)

    def _cache_put(self, key, pred: Prediction) -> None:
        if self.config.result_cache_size > 0:
            self._local_cache_put(key, pred)
        if self._redis_cache is not None:
            self._redis_cache.put(key, pred)

    # -- identity galleries ------------------------------------------------------

    def _gallery_path(self, name: str) -> Path | None:
        return Path(self.config.gallery_dir) / f"{name}.npz" if self.config.gallery_dir else None

    def enroll(self, name: str, identity: str, paths: list[Path]) -> dict:
        entry = self.get(name)
        if entry.family != "identity":
            raise ValueError(f"{name} is not an identity model")
        with entry.lock:
            result = entry.detector.enroll(identity, paths)
            entry.gallery_version += 1
            self._save_gallery(entry)
        return result

    def remove_identity(self, name: str, identity: str) -> bool:
        entry = self.get(name)
        with entry.lock:
            if identity not in entry.detector.gallery:
                return False
            entry.detector.gallery.remove(identity)
            entry.gallery_version += 1
            self._save_gallery(entry)
        return True

    def identities(self, name: str) -> list[str]:
        entry = self.get(name)
        with entry.lock:
            return entry.detector.gallery.names()

    def _save_gallery(self, entry: Entry) -> None:
        path = self._gallery_path(entry.name)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            entry.detector.save_gallery(path)
            entry.gallery_mtime = path.stat().st_mtime

    def _sync_gallery(self, entry: Entry) -> None:
        """Reload the gallery if another instance changed the shared file (call under entry.lock)."""
        path = self._gallery_path(entry.name)
        if path and path.exists() and path.stat().st_mtime != entry.gallery_mtime:
            entry.detector.load_gallery(path)
            entry.gallery_mtime = path.stat().st_mtime
            entry.gallery_version += 1

    # -- status ------------------------------------------------------------------

    def stats(self) -> dict:
        with self._lock:
            entries = list(self._entries.values())
        out = {}
        for e in entries:
            with e.stats_lock:
                out[e.name] = {
                    "family": e.family, "load_seconds": e.load_seconds, "calls": e.calls,
                    "errors": e.errors, "cache_hits": e.cache_hits,
                    "mean_seconds": round(e.busy_seconds / e.calls, 3) if e.calls else None,
                    "mean_batch_size": round(e.batched_items / e.batches, 2) if e.batches else None,
                    "busy_seconds": round(e.busy_seconds, 3), "batches": e.batches,
                    "batched_items": e.batched_items,
                    "hist_counts": list(e.hist_counts),
                    "hist_sum": e.hist_sum,
                    "hist_total": e.hist_total,
                }
        return out
