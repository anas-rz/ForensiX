"""HTTP API for ForensiX detectors (FastAPI).

Models stay loaded between requests, so after the first load (or a preload at
startup) a request pays only for inference. See docs/server.md.
"""

import asyncio
import json
import logging
import math
import secrets
import tempfile
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, Field

import forensix
from forensix.dossier import build_dossier, dossier_to_html, dossier_to_markdown
from forensix.policy import evaluate_policy, get_policy, list_policies
from forensix.provenance.soft_binding import SoftBindingStore
from forensix.server.audit import AuditLogger
from forensix.server.auth import Actor, Authenticator
from forensix.server.calibration import Jobs
from forensix.server.config import ServerConfig
from forensix.server.detection_jobs import DetectionJobs
from forensix.server.ingest import (
    ALLOWED_WEBHOOK_SCHEMES,
    IngestError,
    PayloadTooLargeError,
    SSRFBlockedError,
    fetch_url,
    validate_url,
)
from forensix.server.manager import LATENCY_BUCKETS, NEEDS_WEIGHTS, ModelManager
from forensix.server.media import MediaContext, MediaInfo, applicable, bound_video, probe, sha256_file
from forensix.server.review import ReviewQueue
from forensix.server.streaming import AudioStreamSession, VideoStreamSession
from forensix.server.telemetry import Telemetry
from forensix.server.tracing import start_span

log = logging.getLogger("forensix.server")

VERDICTS = {("fake",): "fake", ("real",): "real", ("real", "fake"): "uncertain", (): "out_of_distribution"}


def confidence(pred, calibration: str) -> dict:
    """The calibrated reading of a prediction (see docs/server.md#confidence)."""
    d = pred.details
    return {"fake_probability": to_jsonable(pred.fake_prob), "verdict": VERDICTS[tuple(d["prediction_set"])],
            "prediction_set": d["prediction_set"], "p_real": d["p_real"], "p_fake": d["p_fake"],
            "alpha": d["alpha"], "calibration": calibration}


class CalibrateRequest(BaseModel):
    mode: Literal["full", "incremental", "refit"] = Field(
        "full", description="full: from scratch on the datasets; incremental: the base version's items plus the "
        "datasets; refit: the base version's items with new settings, nothing scored")
    datasets: list[str] = Field(default_factory=list, description="Dataset ids from POST /v1/datasets")
    dataset: str | None = Field(None, description="One dataset id (same as datasets=[id])")
    models: list[str] = Field(min_length=1)
    base_version: int | None = Field(None, description="incremental/refit: version to build on "
                                     "(default: the active one, else the latest)")
    window: int | None = Field(None, ge=2, description="incremental: max items kept per class; all new items "
                               "stay and older ones are subsampled, so the calibration follows changing data")
    only_if_drift: bool = Field(False, description="incremental: refit only if the new data fails the drift "
                                "check against the base version")
    level: float = Field(0.01, gt=0, lt=1, description="Significance level of the drift tests (only_if_drift)")
    alpha: float | None = Field(None, gt=0, lt=1, description="Target false-alarm rate on real media "
                                "(default: the base version's, else 0.05)")
    folds: int = Field(5, ge=2, le=20)
    seed: int = 0
    activate: bool = Field(True, description="Use the new calibration for predictions right away")
    score_types: dict[str, Literal["raw", "probability"]] = Field(
        default_factory=dict, description='"raw" for models whose score is not a probability (auto-detected)')

    def dataset_ids(self) -> list[str]:
        return list(dict.fromkeys(self.datasets + ([self.dataset] if self.dataset else [])))


class CheckRequest(BaseModel):
    datasets: list[str] = Field(default_factory=list)
    dataset: str | None = None
    models: list[str] | None = Field(None, description="Default: every model with an active calibration")
    level: float = Field(0.01, gt=0, lt=1, description="Significance level of the drift tests")

    def dataset_ids(self) -> list[str]:
        return list(dict.fromkeys(self.datasets + ([self.dataset] if self.dataset else [])))


class FairnessRequest(BaseModel):
    datasets: list[str] = Field(default_factory=list, description="Datasets with demographic columns "
                                "(skin_tone, age, gender, attr_*); real media at least")
    dataset: str | None = None
    models: list[str] = Field(min_length=1)
    estimate_skin_tone: bool = Field(True, description="Estimate skin tone from photos (ITA thirds) when the "
                                     "dataset has no skin_tone column")
    min_group: int = Field(30, ge=5, description="Smallest group compared in disparity tests")
    attributes: list[str] | None = Field(None, description="Default: skin_tone, age, gender, race")

    def dataset_ids(self) -> list[str]:
        return list(dict.fromkeys(self.datasets + ([self.dataset] if self.dataset else [])))


class ActiveRequest(BaseModel):
    version: int | None = Field(description="Version to use for predictions; null for uncalibrated scores")


class DetectUrlRequest(BaseModel):
    url: str = Field(..., description="HTTP(S), s3://, or gs:// URL to score (SSRF-checked)")
    models: list[str] | None = Field(None, description="Model names; default: by media type")
    identity: str | None = Field(None, description="Enrolled identity, for identity models")
    policy: str | None = Field(None, description="Optional decision policy (default, kyc_strict, newsroom_verify, ...)")
    details: bool = Field(False, description="Include each model's evidence")
    segments: bool = Field(False, description="Include per-segment scores")


class DetectAsyncRequest(DetectUrlRequest):
    webhook_url: str | None = Field(None, description="Optional HTTPS/HTTP webhook notified on completion")
    webhook_secret: str | None = Field(None, description="Optional HMAC-SHA256 signing secret for this delivery")


class ReviewCreateRequest(BaseModel):
    filename: str | None = None
    sha256: str | None = None
    media_kind: str | None = None
    results: dict = Field(default_factory=dict)
    verdict: dict | None = None


class ReviewResolveRequest(BaseModel):
    label: Literal["real", "fake"]
    notes: str | None = None
    reviewer: str | None = None


def to_jsonable(x):
    """Numpy values, tuples and non-string keys made JSON-safe; NaN and inf become null."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def create_app(config: ServerConfig | None = None) -> FastAPI:
    config = config or ServerConfig.load()
    manager = ModelManager(config)
    jobs = Jobs(manager.store, manager, config)
    detect_jobs = DetectionJobs(
        max_workers=config.max_async_detect_workers,
        persist_dir=(Path(config.calibration_dir) / "detect_jobs") if config.calibration_dir else None,
        allow_private_urls=config.allow_private_urls,
        default_webhook_secret=config.webhook_secret,
    )
    reviews = ReviewQueue(manager.store.root / "reviews.db")
    soft_bindings = SoftBindingStore(manager.store.root / "soft_bindings.db")
    telemetry = Telemetry()
    authenticator = Authenticator(config.api_key, config.admin_key, config.api_keys)
    audit = AuditLogger(config.audit_log_path)
    state = {"ready": False, "started": time.time(), "inflight": 0}
    detect_sem: asyncio.Semaphore | None = (
        asyncio.Semaphore(config.max_concurrent_requests) if config.max_concurrent_requests > 0 else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for name in config.preload:
            log.info("preloading %s", name)
            await run_in_threadpool(manager.get, name)
        lazy = sorted({m for names in config.default_models.values() for m in names} - set(config.preload))
        if lazy:
            log.warning("default models not preloaded (loaded, and downloaded if needed, on first request): %s",
                        ", ".join(lazy))
        state["ready"] = True
        telemetry.start_sampler(lambda: {"models_loaded": len(manager.loaded())})
        yield
        telemetry.stop()
        detect_jobs.shutdown()
        reviews.close()
        soft_bindings.close()

    app = FastAPI(title="ForensiX", version=_version(), lifespan=lifespan,
                  description="ForensiX: detect deepfakes and AI-generated images, video and voices, verify provenance, "
                              "calibrate to your false-alarm budget and audit fairness.")
    app.state.manager = manager
    app.state.telemetry = telemetry
    app.state.config = config
    app.state.audit = audit
    app.state.detect_jobs = detect_jobs
    app.state.reviews = reviews
    app.state.soft_bindings = soft_bindings

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        with start_span("forensix.http", {"http.method": request.method, "http.path": request.url.path, "request.id": rid}):
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.cors_origins,
            allow_credentials="*" not in config.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def req_id(request: Request | None) -> str | None:
        return getattr(request.state, "request_id", None) if request is not None else None

    def user(request: Request) -> Actor:
        return authenticator.require(request, "read")

    def detector_actor(request: Request) -> Actor:
        return authenticator.require(request, "detect")

    def admin(request: Request) -> Actor:
        return authenticator.require(request, "admin")

    def enroll_writer(request: Request) -> Actor:
        if not config.admin_endpoints:
            raise HTTPException(409, "This instance serves predictions only; datasets, calibrations and "
                                     "identities are managed by the manager instance")
        return authenticator.require(request, "enroll")

    def shared_writer(request: Request) -> Actor:
        """Endpoints that change shared state: off on inference replicas (admin_endpoints=false)."""
        if not config.admin_endpoints:
            raise HTTPException(409, "This instance serves predictions only; datasets, calibrations and "
                                     "identities are managed by the manager instance")
        return authenticator.require(request, "calibrate")

    def model_or_404(name: str) -> str:
        """The model's family, or 404."""
        try:
            return manager.family(name)
        except KeyError:
            raise HTTPException(404, f"Unknown model {name!r}. See GET /v1/models") from None

    fusion_members: dict[str, list[tuple[str, str]]] = {}

    def members(name: str) -> list[tuple[str, str]]:
        """(model, family) of each member of a configured fusion table."""
        if name not in fusion_members:
            from forensix.fusion import Fusion

            fusion = Fusion.load(config.fusions[name])
            fusion_members[name] = [(m.model, forensix.get_spec(m.model).family) for m in fusion.members]
        return fusion_members[name]

    # -- service -----------------------------------------------------------------

    @app.get("/health", tags=["service"])
    async def health():
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready", tags=["service"])
    async def ready():
        """Readiness: preloaded models are in memory."""
        if not state["ready"]:
            raise HTTPException(503, "Loading models")
        return {"status": "ready", "loaded": manager.loaded()}

    @app.get("/v1/server", tags=["service"], dependencies=[Depends(user)])
    async def server_info():
        """Server settings that clients and the UI need (no secrets)."""
        return {"version": _version(), "device": config.device, "precision": config.precision,
                "max_loaded": config.max_loaded,
                "preload": config.preload, "default_models": config.default_models,
                "thresholds": config.thresholds, "fusions": sorted(config.fusions),
                "trained_weights": sorted(config.weights), "auth": authenticator.enabled,
                "admin_auth": authenticator.enabled,
                "calibration_persistent": bool(config.calibration_dir),
                "admin_endpoints": config.admin_endpoints,
                "gallery_persistent": bool(config.gallery_dir),
                "limits": {"max_upload_mb": config.max_upload_mb, "max_dataset_mb": config.max_dataset_mb,
                           "max_video_seconds": config.max_video_seconds,
                           "max_video_height": config.max_video_height,
                           "max_concurrent_requests": config.max_concurrent_requests,
                           "max_batch_files": config.max_batch_files,
                           "max_batch_mb": config.max_batch_mb,
                           "max_image_pixels": config.max_image_pixels},
                "ready": state["ready"], "uptime_s": round(time.time() - state["started"], 1)}

    benchmarks_cache: dict = {}

    @app.get("/v1/benchmarks", tags=["service"], dependencies=[Depends(user)])
    async def benchmarks(model: str | None = None):
        """Benchmark results found in ``benchmarks_dir``: one row per (result file, model)."""
        if "rows" not in benchmarks_cache:
            benchmarks_cache["rows"] = await run_in_threadpool(read_benchmarks, config.benchmarks_dir)
        rows = benchmarks_cache["rows"]
        return {"benchmarks": [r for r in rows if model is None or r["model"] == model]}

    @app.get("/v1/telemetry", tags=["service"], dependencies=[Depends(user)])
    async def get_telemetry(window: int = Query(3600, description="Seconds: 900, 3600, 21600 or 86400"),
                            model: str | None = None):
        """Recent predictions and resource use of this instance, bucketed for the dashboard."""
        if model is not None:
            model_or_404(model)
        return to_jsonable(await run_in_threadpool(telemetry.summary, window, model))

    leaderboard_cache: dict = {}

    def leaderboard_access(request: Request) -> None:
        if not config.public_leaderboard:
            authenticator.require(request, "read")

    @app.get("/v1/leaderboard", tags=["leaderboard"], dependencies=[Depends(leaderboard_access)])
    async def get_leaderboard():
        """Every model on commercially usable benchmarks: AUC with 95% CIs, EER, false-alarm and detection
        rates at a fixed threshold, speed. Computed from results/ when present, else the packaged snapshot."""
        if "board" not in leaderboard_cache:
            leaderboard_cache["board"] = await run_in_threadpool(load_leaderboard)
        return to_jsonable(leaderboard_cache["board"])

    @app.get("/v1/stats", tags=["service"], dependencies=[Depends(user)])
    async def stats():
        return {"uptime_s": round(time.time() - state["started"], 1), "device": config.device,
                "max_loaded": config.max_loaded, "models": manager.stats()}

    @app.get("/v1/policies", tags=["service"], dependencies=[Depends(user)])
    async def get_policies():
        """Built-in decision policies usable with the ``policy`` parameter on ``/v1/detect*``."""
        return {"default_policy": config.default_policy, "policies": list_policies()}

    # -- models ------------------------------------------------------------------

    def describe(name: str) -> dict:
        if name in config.fusions:
            return {"name": name, "family": "fusion", "members": [m for m, _ in members(name)],
                    "table": config.fusions[name], "loaded": name in manager.loaded(), "available": True,
                    "threshold_override": config.thresholds.get(name),
                    "default_for": [m for m, names in config.default_models.items() if name in names]}
        spec = forensix.get_spec(name)
        configured = name in config.weights
        return {"name": name, "family": spec.family, "license": spec.license, "paper": spec.paper,
                "description": spec.description, "loaded": name in manager.loaded(),
                "available": name not in NEEDS_WEIGHTS or configured,
                "threshold_override": config.thresholds.get(name),
                "default_for": [m for m, names in config.default_models.items() if name in names]}

    @app.get("/v1/models", tags=["models"], dependencies=[Depends(user)])
    async def list_models(family: str | None = None):
        names = forensix.list_models(family) if family != "fusion" else []
        if family in (None, "fusion"):
            names += sorted(config.fusions)
        return {"models": [describe(n) for n in names]}

    @app.get("/v1/models/{name}", tags=["models"], dependencies=[Depends(user)])
    async def get_model(name: str):
        model_or_404(name)
        return describe(name)

    @app.post("/v1/models/{name}/load", tags=["models"])
    async def load_model(name: str, request: Request, actor: Actor = Depends(admin)):
        """Load (and warm up) a model now, so later requests don't wait for it."""
        model_or_404(name)
        try:
            entry = await run_in_threadpool(manager.get, name)
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        audit.record(action="model.load", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=name, load_seconds=entry.load_seconds)
        return {"name": name, "loaded": True, "load_seconds": entry.load_seconds}

    @app.delete("/v1/models/{name}", tags=["models"])
    async def unload_model(name: str, request: Request, actor: Actor = Depends(admin)):
        model_or_404(name)
        unloaded = await run_in_threadpool(manager.unload, name)
        audit.record(action="model.unload", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=name, unloaded=unloaded)
        return {"name": name, "unloaded": unloaded}

    # -- detection ---------------------------------------------------------------

    async def save_upload(upload: UploadFile, directory: Path, limit_mb: float | None = None,
                          budget: list[int] | None = None) -> Path:
        limit_mb = config.max_upload_mb if limit_mb is None else limit_mb
        limit = int(limit_mb * 1024 * 1024)
        path, size = directory / "upload", 0
        with open(path, "wb") as f:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File larger than {limit_mb:g} MB")
                if budget is not None:
                    budget[0] -= len(chunk)
                    if budget[0] < 0:
                        raise HTTPException(413, f"Batch larger than {config.max_batch_mb:g} MB")
                f.write(chunk)
        if size == 0:
            raise HTTPException(400, "Empty file")
        return path

    def run_model_sync(name: str, ctx: MediaContext, identity: str | None,
                       details: bool, segments: bool) -> dict:
        family = manager.family(name)
        path = ctx.original if family == "provenance" else ctx.path
        checks = members(name) if family == "fusion" else [(name, family)]
        for member, member_family in checks:
            if reason := applicable(member, member_family, ctx.info):
                return {"status": "not_applicable", "reason": reason}
        if family == "identity" and not identity:
            return {"status": "not_applicable", "reason": f"{name} needs the identity form field"}
        start = time.perf_counter()
        try:
            with start_span("forensix.predict", {"model": name, "family": family, "modality": ctx.info.modality}):
                pred, cached, calibration = manager.predict(name, path, ctx.sha256, identity, media_ctx=ctx)
        except LookupError as e:  # needs trained weights
            return {"status": "unavailable", "reason": str(e)}
        except Exception as e:  # undecodable media, no face track, ...
            log.warning("%s failed: %r", name, e)
            result = {"status": "error", "error": str(e)[:500], "seconds": round(time.perf_counter() - start, 3)}
            telemetry.record(name, family, ctx.info.modality, result)
            return result
        # a calibration sets its own threshold; config thresholds apply to uncalibrated scores
        threshold = pred.threshold if calibration else config.thresholds.get(name, pred.threshold)
        result = {
            "status": "ok", "family": family, "score": to_jsonable(pred.fake_prob),
            "score_type": pred.score_type, "threshold": to_jsonable(threshold),
            "label": None if threshold is None else ("fake" if pred.fake_prob >= threshold else "real"),
            "n_segments": len(pred.segment_fake_probs), "cached": cached, "calibration": calibration,
            "seconds": round(time.perf_counter() - start, 3),
        }
        if calibration:
            result["confidence"] = confidence(pred, calibration)
        if "monitor" in pred.details:   # novelty vs the model's reference: low p_value = unlike its training data
            result["monitor"] = to_jsonable({k: v for k, v in pred.details["monitor"].items() if k != "record_id"})
        if "uncertainty" in pred.details:   # a probabilistic head: prediction set, distance p-values, trust
            result["uncertainty"] = to_jsonable({**pred.details["uncertainty"],
                                                 "base_score": pred.details.get("base_fake_prob")})
        if family == "video" and not pred.segment_fake_probs:
            result.update(status="no_face", label=None)  # these models return 0.5 without a face
        if family == "provenance":  # evidence, not a score: the label is the check's own
            d = pred.details
            result.update(label=d.get("label"), provenance={k: to_jsonable(d.get(k)) for k in ("verdict", "summary", "findings")})
        telemetry.record(name, family, ctx.info.modality, result)
        if segments:
            result["segments"] = to_jsonable(pred.segment_fake_probs)
        if details:
            result["details"] = to_jsonable(pred.details)
        return result

    async def run_model(name: str, ctx: MediaContext, identity: str | None,
                        details: bool, segments: bool) -> dict:
        return await run_in_threadpool(run_model_sync, name, ctx, identity, details, segments)

    def prepare_raw_sync(raw: Path, filename: str | None, tmp: Path) -> tuple[MediaContext, dict | None]:
        with start_span("forensix.prepare", {"filename": filename}):
            sha = sha256_file(raw)
            info = probe(raw, config.max_image_pixels)
            original = path = raw.rename(raw.with_suffix(info.suffix(Path(filename or "").suffix)))
            bounded = None
            if info.kind == "video":
                path, bounded = bound_video(path, info, config.max_video_seconds, config.max_video_height, tmp)
            return MediaContext(path=path, original=original, sha256=sha, info=info), bounded

    async def prepare(upload: UploadFile, tmp: Path,
                      budget: list[int] | None = None) -> tuple[MediaContext, dict | None]:
        raw = await save_upload(upload, tmp, budget=budget)
        try:
            return await run_in_threadpool(prepare_raw_sync, raw, upload.filename, tmp)
        except ValueError as e:
            raise HTTPException(415, str(e)) from None

    @asynccontextmanager
    async def admit_detection():
        if detect_sem is not None:
            try:
                await asyncio.wait_for(detect_sem.acquire(), timeout=max(0.0, config.request_queue_timeout_s))
            except asyncio.TimeoutError:
                raise HTTPException(503, "Server busy; retry shortly", headers={"Retry-After": "5"}) from None
        state["inflight"] += 1
        try:
            yield
        finally:
            state["inflight"] -= 1
            if detect_sem is not None:
                detect_sem.release()

    def resolve_policy(policy: str | None) -> str | None:
        chosen = policy if policy is not None else config.default_policy
        if not chosen:
            return None
        try:
            return get_policy(chosen).name
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    def _detect_from_path_sync(raw: Path, filename: str | None, tmp: Path, models: list[str] | None,
                               identity: str | None, details: bool, segments: bool,
                               actor: Actor | None = None, request_id: str | None = None,
                               policy: str | None = None) -> dict:
        start = time.perf_counter()
        ctx, bounded = prepare_raw_sync(raw, filename, tmp)
        names = models or config.default_models.get(ctx.info.modality, [])
        results = [run_model_sync(n, ctx, identity, details, segments) for n in names]
        results_map = dict(zip(names, results))
        elapsed = round(time.perf_counter() - start, 3)
        payload = {
            "id": uuid.uuid4().hex, "filename": filename, "sha256": ctx.sha256,
            "media": {"kind": ctx.info.kind, "has_audio": ctx.info.has_audio, "duration_s": ctx.info.duration_s,
                      "bounded": bounded},
            "results": results_map,
            "seconds": elapsed,
        }
        if policy:
            payload["verdict"] = evaluate_policy(results_map, policy)
        if actor is not None:
            audit.record(action="detect", actor=actor.id, tenant=actor.tenant, request_id=request_id,
                         resource=filename, sha256=ctx.sha256, models=names, seconds=elapsed)
        return payload

    async def detect_one(upload: UploadFile, models: list[str] | None, identity: str | None,
                         details: bool, segments: bool, budget: list[int] | None = None,
                         actor: Actor | None = None, request_id: str | None = None,
                         policy: str | None = None) -> dict:
        start = time.perf_counter()
        async with admit_detection():
            with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
                ctx, bounded = await prepare(upload, Path(tmp), budget=budget)
                names = models or config.default_models.get(ctx.info.modality, [])
                results = await asyncio.gather(*(run_model(n, ctx, identity, details, segments) for n in names))
        results_map = dict(zip(names, results))
        elapsed = round(time.perf_counter() - start, 3)
        if actor is not None:
            audit.record(action="detect", actor=actor.id, tenant=actor.tenant, request_id=request_id,
                         resource=upload.filename, sha256=ctx.sha256, models=names, seconds=elapsed)
        payload = {
            "id": uuid.uuid4().hex, "filename": upload.filename, "sha256": ctx.sha256,
            "media": {"kind": ctx.info.kind, "has_audio": ctx.info.has_audio, "duration_s": ctx.info.duration_s,
                      "bounded": bounded},
            "results": results_map,
            "seconds": elapsed,
        }
        if policy:
            verdict = evaluate_policy(results_map, policy)
            payload["verdict"] = verdict
            if config.auto_enqueue_review and verdict.get("verdict") in ("uncertain", "conflict"):
                rev = reviews.enqueue(
                    filename=upload.filename, sha256=ctx.sha256, media_kind=ctx.info.kind,
                    results=results_map, verdict=verdict, tenant=actor.tenant if actor else None,
                )
                payload["review_id"] = rev["id"]
        return payload

    def parse_models(models: str | list[str] | None) -> list[str] | None:
        if not models:
            return None
        raw_list = models if isinstance(models, list) else models.split(",")
        names = list(dict.fromkeys(m.strip() for m in raw_list if m.strip()))
        for n in names:
            model_or_404(n)
        return names

    def _map_ingest_error(e: Exception) -> HTTPException:
        if isinstance(e, SSRFBlockedError):
            return HTTPException(400, str(e))
        if isinstance(e, PayloadTooLargeError):
            return HTTPException(413, str(e))
        if isinstance(e, IngestError):
            return HTTPException(422, str(e))
        return HTTPException(415, str(e))

    @app.post("/v1/detect", tags=["detect"])
    async def detect(
        request: Request,
        file: UploadFile = File(..., description="Image, video or audio"),
        models: str | None = Form(None, description="Comma-separated model names; default: by media type"),
        identity: str | None = Form(None, description="Enrolled identity, for identity models"),
        policy: str | None = Form(None, description="Optional decision policy (default, kyc_strict, newsroom_verify, ...)"),
        details: bool = Form(False, description="Include each model's evidence"),
        segments: bool = Form(False, description="Include per-segment scores"),
        actor: Actor = Depends(detector_actor),
    ):
        """Score one file with the requested models (or the defaults for its media type)."""
        return await detect_one(file, parse_models(models), identity, details, segments,
                                actor=actor, request_id=req_id(request), policy=resolve_policy(policy))

    @app.post("/v1/detect/batch", tags=["detect"])
    async def detect_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        models: str | None = Form(None),
        identity: str | None = Form(None),
        policy: str | None = Form(None),
        details: bool = Form(False),
        segments: bool = Form(False),
        actor: Actor = Depends(detector_actor),
    ):
        """Score several files. They run concurrently, so image and audio models batch them."""
        if config.max_batch_files > 0 and len(files) > config.max_batch_files:
            raise HTTPException(413, f"Batch has {len(files)} files; limit is {config.max_batch_files}")
        names = parse_models(models)
        pol = resolve_policy(policy)
        budget = [int(config.max_batch_mb * 1024 * 1024)] if config.max_batch_mb > 0 else None
        rid = req_id(request)

        async def one(f: UploadFile) -> dict:
            try:
                return await detect_one(f, names, identity, details, segments, budget=budget,
                                        actor=actor, request_id=rid, policy=pol)
            except HTTPException as e:
                return {"filename": f.filename, "error": e.detail, "status_code": e.status_code}

        return {"results": await asyncio.gather(*(one(f) for f in files))}

    @app.post("/v1/detect/url", tags=["detect"])
    async def detect_url(req: DetectUrlRequest, request: Request, actor: Actor = Depends(detector_actor)):
        """Fetch media from an HTTP(S), s3://, or gs:// URL (with SSRF protection) and score it synchronously."""
        names = parse_models(req.models)
        pol = resolve_policy(req.policy)
        start = time.perf_counter()
        async with admit_detection():
            with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
                tmp_path = Path(tmp)
                try:
                    raw, filename = await run_in_threadpool(
                        fetch_url, req.url, tmp_path, config.max_upload_mb,
                        config.url_fetch_timeout_s, config.allow_private_urls,
                    )
                    ctx, bounded = await run_in_threadpool(prepare_raw_sync, raw, filename, tmp_path)
                except (IngestError, ValueError) as e:
                    raise _map_ingest_error(e) from None
                run_names = names or config.default_models.get(ctx.info.modality, [])
                results = await asyncio.gather(*(run_model(n, ctx, req.identity, req.details, req.segments)
                                                 for n in run_names))
        results_map = dict(zip(run_names, results))
        elapsed = round(time.perf_counter() - start, 3)
        audit.record(action="detect.url", actor=actor.id, tenant=actor.tenant, request_id=req_id(request),
                     resource=filename, sha256=ctx.sha256, models=run_names, seconds=elapsed)
        payload = {
            "id": uuid.uuid4().hex, "filename": filename, "sha256": ctx.sha256,
            "media": {"kind": ctx.info.kind, "has_audio": ctx.info.has_audio, "duration_s": ctx.info.duration_s,
                      "bounded": bounded},
            "results": results_map,
            "seconds": elapsed,
        }
        if pol:
            payload["verdict"] = evaluate_policy(results_map, pol)
        return payload

    @app.post("/v1/detect/async", tags=["detect"], status_code=202)
    async def detect_async_url(req: DetectAsyncRequest, request: Request, actor: Actor = Depends(detector_actor)):
        """Submit an asynchronous URL detection job with an optional signed webhook callback."""
        names = parse_models(req.models)
        pol = resolve_policy(req.policy)
        try:
            validate_url(req.url, allow_private=config.allow_private_urls)
            if req.webhook_url:
                validate_url(req.webhook_url, allow_private=config.allow_private_urls,
                             allowed_schemes=ALLOWED_WEBHOOK_SCHEMES)
        except IngestError as e:
            raise _map_ingest_error(e) from None
        rid = req_id(request)

        def _runner() -> dict:
            with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
                tmp_path = Path(tmp)
                raw, filename = fetch_url(req.url, tmp_path, config.max_upload_mb,
                                          config.url_fetch_timeout_s, config.allow_private_urls)
                return _detect_from_path_sync(raw, filename, tmp_path, names, req.identity,
                                              req.details, req.segments, actor=actor, request_id=rid, policy=pol)

        job = detect_jobs.submit(
            _runner, source=req.url, actor=actor.id, tenant=actor.tenant,
            webhook_url=req.webhook_url, webhook_secret=req.webhook_secret,
        )
        return {**job, "poll_url": f"/v1/detect/jobs/{job['id']}"}

    @app.post("/v1/detect/async/upload", tags=["detect"], status_code=202)
    async def detect_async_upload(
        request: Request,
        file: UploadFile = File(...),
        models: str | None = Form(None),
        identity: str | None = Form(None),
        policy: str | None = Form(None),
        details: bool = Form(False),
        segments: bool = Form(False),
        webhook_url: str | None = Form(None),
        webhook_secret: str | None = Form(None),
        actor: Actor = Depends(detector_actor),
    ):
        """Upload a file for asynchronous detection with an optional signed webhook callback."""
        names = parse_models(models)
        pol = resolve_policy(policy)
        if webhook_url:
            try:
                validate_url(webhook_url, allow_private=config.allow_private_urls,
                             allowed_schemes=ALLOWED_WEBHOOK_SCHEMES)
            except IngestError as e:
                raise _map_ingest_error(e) from None
        staging = Path(tempfile.mkdtemp(prefix="forensix-async-", dir=config.tmp_dir))
        try:
            raw = await save_upload(file, staging)
        except BaseException:
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
            raise
        filename = file.filename
        rid = req_id(request)

        def _runner() -> dict:
            return _detect_from_path_sync(raw, filename, staging, names, identity,
                                          details, segments, actor=actor, request_id=rid, policy=pol)

        job = detect_jobs.submit(
            _runner, source=filename or "upload", actor=actor.id, tenant=actor.tenant,
            webhook_url=webhook_url, webhook_secret=webhook_secret, cleanup_dir=staging,
        )
        return {**job, "poll_url": f"/v1/detect/jobs/{job['id']}"}

    @app.get("/v1/detect/jobs", tags=["detect"])
    async def list_detect_jobs(actor: Actor = Depends(detector_actor)):
        tenant = None if actor.has_scope("admin") else actor.tenant
        return {"jobs": to_jsonable(detect_jobs.all(tenant=tenant))}

    @app.get("/v1/detect/jobs/{job_id}", tags=["detect"])
    async def get_detect_job(job_id: str, actor: Actor = Depends(detector_actor)):
        job = detect_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown detection job {job_id!r}")
        if actor.tenant and not actor.has_scope("admin") and job.get("tenant") != actor.tenant:
            raise HTTPException(404, f"Unknown detection job {job_id!r}")
        return to_jsonable(job)

    # -- forensic dossiers -------------------------------------------------------

    @app.post("/v1/dossier", tags=["forensics"])
    async def create_dossier(
        request: Request,
        file: UploadFile = File(..., description="Media or PDF document to examine"),
        models: str | None = Form(None),
        identity: str | None = Form(None),
        policy: str | None = Form("default"),
        case_id: str | None = Form(None),
        analyst: str | None = Form(None),
        notes: str | None = Form(None),
        format: Literal["jsonld", "html", "markdown"] = Form("jsonld"),
        actor: Actor = Depends(detector_actor),
    ):
        """Run forensic analysis and export a tamper-evident dossier (JSON-LD, print-ready HTML, or Markdown)."""
        names = parse_models(models)
        pol = resolve_policy(policy) or "default"
        async with admit_detection():
            with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
                ctx, bounded = await prepare(file, Path(tmp))
                run_names = names or config.default_models.get(ctx.info.modality, [])
                results = await asyncio.gather(*(run_model(n, ctx, identity, True, True) for n in run_names))
                results_map = dict(zip(run_names, results))
                dossier = await run_in_threadpool(
                    build_dossier,
                    results=results_map,
                    media_path=ctx.original,
                    filename=file.filename,
                    sha256=ctx.sha256,
                    media_info={"kind": ctx.info.kind, "has_audio": ctx.info.has_audio,
                                "duration_s": ctx.info.duration_s, "bounded": bounded},
                    policy=pol,
                    case_id=case_id,
                    analyst=analyst or actor.id,
                    notes=notes,
                    signing_secret=config.dossier_signing_key,
                )
        audit.record(action="dossier.create", actor=actor.id, tenant=actor.tenant, request_id=req_id(request),
                     resource=file.filename, sha256=ctx.sha256, dossier_id=dossier["dossier_id"], format=format)
        if format == "html":
            return HTMLResponse(dossier_to_html(dossier))
        if format == "markdown":
            return PlainTextResponse(dossier_to_markdown(dossier), media_type="text/markdown")
        return JSONResponse(to_jsonable(dossier), media_type="application/ld+json")

    # -- perceptual-hash / C2PA soft bindings ------------------------------------

    @app.post("/v1/bindings", tags=["provenance"], status_code=201)
    async def register_soft_binding(
        request: Request,
        file: UploadFile = File(...),
        label: str | None = Form(None),
        source: str | None = Form(None),
        c2pa_manifest: str | None = Form(None, description="Optional JSON C2PA manifest to attach"),
        actor: Actor = Depends(shared_writer),
    ):
        """Register an asset's perceptual hash (+ optional C2PA manifest) for stripped-metadata recovery."""
        parsed_c2pa = None
        if c2pa_manifest:
            try:
                parsed_c2pa = json.loads(c2pa_manifest)
            except ValueError as e:
                raise HTTPException(422, f"Invalid c2pa_manifest JSON: {e}") from None
        with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
            ctx, _ = await prepare(file, Path(tmp))
            try:
                record = await run_in_threadpool(
                    soft_bindings.register_file, ctx.original, label=label,
                    source=source or file.filename, c2pa_manifest=parsed_c2pa,
                )
            except ValueError as e:
                raise HTTPException(415, str(e)) from None
        audit.record(action="binding.register", actor=actor.id, tenant=actor.tenant, request_id=req_id(request),
                     resource=file.filename, sha256=ctx.sha256, phash=record["phash"])
        return record

    @app.post("/v1/bindings/lookup", tags=["provenance"])
    async def lookup_soft_binding(
        file: UploadFile = File(...),
        max_distance: int = Form(10, ge=0, le=32),
        limit: int = Form(5, ge=1, le=50),
        actor: Actor = Depends(detector_actor),
    ):
        """Look up exact SHA-256 or near-duplicate perceptual-hash matches (recovers stripped C2PA credentials)."""
        with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
            ctx, _ = await prepare(file, Path(tmp))
            try:
                return await run_in_threadpool(
                    soft_bindings.lookup_file, ctx.original, max_distance=max_distance, limit=limit
                )
            except ValueError as e:
                raise HTTPException(415, str(e)) from None

    # -- HITL analyst review queue -----------------------------------------------

    @app.get("/v1/reviews", tags=["reviews"])
    async def list_reviews(status: str | None = Query(None), limit: int = Query(100, ge=1, le=1000),
                           actor: Actor = Depends(user)):
        tenant = None if actor.has_scope("admin") else actor.tenant
        return {"reviews": to_jsonable(reviews.list(status=status, tenant=tenant, limit=limit))}

    @app.get("/v1/reviews/export", tags=["reviews"])
    async def export_reviews(format: Literal["csv", "json"] = Query("csv"), actor: Actor = Depends(user)):
        """Export resolved human-review labels as a ForensiX manifest for recalibration or fine-tuning."""
        tenant = None if actor.has_scope("admin") else actor.tenant
        if format == "csv":
            return PlainTextResponse(reviews.export_manifest_csv(tenant=tenant), media_type="text/csv")
        return {"reviews": to_jsonable(reviews.list(status="resolved", tenant=tenant, limit=1000))}

    @app.post("/v1/reviews", tags=["reviews"], status_code=201)
    async def create_review(req: ReviewCreateRequest, request: Request, actor: Actor = Depends(detector_actor)):
        rev = reviews.enqueue(
            filename=req.filename, sha256=req.sha256, media_kind=req.media_kind,
            results=req.results, verdict=req.verdict, tenant=actor.tenant,
        )
        audit.record(action="review.enqueue", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=rev["id"], sha256=req.sha256)
        return to_jsonable(rev)

    @app.get("/v1/reviews/{review_id}", tags=["reviews"])
    async def get_review(review_id: str, actor: Actor = Depends(user)):
        rev = reviews.get(review_id)
        if rev is None or (actor.tenant and not actor.has_scope("admin") and rev.get("tenant") != actor.tenant):
            raise HTTPException(404, f"Unknown review {review_id!r}")
        return to_jsonable(rev)

    @app.post("/v1/reviews/{review_id}/resolve", tags=["reviews"])
    async def resolve_review(review_id: str, req: ReviewResolveRequest, request: Request,
                             actor: Actor = Depends(shared_writer)):
        rev = reviews.resolve(review_id, label=req.label, reviewer=req.reviewer or actor.id, notes=req.notes)
        if rev is None:
            raise HTTPException(404, f"Unknown review {review_id!r}")
        audit.record(action="review.resolve", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=review_id, label=req.label)
        return to_jsonable(rev)

    # -- real-time WebSocket streaming -------------------------------------------

    def _ws_authenticate(ws: WebSocket, scope: str = "detect") -> Actor:
        if not authenticator.enabled:
            return authenticator.require(ws, scope)  # type: ignore[arg-type]
        # Allow ?api_key=... for browser WebSocket clients that cannot set custom headers
        qp_key = ws.query_params.get("api_key")
        if qp_key and not ws.headers.get("x-api-key") and not ws.headers.get("authorization"):
            class _FakeReq:
                headers = {"x-api-key": qp_key}
            return authenticator.require(_FakeReq(), scope)  # type: ignore[arg-type]
        return authenticator.require(ws, scope)  # type: ignore[arg-type]

    @app.websocket("/v1/stream/audio")
    async def stream_audio(
        ws: WebSocket,
        models: str | None = Query(None),
        sample_rate: int = Query(16000, ge=8000, le=48000),
        encoding: str = Query("pcm_s16le"),
        window_s: float = Query(2.0, gt=0.2, le=30.0),
        hop_s: float = Query(0.5, gt=0.1, le=10.0),
        min_window_s: float = Query(1.0, gt=0.1, le=30.0),
        policy: str | None = Query(None),
    ):
        """Real-time sliding-window audio deepfake scoring over WebSocket (binary PCM chunks)."""
        try:
            actor = _ws_authenticate(ws, "detect")
            chosen = parse_models(models) or [m for m in config.default_models.get("audio", [])
                                              if manager.family(m) == "audio"]
            pol = resolve_policy(policy)
            session = AudioStreamSession(
                manager, chosen, sample_rate=sample_rate, encoding=encoding,
                window_s=window_s, hop_s=hop_s, min_window_s=min_window_s, policy=pol,
            )
        except (HTTPException, ValueError) as e:
            await ws.close(code=1008, reason=str(getattr(e, "detail", e))[:120])
            return
        await ws.accept()
        await ws.send_json({"event": "ready", "models": chosen, "sample_rate": sample_rate, "encoding": encoding})
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    events = await run_in_threadpool(session.push, msg["bytes"])
                    for ev in events:
                        await ws.send_json(to_jsonable(ev))
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    ctype = cmd.get("type")
                    if ctype == "flush":
                        if (ev := await run_in_threadpool(session.flush)) is not None:
                            await ws.send_json(to_jsonable(ev))
                    elif ctype == "reset":
                        session.reset()
                        await ws.send_json({"event": "reset"})
                    elif ctype == "close":
                        break
        except WebSocketDisconnect:
            pass
        finally:
            audit.record(action="stream.audio", actor=actor.id, tenant=actor.tenant, models=chosen)

    @app.websocket("/v1/stream/video")
    async def stream_video(
        ws: WebSocket,
        models: str | None = Query(None),
        sample_every: int = Query(1, ge=1, le=60),
        policy: str | None = Query(None),
    ):
        """Real-time video frame deepfake scoring over WebSocket (binary JPEG/PNG frames)."""
        try:
            actor = _ws_authenticate(ws, "detect")
            chosen = parse_models(models) or [m for m in config.default_models.get("image", [])
                                              if manager.family(m) in {"image", "localization"}]
            pol = resolve_policy(policy)
            session = VideoStreamSession(
                manager, chosen, sample_every=sample_every, policy=pol, max_image_pixels=config.max_image_pixels,
            )
        except (HTTPException, ValueError) as e:
            await ws.close(code=1008, reason=str(getattr(e, "detail", e))[:120])
            return
        await ws.accept()
        await ws.send_json({"event": "ready", "models": chosen, "sample_every": sample_every})
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    try:
                        ev = await run_in_threadpool(session.push_frame, msg["bytes"])
                    except Exception as e:
                        await ws.send_json({"event": "error", "error": str(e)[:300]})
                        continue
                    if ev is not None:
                        await ws.send_json(to_jsonable(ev))
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    if cmd.get("type") == "reset":
                        session.reset()
                        await ws.send_json({"event": "reset"})
                    elif cmd.get("type") == "close":
                        break
        except WebSocketDisconnect:
            pass
        finally:
            audit.record(action="stream.video", actor=actor.id, tenant=actor.tenant, models=chosen)

    # -- identities --------------------------------------------------------------

    def identity_model(name: str) -> str:
        if model_or_404(name) != "identity":
            raise HTTPException(400, f"{name} is not an identity model")
        return name

    @app.get("/v1/identities", tags=["identities"], dependencies=[Depends(user)])
    async def list_identities(model: str = Query("id-face")):
        try:
            names = await run_in_threadpool(manager.identities, identity_model(model))
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        return {"model": model, "identities": names}

    @app.post("/v1/identities/{identity}", tags=["identities"])
    async def enroll(identity: str, request: Request, files: list[UploadFile] = File(...),
                     model: str = Query("id-face"), actor: Actor = Depends(enroll_writer)):
        """Enroll (or add references to) a person from photos and/or videos."""
        model = identity_model(model)
        with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
            paths = []
            for i, f in enumerate(files):
                sub = Path(tmp) / str(i)
                sub.mkdir()
                raw = await save_upload(f, sub)
                try:
                    info = await run_in_threadpool(probe, raw, config.max_image_pixels)
                except ValueError as e:
                    raise HTTPException(415, f"{f.filename}: {e}") from None
                paths.append(raw.rename(raw.with_suffix(info.suffix(Path(f.filename or "").suffix))))
            try:
                result = await run_in_threadpool(manager.enroll, model, identity, paths)
            except LookupError as e:
                raise HTTPException(409, str(e)) from None
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
        audit.record(action="identity.enroll", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=f"{model}:{identity}", n_files=len(files))
        return {"model": model, **to_jsonable(result)}

    @app.delete("/v1/identities/{identity}", tags=["identities"])
    async def remove_identity(identity: str, request: Request, model: str = Query("id-face"),
                              actor: Actor = Depends(enroll_writer)):
        removed = await run_in_threadpool(manager.remove_identity, identity_model(model), identity)
        if not removed:
            raise HTTPException(404, f"{identity!r} is not enrolled in {model}")
        audit.record(action="identity.remove", actor=actor.id, tenant=actor.tenant,
                     request_id=req_id(request), resource=f"{model}:{identity}")
        return {"model": model, "identity": identity, "removed": True}

    # -- calibration -------------------------------------------------------------

    @app.post("/v1/datasets", tags=["calibration"], status_code=201, dependencies=[Depends(shared_writer)])
    async def upload_dataset(
        file: UploadFile = File(..., description="ZIP in the ForensiX dataset format (manifest.csv, or real/ and fake/)"),
        name: str | None = Form(None),
    ):
        """Upload a labelled dataset. It's validated and stored; calibrate models on it with POST /v1/calibrations."""
        with tempfile.TemporaryDirectory(dir=config.tmp_dir) as tmp:
            archive = await save_upload(file, Path(tmp), config.max_dataset_mb)
            try:
                return await run_in_threadpool(manager.store.add_dataset, archive, name or file.filename or "dataset",
                                               int(config.max_dataset_mb * 1024 * 1024))
            except (ValueError, zipfile.BadZipFile) as e:
                raise HTTPException(422, f"Invalid dataset: {e}") from None

    @app.get("/v1/datasets", tags=["calibration"], dependencies=[Depends(user)])
    async def list_datasets():
        return {"datasets": manager.store.datasets()}

    @app.get("/v1/datasets/{dataset_id}", tags=["calibration"], dependencies=[Depends(user)])
    async def get_dataset(dataset_id: str):
        if (info := manager.store.dataset_info(dataset_id)) is None:
            raise HTTPException(404, f"Unknown dataset {dataset_id!r}")
        return info

    @app.delete("/v1/datasets/{dataset_id}", tags=["calibration"], dependencies=[Depends(shared_writer)])
    async def delete_dataset(dataset_id: str):
        if not manager.store.delete_dataset(dataset_id):
            raise HTTPException(404, f"Unknown dataset {dataset_id!r}")
        return {"id": dataset_id, "deleted": True}

    def check_job_inputs(datasets: list[str], models: list[str]) -> None:
        for d in datasets:
            if manager.store.dataset_info(d) is None:
                raise HTTPException(404, f"Unknown dataset {d!r}")
        for m in models:
            if model_or_404(m) == "provenance":
                raise HTTPException(422, f"{m} reads evidence in the file; provenance checks aren't calibrated")

    @app.post("/v1/calibrations", tags=["calibration"], status_code=202, dependencies=[Depends(shared_writer)])
    async def start_calibration(req: CalibrateRequest):
        """Calibrate models in the background (full, incremental or refit). Poll GET /v1/jobs/{id}."""
        datasets = req.dataset_ids()
        if req.mode in ("full", "incremental") and not datasets:
            raise HTTPException(422, f"mode {req.mode!r} needs at least one dataset")
        if req.mode == "refit" and datasets:
            raise HTTPException(422, "mode 'refit' reuses the base version's items; use 'incremental' to add datasets")
        if req.mode == "full" and (req.base_version is not None or req.window or req.only_if_drift):
            raise HTTPException(422, "base_version, window and only_if_drift apply to incremental/refit, not full")
        check_job_inputs(datasets, req.models)
        if req.mode != "full":
            for m in req.models:
                if not manager.store.versions(m):
                    raise HTTPException(409, f"{m} has no calibration version to build on; run mode 'full' first")
                if req.base_version is not None and req.base_version not in manager.store.versions(m):
                    raise HTTPException(404, f"{m} has no calibration version {req.base_version}")
        params = req.model_dump(exclude={"dataset"})
        params["datasets"] = datasets
        return jobs.submit("calibrate", params)

    @app.post("/v1/calibrations/check", tags=["calibration"], status_code=202, dependencies=[Depends(shared_writer)])
    async def start_check(req: CheckRequest):
        """Check active calibrations against new labelled data (drift), in the background."""
        models = req.models or [m for m in manager.store.models() if manager.store.active(m)]
        if not models:
            raise HTTPException(409, "No model has an active calibration")
        datasets = req.dataset_ids()
        if not datasets:
            raise HTTPException(422, "Give at least one dataset")
        check_job_inputs(datasets, models)
        return jobs.submit("check", {**req.model_dump(exclude={"dataset"}), "models": models, "datasets": datasets})

    @app.get("/v1/jobs", tags=["calibration"], dependencies=[Depends(user)])
    async def list_jobs():
        return {"jobs": [{k: j[k] for k in ("id", "kind", "status", "created")} for j in jobs.all()]}

    @app.get("/v1/jobs/{job_id}", tags=["calibration"], dependencies=[Depends(user)])
    async def get_job(job_id: str):
        if (job := jobs.get(job_id)) is None:
            raise HTTPException(404, f"Unknown job {job_id!r}")
        return to_jsonable(job)

    @app.delete("/v1/jobs/{job_id}", tags=["calibration"], dependencies=[Depends(shared_writer)])
    async def cancel_job(job_id: str):
        """Cancel a queued or running background job."""
        try:
            job = jobs.cancel(job_id)
        except ValueError as e:
            raise HTTPException(409, str(e)) from None
        if job is None:
            raise HTTPException(404, f"Unknown job {job_id!r}")
        return to_jsonable(job)

    def calibration_status(model: str) -> dict:
        store, active = manager.store, manager.store.active(model)
        versions = []
        for n in store.versions(model):
            cal, report = store.version(model, n)
            versions.append({"version": n, "created": report.get("created", cal.created),
                             "mode": report.get("mode", "full"), "parent": report.get("parent"),
                             "datasets": [x.get("name") or x.get("dataset") for x in report.get("lineage", [])],
                             "n_real": len(cal.real_scores), "n_fake": len(cal.fake_scores),
                             "n_new": report.get("n_new"), "n_carried": report.get("n_carried"),
                             "auc": report.get("auc"), "alpha": cal.alpha, "score_type": cal.score_type,
                             "warnings": report.get("warnings", [])})
        in_use = manager.calibration(model)
        return {"model": model, "active_version": active[0] if active else None,
                "in_use": in_use[0] if in_use else None, "versions": versions}

    @app.get("/v1/calibrations", tags=["calibration"], dependencies=[Depends(user)])
    async def list_calibrations():
        models = sorted(set(manager.store.models()) | set(config.calibrations))
        return {"calibrations": to_jsonable([calibration_status(m) for m in models])}

    @app.get("/v1/calibrations/{model}", tags=["calibration"], dependencies=[Depends(user)])
    async def get_calibration(model: str):
        model_or_404(model)
        return to_jsonable(calibration_status(model))

    @app.get("/v1/calibrations/{model}/versions/{version}", tags=["calibration"], dependencies=[Depends(user)])
    async def get_calibration_version(model: str, version: int):
        """The fitted table (usable with forensix.load(..., calibration=...)) and its report."""
        if (found := manager.store.version(model, version)) is None:
            raise HTTPException(404, f"{model} has no calibration version {version}")
        return to_jsonable({"table": found[0].to_dict(), "report": found[1]})

    # -- distribution monitoring and model versions --------------------------------------------------

    def monitor_or_409():
        if manager.monitor is None or manager.monitor.store is None:
            raise HTTPException(409, "Monitoring is off: set monitor_db in the server config")
        return manager.monitor

    @app.get("/v1/monitor", tags=["monitoring"], dependencies=[Depends(user)])
    async def monitor_overview():
        """Models with recorded predictions, and whether each has a reference profile (a bootstrapped one's
        ``source`` starts with "bootstrap"; without one, ``bootstrap_after`` predictions are needed)."""
        mon = monitor_or_409()
        return {"models": [{"model": m, "reference": mon.reference(m).summary() if mon.reference(m) else None,
                            "predictions": mon.store.count(m),
                            **({"bootstrap_after": mon.bootstrap_n} if mon.bootstrap_n and not mon.reference(m) else {})}
                           for m in mon.store.models()]}

    @app.get("/v1/monitor/{model}/timeline", tags=["monitoring"], dependencies=[Depends(user)])
    async def monitor_timeline(model: str, bucket_days: float = Query(7, gt=0, le=90)):
        """Per-bucket volume, mean score, flag rate, novelty rate, labelled accuracy and drift severity."""
        return {"model": model, "timeline": await run_in_threadpool(monitor_or_409().store.timeline, model, bucket_days)}

    @app.post("/v1/monitor/{model}/drift", tags=["monitoring"], dependencies=[Depends(shared_writer)])
    async def monitor_drift(model: str, days: float = Query(7, gt=0, le=365), level: float = Query(0.01, gt=0, lt=1)):
        """Test the last ``days`` of predictions against the model's reference profile (saved to history)."""
        mon = monitor_or_409()
        ref = mon.reference(model)
        if ref is None:
            raise HTTPException(409, f"{model} has no reference profile yet (monitor_references, its model_hub "
                                     "version, or monitor_bootstrap_n predictions)")
        from forensix.monitoring import check_drift

        return to_jsonable(await run_in_threadpool(check_drift, mon.store, model, ref, days, None, None, level))

    @app.get("/v1/monitor/{model}/drift", tags=["monitoring"], dependencies=[Depends(user)])
    async def monitor_drift_history(model: str, limit: int = Query(20, ge=1, le=500)):
        return {"model": model, "reports": to_jsonable(monitor_or_409().store.drift_history(model, limit))}

    @app.get("/v1/monitor/{model}/queue", tags=["monitoring"], dependencies=[Depends(user)])
    async def monitor_queue(model: str, n: int = Query(50, ge=1, le=1000)):
        """Unlabelled inputs most worth labelling: most novel first, then least certain."""
        return {"model": model, "queue": to_jsonable(monitor_or_409().store.labelling_queue(model, n))}

    class TruthLabel(BaseModel):
        sha256: str = Field(..., min_length=64, max_length=64)
        truth: Literal["real", "fake"]
        source: str = "analyst"

    @app.post("/v1/monitor/labels", tags=["monitoring"])
    async def monitor_label(req: TruthLabel, request: Request, actor: Actor = Depends(shared_writer)):
        """Ground truth for a file's predictions (used by drift accuracy and the next retraining)."""
        n = monitor_or_409().store.set_truth(req.truth, sha256=req.sha256, source=req.source)
        audit.record(action="monitor.label", actor=actor.id, request_id=req_id(request), tenant=actor.tenant,
                     resource=req.sha256, truth=req.truth, updated=n)
        return {"updated": n}

    @app.get("/v1/hub/{model}", tags=["monitoring"], dependencies=[Depends(user)])
    async def hub_model(model: str):
        """The model's versions and stages in the configured model_hub."""
        if manager.hub is None:
            raise HTTPException(409, "No model_hub configured")
        stages = await run_in_threadpool(manager.hub.stages, model)
        versions = await run_in_threadpool(manager.hub.versions, model)
        entry = manager._entries.get(model)
        return to_jsonable({"model": model, "serving": entry.hub_version if entry else None,
                            "stages": stages, "versions": versions})

    @app.post("/v1/fairness", tags=["fairness"], status_code=202, dependencies=[Depends(shared_writer)])
    async def start_fairness(req: FairnessRequest):
        """Error rates by demographic group for the given models on the given datasets, in the background."""
        datasets = req.dataset_ids()
        if not datasets:
            raise HTTPException(422, "Give at least one dataset")
        for d in datasets:
            if manager.store.dataset_info(d) is None:
                raise HTTPException(404, f"Unknown dataset {d!r}")
        for m in req.models:
            if model_or_404(m) == "provenance":
                raise HTTPException(422, f"{m} reads evidence in the file; fairness reports are for detectors")
        return jobs.submit("fairness", {**req.model_dump(exclude={"dataset"}), "datasets": datasets})

    @app.get("/v1/fairness", tags=["fairness"], dependencies=[Depends(user)])
    async def list_fairness():
        return {"reports": to_jsonable(manager.store.fairness_reports())}

    @app.get("/v1/fairness/{report_id}", tags=["fairness"], dependencies=[Depends(user)])
    async def get_fairness(report_id: str, format: Literal["json", "markdown"] = "json"):
        if (rep := manager.store.fairness(report_id)) is None:
            raise HTTPException(404, f"Unknown fairness report {report_id!r}")
        if format == "markdown":
            from forensix.fairness import to_markdown

            names = ", ".join(d.get("name") or d["id"] for d in rep.get("datasets", []))
            return PlainTextResponse(to_markdown(rep, f"Fairness report {report_id} ({names}, {rep.get('created')})"),
                                     media_type="text/markdown")
        return to_jsonable(rep)

    @app.put("/v1/calibrations/{model}/active", tags=["calibration"], dependencies=[Depends(shared_writer)])
    async def set_active_calibration(model: str, req: ActiveRequest):
        """Switch the version used for predictions (roll back, or null for raw scores)."""
        model_or_404(model)
        try:
            manager.store.set_active(model, req.version)
        except KeyError as e:
            raise HTTPException(404, str(e)) from None
        return calibration_status(model)

    if config.metrics:
        def metrics_access(request: Request) -> None:
            if config.metrics_auth:
                authenticator.require(request, "admin")

        @app.get("/metrics", include_in_schema=False, dependencies=[Depends(metrics_access)])
        async def metrics():
            """Prometheus text format: server, per-model and job counters + latency histograms."""
            return PlainTextResponse(prometheus_metrics(manager, jobs, state), media_type="text/plain; version=0.0.4")

    if config.ui:
        static = Path(__file__).parent / "static"
        export_lock = asyncio.Lock()

        @app.get("/ui/studio/models/ecapa.onnx", include_in_schema=False)
        async def studio_ecapa():
            """The voice encoder for the browser studio, exported once from the id-voice checkpoint."""
            from forensix.hub import cache_dir
            from forensix.identity.anomaly import export_ecapa_onnx

            path = cache_dir() / "studio" / "ecapa.onnx"
            async with export_lock:
                if not path.exists():
                    await asyncio.to_thread(export_ecapa_onnx, path)
            return FileResponse(path, media_type="application/octet-stream",
                                headers={"Cache-Control": "public, max-age=604800"})

        app.mount("/ui", StaticFiles(directory=static, html=True), name="ui")

        @app.get("/", include_in_schema=False)
        async def root():
            return RedirectResponse("/ui/")

    return app


def prometheus_metrics(manager, jobs, state) -> str:
    """Counters and gauges in the Prometheus exposition format (text 0.0.4)."""
    lines: list[str] = []

    def metric(name: str, kind: str, help_: str, samples: list[tuple[dict, float]]) -> None:
        lines.append(f"# HELP forensix_{name} {help_}")
        lines.append(f"# TYPE forensix_{name} {kind}")
        for labels, value in samples:
            tag = ",".join(f'{k}="{str(v).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
                           for k, v in labels.items())
            lines.append(f"forensix_{name}{{{tag}}} {float(value):.6g}" if tag else f"forensix_{name} {float(value):.6g}")

    stats = manager.stats()
    metric("ready", "gauge", "1 when preloaded models are in memory", [({}, 1 if state["ready"] else 0)])
    metric("uptime_seconds", "gauge", "Seconds since the server started", [({}, time.time() - state["started"])])
    metric("inflight_requests", "gauge", "Detection requests currently executing", [({}, state.get("inflight", 0))])
    metric("models_loaded", "gauge", "Models in memory", [({}, len(stats))])
    per = lambda key: [({"model": n, "family": m["family"]}, m[key] or 0) for n, m in stats.items()]  # noqa: E731
    metric("requests_total", "counter", "Predictions computed per model (cache misses)", per("calls"))
    metric("errors_total", "counter", "Predictions that raised per model", per("errors"))
    metric("cache_hits_total", "counter", "Predictions served from the result cache", per("cache_hits"))
    metric("busy_seconds_total", "counter", "Seconds spent computing predictions per model", per("busy_seconds"))
    metric("load_seconds", "gauge", "Seconds the model took to load", per("load_seconds"))
    metric("batches_total", "counter", "Dynamic batches run per model", per("batches"))
    metric("batched_items_total", "counter", "Items scored in dynamic batches per model", per("batched_items"))
    # Latency histogram per model (cumulative buckets + _sum + _count)
    lines.append("# HELP forensix_request_duration_seconds Per-model prediction latency in seconds")
    lines.append("# TYPE forensix_request_duration_seconds histogram")
    for name, m in stats.items():
        counts = m.get("hist_counts") or []
        if not counts:
            continue
        base_tag = f'model="{name}",family="{m["family"]}"'
        cumulative = 0
        for bound, c in zip(LATENCY_BUCKETS, counts[:-1]):
            cumulative += c
            lines.append(f'forensix_request_duration_seconds_bucket{{{base_tag},le="{bound:g}"}} {cumulative}')
        cumulative += counts[-1]
        lines.append(f'forensix_request_duration_seconds_bucket{{{base_tag},le="+Inf"}} {cumulative}')
        lines.append(f"forensix_request_duration_seconds_sum{{{base_tag}}} {float(m.get('hist_sum', 0.0)):.6g}")
        lines.append(f"forensix_request_duration_seconds_count{{{base_tag}}} {int(m.get('hist_total', 0))}")
    by_status: dict[str, int] = {}
    for j in jobs.all():
        by_status[j["status"]] = by_status.get(j["status"], 0) + 1
    metric("jobs", "gauge", "Calibration jobs since start, by status",
           [({"status": s}, by_status.get(s, 0))
            for s in ("queued", "running", "done", "failed", "cancelled", "interrupted")])
    active = [({"model": m}, a[0]) for m in manager.store.models() if (a := manager.store.active(m))]
    metric("calibration_active_version", "gauge", "Active calibration version per model", active)
    return "\n".join(lines) + "\n"


def load_leaderboard() -> dict:
    """Live from the repo's results/ (development), else the snapshot built by scripts/build_leaderboard.py."""
    from forensix import leaderboard

    root = leaderboard.default_root()
    if (root / "leaderboard.json").is_file():
        return {**leaderboard.build(root), "source": "results/ (computed live)"}
    snapshot = Path(__file__).parent / "static" / "leaderboard.json"
    if snapshot.is_file():
        return {**json.loads(snapshot.read_text()), "source": "packaged snapshot"}
    return {"title": "ForensiX leaderboard", "benchmarks": [], "excluded": [], "source": "none"}


BENCHMARK_METRICS = ("auc", "ap", "eer", "eer_percent", "balanced_acc", "real_acc", "fake_acc",
                     "accuracy_at_default_threshold", "n_real", "n_fake", "seconds")


def read_benchmarks(directory: str | None) -> list[dict]:
    """Rows ``{source, dataset, model, metrics}`` from result JSONs whose ``models`` maps
    model names to metric dicts (the format of scripts/eval_*.py)."""
    if directory == "":
        return []
    root = Path(directory) if directory else Path(forensix.__file__).resolve().parents[1] / "results"
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            continue
        for name, m in models.items():
            if not isinstance(m, dict):
                continue
            metrics = {k: m[k] for k in BENCHMARK_METRICS if isinstance(m.get(k), (int, float))}
            if "auc" in metrics or "eer" in metrics or "eer_percent" in metrics:
                rows.append({"source": str(path.relative_to(root)), "dataset": data.get("dataset") or path.stem,
                             "model": name, "metrics": metrics})
    return rows


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("forensix")
    except Exception:
        return "unknown"

