"""Server settings: defaults, then a JSON config file, then environment variables, then CLI flags."""

import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

# models run when a request doesn't name any, by what the uploaded media contains
DEFAULT_MODELS = {
    "image": ["commfor", "c2pa", "watermark-image", "metadata"],
    "video": ["dfdet-clip", "c2pa", "watermark-image", "metadata"],
    "video+audio": ["dfdet-clip", "nes2net-x-itw", "syncnet", "c2pa", "watermark-audio", "metadata"],
    "audio": ["nes2net-x-itw", "c2pa", "watermark-audio", "metadata"],
    "document": ["doc-pdf"],
}


@dataclass
class ServerConfig:
    device: str = "cpu"
    # inference precision for image/audio detectors: "fp32" (default), "bf16" or "fp16"
    precision: str = "fp32"
    # loaded (and warmed up) at startup, so the first request doesn't pay for loading
    preload: list[str] = field(default_factory=list)
    warmup: bool = True
    # models kept in memory at once; the least recently used one is unloaded beyond this
    max_loaded: int = 8
    # checkpoints for models you trained, e.g. {"avcons": "/models/avcons.safetensors"}
    weights: dict[str, str] = field(default_factory=dict)
    # decision thresholds that replace a model's default, e.g. {"dfdet-clip": 0.71}
    thresholds: dict[str, float] = field(default_factory=dict)
    # calibration tables (forensix.calibration), e.g. {"syncnet": "/cal/syncnet.json"};
    # a version fitted and activated through /v1/calibrations takes precedence
    calibrations: dict[str, str] = field(default_factory=dict)
    # where calibration data and fitted versions are kept; None keeps them in memory
    calibration_dir: str | None = None
    # model options passed to forensix.load, e.g. {"aasist": {"clip_score": "first"}}
    options: dict[str, dict] = field(default_factory=dict)
    # fusion tables (forensix.fusion) served as models under these names, e.g. {"av-fusion": "/f/av.json"}
    fusions: dict[str, str] = field(default_factory=dict)
    # optional default decision policy applied on /v1/detect* ("default", "kyc_strict", "newsroom_verify", ...)
    default_policy: str | None = None
    default_models: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_MODELS.items()})
    # dynamic batching of concurrent requests for image and audio models
    max_batch: int = 16
    batch_wait_ms: float = 5.0
    # results kept per (file hash, model); 0 disables the cache
    result_cache_size: int = 10000
    # optional Redis / Valkey URL for cross-replica result caching (e.g. "redis://redis:6379/0")
    redis_url: str | None = None
    result_cache_ttl_s: int = 3600
    # request admission control: caps concurrent detection pipelines (0 disables)
    max_concurrent_requests: int = 16
    request_queue_timeout_s: float = 30.0
    max_upload_mb: float = 500.0
    # limits on POST /v1/detect/batch (file count and cumulative size across one batch)
    max_batch_files: int = 32
    max_batch_mb: float = 1000.0
    # pixel limit to guard against image decompression bombs (~89 MP default)
    max_image_pixels: int = 89_478_485
    # labelled datasets uploaded for calibration (ZIP size, and size once extracted)
    max_dataset_mb: float = 20000.0
    # longer or larger videos are re-encoded within these limits before scoring
    max_video_seconds: float = 60.0
    max_video_height: int = 720
    # where identity galleries are saved (one .npz per identity model); None keeps them in memory
    gallery_dir: str | None = None
    # require this key in the X-API-Key header (or Authorization: Bearer); None disables auth
    api_key: str | None = None
    # model loading, unloading and gallery changes need this key when set (else api_key)
    admin_key: str | None = None
    # scoped multi-key RBAC map: {"secret-key": {"id": "svc-kyc", "scopes": ["detect", "read"], "tenant": "acme"}}
    api_keys: dict[str, dict] = field(default_factory=dict)
    # structured JSONL audit log path (None logs to forensix.audit logger only)
    audit_log_path: str | None = None
    # default HMAC-SHA256 signing secret for async detection webhooks (overridable per request)
    webhook_secret: str | None = None
    # optional HMAC-SHA256 signing secret for cryptographic forensic dossiers (POST /v1/dossier)
    dossier_signing_key: str | None = None
    # automatically enqueue uncertain / conflict policy verdicts into the HITL review queue
    auto_enqueue_review: bool = False
    # allow fetching/delivering to private/loopback IPs (keep False in production to prevent SSRF)
    allow_private_urls: bool = False
    url_fetch_timeout_s: float = 60.0
    max_async_detect_workers: int = 4
    # allowed CORS origins (empty disables CORS headers); e.g. ["https://app.example.com"]
    cors_origins: list[str] = field(default_factory=list)
    tmp_dir: str | None = None
    # benchmark result JSONs shown in the UI (files with a "models" dict, e.g. from scripts/eval_*.py);
    # None: the repo's results/ folder if present; "" disables
    benchmarks_dir: str | None = None
    # serve the web manager at /ui
    ui: bool = True
    # GET /v1/leaderboard without an API key (it's benchmark results, meant to be published)
    public_leaderboard: bool = True
    # serve endpoints that change shared state (datasets, calibrations, identity galleries). Turn off on
    # horizontally scaled inference replicas and let one manager instance own those writes; replicas
    # still pick up activated calibrations and gallery changes from the shared calibration_dir/gallery_dir
    admin_endpoints: bool = True
    # Prometheus metrics at /metrics (aggregate counters only, no media or keys)
    metrics: bool = True
    # require API/admin auth on /metrics when auth is enabled (off by default for internal Prometheus scrapes)
    metrics_auth: bool = False
    # versioned models (forensix.modelhub): "hf://org/repo" or a registry folder. Models without an
    # explicit weights[...] entry load the stage below (weights, calibration and reference profile)
    model_hub: str | None = None
    hub_stage: str = "production"
    # distribution monitoring (forensix.monitoring): every prediction is recorded in this SQLite store
    # with its media features, the detector's embedding and a novelty p-value against the model's
    # reference profile. None disables monitoring
    monitor_db: str | None = None
    # reference profiles: {"commfor": "refs/commfor.npz"}, and/or a folder of <model>.npz files
    # (a model_hub version's own reference is used when neither has one)
    monitor_references: dict[str, str] = field(default_factory=dict)
    monitor_reference_dir: str | None = None
    # keep the files of out-of-distribution inputs here (named by SHA-256) so analysts can label them
    # for the next retraining; None keeps no media
    monitor_keep_media_dir: str | None = None
    # store the detector's embedding with each prediction (~1-2 KB each; needed for embedding drift tests)
    monitor_embeddings: bool = True
    # a model without a reference profile gets one from its first N predictions, saved in
    # monitor_bootstrap_dir (default: "references" next to monitor_db), so novelty and drift checks start
    # on their own. A configured or model-hub reference always takes precedence. 0 disables
    monitor_bootstrap_n: int = 500
    monitor_bootstrap_dir: str | None = None
    # probability-aware heads for voice detectors (forensix.probabilistic): {"aasist-l": "heads/aasist-l.zip"}. The head
    # decides (calibrated fake_prob) and each result gains details["uncertainty"]: the conformal
    # prediction set, distance p-values and a trust level. hub_probabilistic uses a model_hub version's
    # head when it has one
    probabilistic: dict[str, str] = field(default_factory=dict)
    hub_probabilistic: bool = False

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> "ServerConfig":
        """Defaults < JSON file < ``FORENSIX_SERVER_*`` environment variables < ``overrides``."""
        values: dict = {}
        if path:
            values.update(json.loads(Path(path).read_text()))
        for f in fields(cls):
            env = os.environ.get(f"FORENSIX_SERVER_{f.name.upper()}")
            if env is not None:
                values[f.name] = _parse_env(env, f.type)
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown server settings: {sorted(unknown)}")
        return cls(**values)


def _parse_env(value: str, type_) -> object:
    text = str(type_)
    if text.startswith(("list", "dict")):
        if text.startswith("list") and not value.lstrip().startswith("["):
            return [v for v in re.split(r"[,\s]+", value) if v]  # "a,b" or "a b"
        return json.loads(value)
    if type_ is bool:
        return value.lower() in {"1", "true", "yes", "on"}
    if type_ is int:
        return int(value)
    if type_ is float:
        return float(value)
    return value
