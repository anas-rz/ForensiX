"""Real-time WebSocket streaming detection for live audio calls and video feeds.

Supports:
- ``AudioStreamSession``: sliding-window 16 kHz mono PCM inference over raw
  ``int16`` or ``float32`` binary frames (call centers, VoIP, live voice KYC).
- ``VideoStreamSession``: real-time JPEG/PNG binary frame scoring with rolling
  EMA risk and policy verdicts (video conferencing, live selfie KYC).

Every inference runs directly on in-memory NumPy arrays—no temporary files on disk.
"""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
from PIL import Image

from forensix.audio.io import resample
from forensix.policy import evaluate_policy


class AudioStreamSession:
    """Sliding-window real-time audio deepfake scoring session."""

    def __init__(
        self,
        manager,
        models: list[str],
        *,
        sample_rate: int = 16000,
        encoding: str = "pcm_s16le",
        window_s: float = 2.0,
        hop_s: float = 0.5,
        min_window_s: float = 1.0,
        ema_alpha: float = 0.35,
        policy: str | None = None,
    ):
        if encoding not in ("pcm_s16le", "pcm_f32le"):
            raise ValueError(f"Unsupported encoding {encoding!r}; use 'pcm_s16le' or 'pcm_f32le'")
        self.manager = manager
        self.models = models
        self.input_sr = int(sample_rate)
        self.target_sr = 16000
        self.encoding = encoding
        self.window_samples = max(1600, int(round(window_s * self.target_sr)))
        self.hop_samples = max(400, int(round(hop_s * self.target_sr)))
        self.min_samples = max(800, int(round(min_window_s * self.target_sr)))
        self.ema_alpha = float(ema_alpha)
        self.policy = policy

        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_score = 0
        self._total_samples = 0
        self._chunk_idx = 0
        self._ema_risk: float | None = None

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_score = 0
        self._total_samples = 0
        self._chunk_idx = 0
        self._ema_risk = None

    def _decode_chunk(self, raw: bytes) -> np.ndarray:
        if not raw:
            return np.zeros(0, dtype=np.float32)
        if self.encoding == "pcm_s16le":
            usable = len(raw) - (len(raw) % 2)
            if usable <= 0:
                return np.zeros(0, dtype=np.float32)
            x = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
        else:
            usable = len(raw) - (len(raw) % 4)
            if usable <= 0:
                return np.zeros(0, dtype=np.float32)
            x = np.frombuffer(raw[:usable], dtype="<f4").copy()
        if self.input_sr != self.target_sr and x.size > 0:
            x = resample(x, self.input_sr, self.target_sr)
        return x

    def push(self, raw: bytes) -> list[dict[str, Any]]:
        """Append raw PCM audio bytes and return 0 or more window scoring events."""
        x = self._decode_chunk(raw)
        if x.size == 0:
            return []
        self._buffer = np.concatenate([self._buffer, x])
        if len(self._buffer) > self.window_samples:
            self._buffer = self._buffer[-self.window_samples :]
        self._samples_since_score += x.size
        self._total_samples += x.size

        events: list[dict[str, Any]] = []
        if len(self._buffer) >= self.min_samples and self._samples_since_score >= self.hop_samples:
            self._samples_since_score = 0
            events.append(self.score_window())
        return events

    def flush(self) -> dict[str, Any] | None:
        """Score whatever audio is currently buffered (if non-empty)."""
        if len(self._buffer) == 0:
            return None
        self._samples_since_score = 0
        return self.score_window()

    def score_window(self) -> dict[str, Any]:
        """Run all configured audio detectors directly on the current sliding window."""
        self._chunk_idx += 1
        t0 = time.perf_counter()
        window = self._buffer.copy()
        results: dict[str, dict[str, Any]] = {}
        scores: list[float] = []

        for name in self.models:
            entry = self.manager.get(name)
            m_start = time.perf_counter()
            try:
                if entry.batcher is not None:
                    pred = entry.batcher.submit(window).result()
                else:
                    with entry.lock:
                        pred = entry.detector.predict(window, sample_rate=self.target_sr)
                elapsed_s = time.perf_counter() - m_start
                with entry.stats_lock:
                    entry.calls += 1
                    entry.busy_seconds += elapsed_s
                    entry.observe_latency(elapsed_s)
                thr = self.manager.config.thresholds.get(name, pred.threshold)
                prob = float(pred.fake_prob)
                scores.append(prob)
                results[name] = {
                    "status": "ok",
                    "family": entry.family,
                    "score": round(prob, 4),
                    "score_type": pred.score_type,
                    "threshold": thr,
                    "label": None if thr is None else ("fake" if prob >= thr else "real"),
                    "seconds": round(elapsed_s, 4),
                }
            except Exception as e:
                with entry.stats_lock:
                    entry.calls += 1
                    entry.errors += 1
                results[name] = {"status": "error", "family": entry.family, "error": str(e)[:300]}

        peak = max(scores) if scores else None
        if peak is not None:
            self._ema_risk = peak if self._ema_risk is None else (
                self.ema_alpha * peak + (1.0 - self.ema_alpha) * self._ema_risk
            )

        event: dict[str, Any] = {
            "event": "score",
            "chunk": self._chunk_idx,
            "stream_time_s": round(self._total_samples / self.target_sr, 3),
            "window_s": round(len(window) / self.target_sr, 3),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ema_risk": round(self._ema_risk, 4) if self._ema_risk is not None else None,
            "results": results,
        }
        if self.policy:
            event["verdict"] = evaluate_policy(results, self.policy)
        return event


class VideoStreamSession:
    """Real-time frame-by-frame image/video deepfake scoring session over WebSocket."""

    def __init__(
        self,
        manager,
        models: list[str],
        *,
        sample_every: int = 1,
        ema_alpha: float = 0.35,
        policy: str | None = None,
        max_image_pixels: int = 89_478_485,
    ):
        self.manager = manager
        self.models = models
        self.sample_every = max(1, int(sample_every))
        self.ema_alpha = float(ema_alpha)
        self.policy = policy
        self.max_image_pixels = max_image_pixels
        self._frame_idx = 0
        self._ema_risk: float | None = None

    def reset(self) -> None:
        self._frame_idx = 0
        self._ema_risk = None

    def push_frame(self, raw_image_bytes: bytes) -> dict[str, Any] | None:
        """Decode one JPEG/PNG frame in memory and score it (respecting ``sample_every``)."""
        self._frame_idx += 1
        if (self._frame_idx - 1) % self.sample_every != 0:
            return None
        t0 = time.perf_counter()
        with Image.open(io.BytesIO(raw_image_bytes)) as img:
            if self.max_image_pixels and img.width * img.height > self.max_image_pixels:
                raise ValueError(f"Frame exceeds pixel limit ({img.width}x{img.height})")
            rgb = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))

        results: dict[str, dict[str, Any]] = {}
        scores: list[float] = []
        for name in self.models:
            entry = self.manager.get(name)
            m_start = time.perf_counter()
            try:
                if entry.batcher is not None:
                    pred = entry.batcher.submit(rgb).result()
                else:
                    with entry.lock:
                        pred = entry.detector.predict(rgb)
                elapsed_s = time.perf_counter() - m_start
                with entry.stats_lock:
                    entry.calls += 1
                    entry.busy_seconds += elapsed_s
                    entry.observe_latency(elapsed_s)
                thr = self.manager.config.thresholds.get(name, pred.threshold)
                prob = float(pred.fake_prob)
                if pred.score_type == "probability":
                    scores.append(prob)
                results[name] = {
                    "status": "ok",
                    "family": entry.family,
                    "score": round(prob, 4),
                    "score_type": pred.score_type,
                    "threshold": thr,
                    "label": None if thr is None else ("fake" if prob >= thr else "real"),
                    "seconds": round(elapsed_s, 4),
                }
            except Exception as e:
                with entry.stats_lock:
                    entry.calls += 1
                    entry.errors += 1
                results[name] = {"status": "error", "family": entry.family, "error": str(e)[:300]}

        peak = max(scores) if scores else None
        if peak is not None:
            self._ema_risk = peak if self._ema_risk is None else (
                self.ema_alpha * peak + (1.0 - self.ema_alpha) * self._ema_risk
            )

        event: dict[str, Any] = {
            "event": "frame_score",
            "frame": self._frame_idx,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ema_risk": round(self._ema_risk, 4) if self._ema_risk is not None else None,
            "results": results,
        }
        if self.policy:
            event["verdict"] = evaluate_policy(results, self.policy)
        return event
