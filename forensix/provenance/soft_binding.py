"""Perceptual hashing and durable soft-binding store (C2PA Durable Credentials & near-duplicate lookup).

Social platforms routinely strip C2PA headers and re-encode uploads. Soft bindings
compute a 64-bit perceptual fingerprint that survives JPEG/H.264 recompression,
resizing, and channel noise:

- **Images**: 64-bit 2D DCT-II perceptual hash (pHash) over a 32×32 grayscale grid
  (low-frequency 8×8 AC coefficients thresholded at their median).
- **Audio**: 64-bit log-Mel spectral energy difference fingerprint over 16 kHz mono PCM.

``SoftBindingStore`` indexes known assets (and optionally their original C2PA manifest
or ground-truth real/fake verdict) in SQLite and recovers near-matches within a
configurable Hamming distance.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.fft import dctn

from forensix.audio.io import load_audio
from forensix.image.io import ImageInput, load_image


def image_phash(image: ImageInput) -> int:
    """64-bit 2D DCT perceptual hash of an image (survives JPEG, resize, mild noise)."""
    pil = load_image(image).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32)
    dct = dctn(arr, type=2, norm="ortho")
    low = dct[:8, :8].copy()
    # Exclude DC coefficient (0, 0) from median so brightness shifts don't flip all bits
    ac = low.ravel()[1:]
    med = float(np.median(ac))
    bits = (low.ravel() > med).astype(np.uint64)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | b
    return int(val)


def audio_phash(audio, sample_rate: int | None = None) -> int:
    """64-bit 2D DCT perceptual hash over a 32×32 speech-band (80–4000 Hz) log-spectrogram.

    Uses a -40 dB floor relative to the clip's peak power so quiet/silent bands do not
    flip bits under background noise, telephony codecs, or re-encoding.
    """
    x = load_audio(audio, 16000, sample_rate)[: 16000 * 10]
    if len(x) < 1024:
        x = np.pad(x, (0, 1024 - len(x)))
    n_frames, n_bands = 32, 32
    frame_len = max(256, min(1024, len(x) // n_frames * 2))
    starts = np.linspace(0, max(0, len(x) - frame_len), n_frames, dtype=int)
    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / 16000.0)
    # 32 log-spaced speech bands between 80 Hz and 4000 Hz
    band_edges = np.geomspace(80.0, 4000.0, n_bands + 1)
    band_masks = [
        (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
        for b in range(n_bands)
    ]
    spec = np.zeros((n_frames, n_bands), dtype=np.float32)
    for i, s in enumerate(starts):
        seg = x[s : s + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        power = np.abs(np.fft.rfft(seg * win)) ** 2
        for b, mask in enumerate(band_masks):
            spec[i, b] = float(power[mask].mean()) if mask.any() else 0.0
    # Dynamic-range floor (-40 dB below peak) prevents noise-floor bit flips
    peak = float(spec.max()) + 1e-12
    spec_db = 10.0 * np.log10(np.maximum(spec, peak * 1e-4) / peak)
    dct = dctn(spec_db, type=2, norm="ortho")
    low = dct[:8, :8]
    med = float(np.median(low.ravel()[1:]))
    bits = (low.ravel() > med).astype(np.uint64)
    val = np.uint64(0)
    for bit in bits:
        val = (val << np.uint64(1)) | bit
    return int(val)


def hamming_distance(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def phash_hex(val: int) -> str:
    return f"{val & ((1 << 64) - 1):016x}"


def compute_phash(path: str | Path, kind: str | None = None) -> tuple[str, int]:
    """Compute ``(kind, phash_int)`` for an image, video (middle frame), or audio file."""
    from forensix.provenance.evidence import media_kind

    k = kind or media_kind(path)
    if k == "image":
        return "image", image_phash(path)
    if k == "video":
        from forensix.video.io import read_frames

        frames, _ = read_frames(path, 3)
        return "video", image_phash(frames[len(frames) // 2])
    if k == "audio":
        return "audio", audio_phash(path)
    raise ValueError(f"Unsupported media kind for perceptual hashing: {k!r}")


class SoftBindingStore:
    """SQLite-backed perceptual-hash and C2PA soft-binding registry."""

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
                CREATE TABLE IF NOT EXISTS bindings (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    phash_hex TEXT NOT NULL,
                    sha256 TEXT,
                    label TEXT,
                    source TEXT,
                    c2pa_json TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_bindings_kind ON bindings(kind);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_bindings_sha256 ON bindings(sha256);")
            self._conn.commit()

    def register(
        self,
        *,
        kind: str,
        phash: int,
        sha256: str | None = None,
        label: str | None = None,
        source: str | None = None,
        c2pa_manifest: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry_id = uuid.uuid4().hex[:16]
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        p_hex = phash_hex(phash)
        with self._lock:
            self._conn.execute(
                "INSERT INTO bindings (id, kind, phash_hex, sha256, label, source, c2pa_json, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry_id,
                    kind,
                    p_hex,
                    sha256,
                    label,
                    source,
                    json.dumps(c2pa_manifest) if c2pa_manifest is not None else None,
                    json.dumps(metadata or {}),
                    created,
                ),
            )
            self._conn.commit()
        return {
            "id": entry_id,
            "kind": kind,
            "phash": p_hex,
            "sha256": sha256,
            "label": label,
            "source": source,
            "has_c2pa": c2pa_manifest is not None,
            "metadata": metadata or {},
            "created_at": created,
        }

    def register_file(
        self,
        path: str | Path,
        *,
        label: str | None = None,
        source: str | None = None,
        c2pa_manifest: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = Path(path)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        kind, ph = compute_phash(p)
        return self.register(
            kind=kind, phash=ph, sha256=h, label=label, source=source or p.name,
            c2pa_manifest=c2pa_manifest, metadata=metadata,
        )

    def lookup(
        self,
        *,
        kind: str,
        phash: int,
        sha256: str | None = None,
        max_distance: int = 10,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find exact SHA-256 or near-duplicate perceptual-hash matches within ``max_distance`` bits."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM bindings WHERE kind = ?", (kind,)
            ).fetchall()
        matches: list[dict[str, Any]] = []
        for r in rows:
            dist = hamming_distance(phash, int(r["phash_hex"], 16))
            exact = bool(sha256 and r["sha256"] == sha256)
            if exact or dist <= max_distance:
                matches.append({
                    "id": r["id"],
                    "kind": r["kind"],
                    "phash": r["phash_hex"],
                    "sha256": r["sha256"],
                    "exact_sha256": exact,
                    "hamming_distance": 0 if exact else dist,
                    "similarity": round(1.0 - (0 if exact else dist) / 64.0, 4),
                    "label": r["label"],
                    "source": r["source"],
                    "c2pa_manifest": json.loads(r["c2pa_json"]) if r["c2pa_json"] else None,
                    "metadata": json.loads(r["metadata_json"]) if r["metadata_json"] else {},
                    "created_at": r["created_at"],
                })
        matches.sort(key=lambda m: (not m["exact_sha256"], m["hamming_distance"], m["created_at"]))
        return matches[:limit]

    def lookup_file(self, path: str | Path, *, max_distance: int = 10, limit: int = 5) -> dict[str, Any]:
        p = Path(path)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        kind, ph = compute_phash(p)
        matches = self.lookup(kind=kind, phash=ph, sha256=h, max_distance=max_distance, limit=limit)
        return {"kind": kind, "phash": phash_hex(ph), "sha256": h, "matches": matches}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
