"""Social-media laundering and post-processing robustness benchmark suite.

Real-world uploads rarely arrive uncompressed: platforms re-encode with JPEG/H.264,
resize, crop, apply telephony codecs, or add noise. This module supplies deterministic
laundering transforms for images, audio and video, and evaluates any ForensiX detector's
accuracy and AUC retention across them.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter
from scipy.signal import butter, filtfilt, resample_poly

from forensix.audio.io import load_audio
from forensix.image.io import ImageInput, load_image
from forensix.metrics import binary_summary, compute_eer

IMAGE_TRANSFORMS: tuple[str, ...] = (
    "clean",
    "jpeg_q75",
    "jpeg_q50",
    "jpeg_q30",
    "resize_0.5x",
    "crop_80pct",
    "gaussian_blur",
    "gaussian_noise",
    "whatsapp_sim",
)

AUDIO_TRANSFORMS: tuple[str, ...] = (
    "clean",
    "resample_8k",
    "lowpass_3400hz",
    "noise_20db",
    "noise_10db",
    "speed_0.95x",
    "speed_1.05x",
    "telephony_sim",
)

VIDEO_TRANSFORMS: tuple[str, ...] = (
    "clean",
    "h264_crf28",
    "h264_crf36",
    "scale_480p",
    "fps_15",
)


# -- Image Laundering -------------------------------------------------------------------------

def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def launder_image(image: ImageInput, transform: str, seed: int = 0) -> Image.Image:
    """Apply a named social-media / post-processing degradation to an image."""
    img = load_image(image)
    w, h = img.size
    if transform == "clean":
        return img
    if transform == "jpeg_q75":
        return _jpeg_roundtrip(img, 75)
    if transform == "jpeg_q50":
        return _jpeg_roundtrip(img, 50)
    if transform == "jpeg_q30":
        return _jpeg_roundtrip(img, 30)
    if transform == "resize_0.5x":
        small = img.resize((max(8, w // 2), max(8, h // 2)), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)
    if transform == "crop_80pct":
        dx, dy = int(w * 0.1), int(h * 0.1)
        cropped = img.crop((dx, dy, max(dx + 8, w - dx), max(dy + 8, h - dy)))
        return cropped.resize((w, h), Image.Resampling.BILINEAR)
    if transform == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.2))
    if transform == "gaussian_noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 8.0, size=(h, w, 3)).astype(np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    if transform == "whatsapp_sim":
        # Typical mobile messaging pipeline: downscale to <=1280px, slight blur, JPEG Q65
        scale = min(1.0, 1280.0 / max(w, h))
        resized = img.resize((max(8, int(round(w * scale))), max(8, int(round(h * scale)))), Image.Resampling.BILINEAR)
        return _jpeg_roundtrip(resized, 65)
    raise ValueError(f"Unknown image transform {transform!r}. Available: {', '.join(IMAGE_TRANSFORMS)}")


# -- Audio Laundering -------------------------------------------------------------------------

def _add_snr_noise(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(x ** 2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype(np.float32)
    return np.clip(x + noise, -1.0, 1.0).astype(np.float32)


def _lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.95, cutoff_hz / nyq)
    b, a = butter(4, wn, btype="low")
    return filtfilt(b, a, x).astype(np.float32)


def launder_audio(waveform: np.ndarray, sr: int, transform: str, seed: int = 0) -> tuple[np.ndarray, int]:
    """Apply a named telephony / channel degradation to a mono float32 waveform."""
    x = np.asarray(waveform, dtype=np.float32)
    if transform == "clean":
        return x, sr
    if transform == "resample_8k":
        down = resample_poly(x, 1, max(1, sr // 8000)).astype(np.float32)
        up = resample_poly(down, max(1, sr // 8000), 1).astype(np.float32)
        return up[: len(x)], sr
    if transform == "lowpass_3400hz":
        return _lowpass(x, sr, 3400.0), sr
    if transform == "noise_20db":
        return _add_snr_noise(x, 20.0, seed), sr
    if transform == "noise_10db":
        return _add_snr_noise(x, 10.0, seed), sr
    if transform == "speed_0.95x":
        return resample_poly(x, 20, 19).astype(np.float32), sr
    if transform == "speed_1.05x":
        return resample_poly(x, 20, 21).astype(np.float32), sr
    if transform == "telephony_sim":
        # PSTN / G.711-like channel: 300-3400 Hz bandlimit, 8 kHz down/up, mu-law-like 8-bit quantization + 20 dB noise
        y = _lowpass(x, sr, 3400.0)
        y = _add_snr_noise(y, 20.0, seed)
        mu = 255.0
        comp = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
        quant = np.round(comp * 127.0) / 127.0
        exp = np.sign(quant) * (np.expm1(np.abs(quant) * np.log1p(mu)) / mu)
        return exp.astype(np.float32), sr
    raise ValueError(f"Unknown audio transform {transform!r}. Available: {', '.join(AUDIO_TRANSFORMS)}")


# -- Video Laundering -------------------------------------------------------------------------

def launder_video(path: str | Path, transform: str, out_path: Path) -> Path:
    """Apply an ffmpeg video recompression / social-media degradation."""
    src = Path(path)
    if transform == "clean":
        return src
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Video laundering transforms require ffmpeg")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src)]
    if transform == "h264_crf28":
        cmd += ["-c:v", "libx264", "-crf", "28", "-c:a", "aac", "-b:a", "128k"]
    elif transform == "h264_crf36":
        cmd += ["-c:v", "libx264", "-crf", "36", "-c:a", "aac", "-b:a", "64k"]
    elif transform == "scale_480p":
        cmd += ["-vf", "scale=-2:'min(480,ih)'", "-c:v", "libx264", "-crf", "26", "-c:a", "aac", "-b:a", "128k"]
    elif transform == "fps_15":
        cmd += ["-vf", "fps=15", "-c:v", "libx264", "-crf", "26", "-c:a", "aac", "-b:a", "128k"]
    else:
        raise ValueError(f"Unknown video transform {transform!r}. Available: {', '.join(VIDEO_TRANSFORMS)}")
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True, timeout=300, capture_output=True)
    return out_path


# -- Robustness Evaluator ---------------------------------------------------------------------

def _infer_modality(detector, sample) -> str:
    if hasattr(detector, "sample_rate"):
        return "audio"
    if isinstance(sample, (Image.Image, np.ndarray)):
        return "audio" if isinstance(sample, np.ndarray) and sample.ndim == 1 else "image"
    suffix = Path(str(sample)).suffix.lower()
    if suffix in {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}:
        return "audio"
    if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        return "video"
    return "image"


def evaluate_robustness(
    detector,
    real_media: Sequence,
    fake_media: Sequence,
    *,
    modality: str = "auto",
    transforms: Sequence[str] | None = None,
    threshold: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a ForensiX detector across standardized laundering transforms.

    Returns a structured report with per-transform ``auc``, ``eer``, ``balanced_acc``,
    ``delta_auc`` vs clean, and overall ``retention_ratio``.
    """
    if not real_media or not fake_media:
        raise ValueError("Need at least one real and one fake item")
    mod = _infer_modality(detector, real_media[0]) if modality == "auto" else modality
    default_map = {"image": IMAGE_TRANSFORMS, "audio": AUDIO_TRANSFORMS, "video": VIDEO_TRANSFORMS}
    if mod not in default_map:
        raise ValueError(f"Unsupported modality {mod!r}")
    chosen = list(transforms) if transforms is not None else list(default_map[mod])
    thr = getattr(detector, "threshold", 0.5) if threshold is None else threshold

    # Preload audio waveforms once when modality == "audio"
    sr = int(getattr(detector, "sample_rate", 16000))
    real_loaded = [load_audio(x, sr) if not isinstance(x, np.ndarray) else np.asarray(x, np.float32) for x in real_media] if mod == "audio" else list(real_media)
    fake_loaded = [load_audio(x, sr) if not isinstance(x, np.ndarray) else np.asarray(x, np.float32) for x in fake_media] if mod == "audio" else list(fake_media)

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="forensix-robust-") as tmp:
        tmp_dir = Path(tmp)
        for t_idx, name in enumerate(chosen):
            t0 = time.perf_counter()
            if mod == "image":
                r_in = [launder_image(x, name, seed=seed + i) for i, x in enumerate(real_loaded)]
                f_in = [launder_image(x, name, seed=seed + 10_000 + i) for i, x in enumerate(fake_loaded)]
                r_scores = [float(p.fake_prob) for p in detector.predict_batch(r_in)]
                f_scores = [float(p.fake_prob) for p in detector.predict_batch(f_in)]
            elif mod == "audio":
                r_in = [launder_audio(x, sr, name, seed=seed + i)[0] for i, x in enumerate(real_loaded)]
                f_in = [launder_audio(x, sr, name, seed=seed + 10_000 + i)[0] for i, x in enumerate(fake_loaded)]
                r_scores = [float(p.fake_prob) for p in detector.predict_batch(r_in, sample_rate=sr)]
                f_scores = [float(p.fake_prob) for p in detector.predict_batch(f_in, sample_rate=sr)]
            else:
                r_in = [launder_video(x, name, tmp_dir / f"{t_idx}_r_{i}.mp4") for i, x in enumerate(real_loaded)]
                f_in = [launder_video(x, name, tmp_dir / f"{t_idx}_f_{i}.mp4") for i, x in enumerate(fake_loaded)]
                r_scores = [float(detector.predict(p).fake_prob) for p in r_in]
                f_scores = [float(detector.predict(p).fake_prob) for p in f_in]

            summary = binary_summary(f_scores, r_scores, threshold=thr)
            eer, _ = compute_eer(np.asarray(f_scores), np.asarray(r_scores))
            results[name] = {
                **summary,
                "eer": round(float(eer), 4),
                "seconds": round(time.perf_counter() - t0, 3),
            }

    clean_auc = results.get("clean", {}).get("auc")
    degraded_aucs = []
    for name, m in results.items():
        if clean_auc is not None:
            m["delta_auc"] = round(float(m["auc"] - clean_auc), 4)
        if name != "clean":
            degraded_aucs.append(float(m["auc"]))

    mean_deg = round(float(np.mean(degraded_aucs)), 4) if degraded_aucs else clean_auc
    retention = round(float(mean_deg / clean_auc), 4) if (clean_auc and mean_deg is not None and clean_auc > 0) else None
    return {
        "model": getattr(detector, "name", "detector"),
        "modality": mod,
        "threshold": thr,
        "n_real": len(real_media),
        "n_fake": len(fake_media),
        "clean_auc": clean_auc,
        "mean_degraded_auc": mean_deg,
        "retention_ratio": retention,
        "transforms": results,
    }


def robustness_to_markdown(report: dict[str, Any]) -> str:
    """Format a robustness report as a clean Markdown table."""
    lines = [
        f"## Robustness Matrix: `{report['model']}` ({report['modality']})",
        f"Items: {report['n_real']} real, {report['n_fake']} fake · "
        f"Clean AUC: **{report.get('clean_auc')}** · "
        f"Mean Degraded AUC: **{report.get('mean_degraded_auc')}** · "
        f"Retention: **{report.get('retention_ratio')}**",
        "",
        "| Transform | AUC | Δ AUC | EER | Real Acc | Fake Acc | Balanced Acc |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["transforms"].items():
        delta = f"{m['delta_auc']:+.4f}" if "delta_auc" in m else "—"
        ra = f"{m['real_acc']:.1%}" if "real_acc" in m else "—"
        fa = f"{m['fake_acc']:.1%}" if "fake_acc" in m else "—"
        ba = f"{m['balanced_acc']:.1%}" if "balanced_acc" in m else "—"
        lines.append(f"| `{name}` | {m['auc']:.4f} | {delta} | {m['eer']:.1%} | {ra} | {fa} | {ba} |")
    return "\n".join(lines) + "\n"
