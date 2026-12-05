"""Per-input features for distribution monitoring: statistical (from the media) and learned (from the model).

**Statistical features** describe the media without any model, so they keep their meaning when a
detector is retrained: resolution, brightness, sharpness, high-frequency energy, sensor-noise level and
JPEG quality for images; duration, loudness, clipping, silence, spectral shape and bandwidth for audio;
frame rate, resolution and duration plus the image features of a few frames for video. A new phone, a
new codec, a messenger that resamples voice notes to 8 kHz or a generator that renders softer textures
all move some of them. Each extractor is cheap (tens of milliseconds) and returns a flat dict of floats.

**Learned features** are the detector's own view of the input: the activations that enter its output
layer (the penultimate embedding), captured with a forward hook while the detector scores the input, so
they cost nothing extra. Inputs far from the training data in this space are where a detector's score
is least trustworthy (Lee et al., 2018, "A Simple Unified Framework for Detecting Out-of-Distribution
Samples and Adversarial Attacks").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

IMAGE_FEATURES = ("width", "height", "log_pixels", "aspect", "luma_mean", "luma_std", "saturation",
                  "sharpness", "high_freq", "noise", "jpeg_quality", "bytes_per_pixel")
AUDIO_FEATURES = ("duration", "native_rate", "rms_db", "peak", "clipping", "silence", "zcr",
                  "centroid", "rolloff", "flatness", "band_4k", "band_6k")
VIDEO_FEATURES = ("fps", "width", "height", "duration", "luma_mean", "luma_std", "saturation",
                  "sharpness", "high_freq", "noise", "temporal_diff")
FEATURES = {"image": IMAGE_FEATURES, "audio": AUDIO_FEATURES, "video": VIDEO_FEATURES}


def modality_of(media) -> str | None:
    """``image``, ``audio`` or ``video`` from a path's suffix or an array's shape; None if unknown."""
    if isinstance(media, (str, Path)):
        s = Path(media).suffix.lower()
        return ("image" if s in IMAGE_SUFFIXES else "audio" if s in AUDIO_SUFFIXES
                else "video" if s in VIDEO_SUFFIXES else None)
    if isinstance(media, np.ndarray):
        return "audio" if media.ndim == 1 else "image" if media.ndim == 3 else None
    return "image" if hasattr(media, "convert") else None   # a PIL image


# -- images ---------------------------------------------------------------------------------------

def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _pixel_stats(rgb: np.ndarray) -> dict[str, float]:
    """Image statistics on a centre crop of at most 512 px, so a 48 MP photo costs as much as a thumbnail."""
    h, w = rgb.shape[:2]
    c = 512
    y0, x0 = max(0, (h - c) // 2), max(0, (w - c) // 2)
    x = rgb[y0 : y0 + c, x0 : x0 + c].astype(np.float32) / 255.0
    y = _luma(x)
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    lap = (-4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:])
    # high-frequency share of the spectrum: generators and heavy compression both change it
    spec = np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean()))) ** 2
    fy, fx = np.meshgrid(np.linspace(-1, 1, y.shape[0]), np.linspace(-1, 1, y.shape[1]), indexing="ij")
    radius = np.sqrt(fx**2 + fy**2)
    high = float(spec[radius > 0.5].sum() / max(spec.sum(), 1e-12))
    # sensor-noise level: residual after a 3x3 median filter, robust (MAD) so edges don't dominate
    pad = np.pad(y, 1, mode="edge")
    stack = np.stack([pad[i : i + y.shape[0], j : j + y.shape[1]] for i in range(3) for j in range(3)])
    resid = y - np.median(stack, axis=0)
    noise = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    return {"luma_mean": float(y.mean()), "luma_std": float(y.std()), "saturation": float(sat.mean()),
            "sharpness": float(np.log10(lap.var() + 1e-8)), "high_freq": high, "noise": noise}


def _jpeg_quality(img) -> float:
    """Estimated JPEG quality (1-100) from the luminance quantization table; 100 for lossless formats."""
    tables = getattr(img, "quantization", None)
    if not tables:
        return 100.0
    q = np.asarray(tables[min(tables)], np.float64)
    mean = float(q.mean())   # the IJG scaling: mean of table 0 is ~57.6 at quality 50
    scale = mean / 57.625 * 100
    return float(np.clip(200 - scale if scale <= 100 else 5000 / scale, 1, 100) if scale > 0 else 100)


def image_features(media) -> dict[str, float]:
    from PIL import Image

    nbytes = None
    if isinstance(media, (str, Path)):
        nbytes = Path(media).stat().st_size
        img = Image.open(media)
        quality = _jpeg_quality(img)
        img = img.convert("RGB")
    elif isinstance(media, np.ndarray):
        img, quality = Image.fromarray(media.astype(np.uint8)), float("nan")
    else:
        img, quality = media, _jpeg_quality(media)
        img = img.convert("RGB")
    w, h = img.size
    out = {"width": float(w), "height": float(h), "log_pixels": float(np.log10(w * h)),
           "aspect": float(w / h), "jpeg_quality": quality,
           "bytes_per_pixel": float(nbytes / (w * h)) if nbytes else float("nan")}
    out.update(_pixel_stats(np.asarray(img)))
    return out


# -- audio ----------------------------------------------------------------------------------------

def audio_features(media, sample_rate: int | None = None) -> dict[str, float]:
    from forensix.audio.io import load_audio

    """Audio statistics at 16 kHz. A waveform array without ``sample_rate`` is taken to be 16 kHz
    (the server passes decoded 16 kHz audio)."""
    sr = 16000
    native = float(sample_rate) if sample_rate else float("nan")
    if isinstance(media, (str, Path)):
        try:
            import soundfile as sf

            native = float(sf.info(str(media)).samplerate)
        except Exception:
            pass
    x = load_audio(media, sr, sample_rate or (sr if isinstance(media, np.ndarray) else None))
    if x.size == 0:
        raise ValueError("empty audio")
    frame = 512
    n = max(1, x.size // frame)
    frames = x[: n * frame].reshape(n, frame) if x.size >= frame else x[None]
    energy = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    loud = 20 * np.log10(energy + 1e-12)
    spec = np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(frames.shape[1], 1 / sr)
    power = spec.sum(axis=1) + 1e-12
    voiced = loud > loud.max() - 40   # spectral shape over the frames that carry sound
    s = spec[voiced] if voiced.any() else spec
    p = s.sum(axis=0) + 1e-12
    cum = np.cumsum(p) / p.sum()
    return {
        "duration": float(x.size / sr), "native_rate": native,
        "rms_db": float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)),
        "peak": float(np.max(np.abs(x))), "clipping": float(np.mean(np.abs(x) > 0.99)),
        "silence": float(np.mean(loud < loud.max() - 40)),
        "zcr": float(np.mean(np.abs(np.diff(np.sign(x))) > 0)),
        "centroid": float((freqs * p).sum() / p.sum()),
        "rolloff": float(freqs[np.searchsorted(cum, 0.95)]),
        "flatness": float(np.mean(np.exp(np.mean(np.log(s + 1e-12), axis=1)) / (np.mean(s, axis=1) + 1e-12))),
        "band_4k": float((spec[:, freqs > 4000].sum(axis=1) / power).mean()),
        "band_6k": float((spec[:, freqs > 6000].sum(axis=1) / power).mean()),
    }


# -- video ----------------------------------------------------------------------------------------

def video_features(media, frames: int = 4) -> dict[str, float]:
    import cv2

    from forensix.video.io import read_frames

    cap = cv2.VideoCapture(str(media))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    w, h = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    imgs, _ = read_frames(media, frames)
    stats = [_pixel_stats(np.asarray(f)) for f in imgs]
    out = {"fps": fps, "width": w, "height": h, "duration": count / fps if fps else float("nan")}
    for k in ("luma_mean", "luma_std", "saturation", "sharpness", "high_freq", "noise"):
        out[k] = float(np.mean([s[k] for s in stats])) if stats else float("nan")
    lum = [_luma(np.asarray(f, np.float32) / 255.0) for f in imgs]
    out["temporal_diff"] = (float(np.mean([np.abs(a - b).mean() for a, b in zip(lum, lum[1:])]))
                            if len(lum) > 1 else float("nan"))
    return out


def extract(media, modality: str | None = None, sample_rate: int | None = None) -> tuple[str | None, dict[str, float]]:
    """``(modality, features)`` for a file path or a decoded image / waveform. Unknown media give ``(None, {})``."""
    modality = modality or modality_of(media)
    if modality == "image":
        return modality, image_features(media)
    if modality == "audio":
        return modality, audio_features(media, sample_rate)
    if modality == "video" and isinstance(media, (str, Path)):
        return modality, video_features(media)
    return modality, {}


def feature_vector(features: dict[str, float], modality: str) -> np.ndarray:
    """The features of one modality as a fixed-order vector (NaN for any missing)."""
    return np.array([features.get(k, np.nan) for k in FEATURES[modality]], np.float64)


# -- learned features -----------------------------------------------------------------------------

class EmbeddingTap:
    """Captures the input of a detector's output layer while it scores, one row per forward row.

    Works for any detector with a torch ``network`` whose output layer is a Linear (every image and
    audio detector, the GenD video detectors). ``rows`` holds the captured activations in call order;
    :meth:`take` returns and clears them."""

    def __init__(self, detector):
        from forensix.finetuning import head_module

        network = getattr(detector, "network", None)
        if network is None:
            raise ValueError(f"{getattr(detector, 'name', detector)} has no network to tap")
        self.layer = head_module(network)
        self.rows: list[np.ndarray] = []
        self.handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        x = inputs[0].detach().float()
        if x.dim() > 2:   # token sequences: average over every axis but the batch
            x = x.flatten(1, -2).mean(dim=1)
        self.rows.append(x.cpu().numpy())

    def take(self) -> np.ndarray | None:
        rows, self.rows = self.rows, []
        return np.concatenate(rows) if rows else None

    def close(self):
        self.handle.remove()


def try_tap(detector) -> EmbeddingTap | None:
    """An :class:`EmbeddingTap` on ``detector`` (or the detector a calibration wraps), or None."""
    inner = getattr(detector, "detector", detector)
    try:
        return EmbeddingTap(inner)
    except (ValueError, ImportError, AttributeError):
        return None
