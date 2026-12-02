"""Pixel-level image manipulation localization and forensic heatmaps.

Provides two complementary localization capabilities:

1. ``ImageLocalizer`` (registered as ``img-localize``, family ``localization``):
   Combines three zero-weights, commercially clean forensic localization cues:
   - **SRM noise-residual inconsistency** (Fridrich & Kodovsky high-pass filters):
     detects splices and diffusion inpainting where local sensor noise deviates
     from the rest of the image;
   - **Error Level Analysis (ELA)**: detects localized JPEG recompression
     discrepancies;
   - **Local high-frequency spectral anomaly**: spots unnaturally smooth
     inpainted patches or resampled splices.

   Returns a ``Prediction`` whose ``details`` include a compact ``heatmap``
   (2D float grid in ``[0, 1]``), per-cue summary scores, and connected-component
   suspicious ``regions`` (normalized ``[x1, y1, x2, y2]`` bounding boxes).

2. ``localize_with_detector(detector, image, ...)``:
   Sliding-window spatial attribution for *any* ForensiX image detector
   (``commfor``, ``univfd``, ``rine``, ...), showing which patches drove its score.
"""

from __future__ import annotations

import io
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, label as nd_label

from forensix.image.io import ImageInput, load_image
from forensix.registry import ModelSpec, register
from forensix.types import Prediction

# Classic SRM (Steganalysis Rich Model) high-pass residual kernels
_SRM_KERNELS = (
    np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32),
    np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32) / 4.0,
    np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32) / 12.0,
)


_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
_SOBEL_Y = _SOBEL_X.T


def _block_pool(arr: np.ndarray, grid: int) -> np.ndarray:
    """Pool a 2D map into a ``(grid, grid)`` array of block means."""
    h, w = arr.shape
    gh = min(grid, max(1, h))
    gw = min(grid, max(1, w))
    bh = max(1, h // gh)
    bw = max(1, w // gw)
    cropped = arr[: bh * gh, : bw * gw]
    return cropped.reshape(gh, bh, gw, bw).mean(axis=(1, 3))


def _texture_conditioned_zmap(signal_grid: np.ndarray, texture_grid: np.ndarray) -> np.ndarray:
    """Modified z-score of ``signal_grid`` after regressing out expected linear dependence on
    local edge/texture energy (``texture_grid``). Natural sharp edges (eyes, hair, text) have
    proportionally larger ELA and SRM residuals; conditioning on local gradient magnitude
    prevents natural high-contrast regions from masquerading as splices."""
    x = texture_grid.ravel().astype(np.float64)
    y = signal_grid.ravel().astype(np.float64)
    # Robust Huber-like IRLS linear fit (3 iterations) so an actual spliced outlier doesn't pull the line
    a, b = 0.0, float(np.median(y))
    if np.std(x) > 1e-4:
        w = np.ones_like(x)
        for _ in range(3):
            W = w / (w.sum() + 1e-12)
            mx = float(np.sum(W * x))
            my = float(np.sum(W * y))
            var_x = float(np.sum(W * (x - mx) ** 2))
            a = float(np.sum(W * (x - mx) * (y - my)) / var_x) if var_x > 1e-8 else 0.0
            a = max(0.0, a)  # residual energy increases with texture, never decreases
            b = my - a * mx
            r = np.abs(y - (a * x + b))
            scale = max(1.4826 * float(np.median(r)), 1e-3)
            w = 1.0 / np.maximum(1.0, r / (1.5 * scale))
    resid = np.abs(signal_grid - (a * texture_grid + b))
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    scale = max(1.4826 * mad, float(np.std(resid)) * 0.4, 0.25)
    return np.abs(resid - med) / scale


def _gradient_grid(gray: np.ndarray, grid: int) -> np.ndarray:
    gx = convolve(gray, _SOBEL_X, mode="reflect")
    gy = convolve(gray, _SOBEL_Y, mode="reflect")
    mag = np.hypot(gx, gy)
    return _block_pool(mag, grid)


def _srm_noise_map(gray: np.ndarray, tex_grid: np.ndarray, grid: int) -> np.ndarray:
    """Texture-conditioned spatial inconsistency of SRM high-pass noise residuals."""
    energies = []
    for k in _SRM_KERNELS:
        res = np.abs(convolve(gray, k, mode="reflect"))
        cap = float(np.percentile(res, 95)) + 1e-4
        res = np.minimum(res, cap)
        energies.append(_block_pool(res, grid))
    pooled = np.mean(energies, axis=0)
    return _texture_conditioned_zmap(pooled, tex_grid)


def _ela_map(pil_img: Image.Image, tex_grid: np.ndarray, grid: int, quality: int = 90) -> np.ndarray:
    """Texture-conditioned Error Level Analysis (JPEG Q90 recompression residual)."""
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_arr = np.asarray(recomp.convert("RGB"), dtype=np.float32)
    orig_arr = np.asarray(pil_img, dtype=np.float32)
    diff = np.abs(orig_arr - recomp_arr).mean(axis=2)
    return _texture_conditioned_zmap(_block_pool(diff, grid), tex_grid)


def _hf_spectral_map(gray: np.ndarray, tex_grid: np.ndarray, grid: int) -> np.ndarray:
    """Texture-conditioned local high-frequency standard deviation anomaly."""
    lap = np.abs(convolve(gray, _SRM_KERNELS[1], mode="reflect"))
    h, w = lap.shape
    gh = min(grid, max(1, h))
    gw = min(grid, max(1, w))
    bh = max(1, h // gh)
    bw = max(1, w // gw)
    blocks = lap[: bh * gh, : bw * gw].reshape(gh, bh, gw, bw)
    block_std = blocks.std(axis=(1, 3))
    return _texture_conditioned_zmap(block_std, tex_grid)


def extract_regions(heatmap: np.ndarray, threshold: float = 0.55, min_cells: int = 2) -> list[dict[str, Any]]:
    """Connected suspicious regions as normalized ``[x1, y1, x2, y2]`` bounding boxes."""
    gh, gw = heatmap.shape
    mask = heatmap >= threshold
    labeled, n = nd_label(mask)
    regions: list[dict[str, Any]] = []
    for idx in range(1, n + 1):
        ys, xs = np.where(labeled == idx)
        if len(ys) < min_cells:
            continue
        vals = heatmap[ys, xs]
        regions.append({
            "bbox": [
                round(float(xs.min() / gw), 4),
                round(float(ys.min() / gh), 4),
                round(float((xs.max() + 1) / gw), 4),
                round(float((ys.max() + 1) / gh), 4),
            ],
            "area_ratio": round(float(len(ys) / (gh * gw)), 4),
            "peak_score": round(float(vals.max()), 4),
            "mean_score": round(float(vals.mean()), 4),
        })
    regions.sort(key=lambda r: (r["peak_score"], r["area_ratio"]), reverse=True)
    return regions


def render_heatmap_overlay(image: ImageInput, heatmap: np.ndarray | Sequence[Sequence[float]],
                           alpha: float = 0.45) -> Image.Image:
    """Blend a ``[0, 1]`` localization heatmap onto an RGB image as a red-yellow forensic overlay."""
    pil = load_image(image)
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    hm_img = Image.fromarray((hm * 255).astype(np.uint8)).resize(pil.size, Image.Resampling.BILINEAR)
    h = np.asarray(hm_img, dtype=np.float32) / 255.0
    # Warm forensic colormap: transparent/dark -> red -> yellow
    r = np.clip(h * 2.0, 0.0, 1.0) * 255.0
    g = np.clip((h - 0.5) * 2.0, 0.0, 1.0) * 255.0
    b = np.zeros_like(h)
    heat_rgb = np.stack([r, g, b], axis=-1)
    base = np.asarray(pil, dtype=np.float32)
    weight = (h[..., None] * alpha)
    blended = np.clip(base * (1.0 - weight) + heat_rgb * weight, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def localize_with_detector(
    detector,
    image: ImageInput,
    grid: int = 4,
    overlap: float = 0.25,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Generate a spatial attribution heatmap for *any* ForensiX image detector via sliding patches."""
    pil = load_image(image)
    arr = np.asarray(pil, dtype=np.uint8)
    h, w = arr.shape[:2]
    grid = max(2, int(grid))
    patch_h = max(16, int(round(h / (grid - (grid - 1) * overlap))))
    patch_w = max(16, int(round(w / (grid - (grid - 1) * overlap))))
    patch_h, patch_w = min(patch_h, h), min(patch_w, w)
    ys = np.linspace(0, max(0, h - patch_h), grid, dtype=int)
    xs = np.linspace(0, max(0, w - patch_w), grid, dtype=int)
    patches = [arr[y : y + patch_h, x : x + patch_w] for y in ys for x in xs]
    preds = detector.predict_batch(patches, batch_size=batch_size)
    heatmap = np.array([p.fake_prob for p in preds], dtype=np.float32).reshape(grid, grid)
    regions = extract_regions(heatmap, threshold=float(getattr(detector, "threshold", 0.5) or 0.5), min_cells=1)
    return {
        "model": getattr(detector, "name", "detector"),
        "grid": [grid, grid],
        "heatmap": np.round(heatmap, 4).tolist(),
        "max_patch_score": round(float(heatmap.max()), 4),
        "mean_patch_score": round(float(heatmap.mean()), 4),
        "regions": regions,
    }


class ImageLocalizer:
    """Multi-cue forensic manipulation localizer (texture-conditioned SRM + ELA + HF spectral).

    Reports ``score_type="anomaly"`` with ``threshold=None`` by default (calibrate on your own
    real/manipulated images before using as a hard binary classifier).
    """

    name = "img-localize"

    def __init__(self, grid: int = 24, threshold: float | None = None, region_threshold: float = 0.55):
        self.grid = max(8, int(grid))
        self.threshold = float(threshold) if threshold is not None else None
        self.region_threshold = float(region_threshold)

    def predict(self, image: ImageInput) -> Prediction:
        pil = load_image(image)
        arr = np.asarray(pil, dtype=np.float32)
        if arr.shape[0] < 16 or arr.shape[1] < 16:
            raise ValueError(f"Image too small for localization: {arr.shape[:2]}")
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        tex_grid = _gradient_grid(gray, self.grid)

        z_srm = _srm_noise_map(gray, tex_grid, self.grid)
        z_ela = _ela_map(pil, tex_grid, self.grid)
        z_hf = _hf_spectral_map(gray, tex_grid, self.grid)

        fused_z = 0.45 * z_srm + 0.35 * z_ela + 0.20 * z_hf
        # Map texture-conditioned z-scores above normal variation (z > 2.0) smoothly into [0, 1]
        heatmap = 1.0 - np.exp(-np.maximum(0.0, fused_z - 2.0) / 3.5)
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

        regions = extract_regions(heatmap, threshold=self.region_threshold, min_cells=2)
        # Image-level anomaly score driven by localized peak concentration (98th percentile)
        p98 = float(np.percentile(heatmap, 98))
        p50 = float(np.median(heatmap))
        anomaly_score = float(np.clip(0.75 * p98 + 0.25 * max(0.0, p98 - p50), 0.0, 1.0))

        return Prediction(
            model=self.name,
            fake_prob=round(anomaly_score, 4),
            threshold=self.threshold,
            score_type="anomaly",
            details={
                "grid": list(heatmap.shape),
                "heatmap": np.round(heatmap, 4).tolist(),
                "regions": regions,
                "n_regions": len(regions),
                "cues": {
                    "srm_peak_z": round(float(z_srm.max()), 3),
                    "ela_peak_z": round(float(z_ela.max()), 3),
                    "hf_peak_z": round(float(z_hf.max()), 3),
                },
            },
        )

    def predict_batch(self, images: Sequence[ImageInput], batch_size: int = 16) -> list[Prediction]:
        return [self.predict(im) for im in images]


register(
    ModelSpec(
        name="img-localize",
        family="localization",
        builder=lambda weights_path, device="cpu", **opts: ImageLocalizer(**opts),
        weights=None,
        license="MIT (ForensiX). No external model weights.",
        source="",
        paper="",
        description="Pixel-level manipulation localization and forensic heatmap generator combining "
                    "SRM noise-residual inconsistency, Error Level Analysis (ELA), and local "
                    "high-frequency spectral anomalies. Returns heatmaps and suspicious region boxes.",
    )
)
