"""The reference profile of a model version: what its training/calibration inputs looked like.

Fitted once per model version (``Reference.fit``, or ``forensix.monitoring.fit_reference`` from media),
saved next to the weights, and used two ways:

- **Per input** (:meth:`Reference.assess`): how unusual is this one input? Two novelty scores, each
  turned into a conformal p-value against held-out reference inputs, so ``p < alpha`` happens for at
  most ``alpha`` of inputs that look like the reference (Vovk et al., 2005; Bates et al., 2023,
  "Testing for outliers with conformal p-values"):

  - *statistical*: the root-mean-square of robust z-scores (median / MAD) of the media features;
  - *learned*: the class-conditional Mahalanobis distance of the detector's embedding in a PCA
    subspace, plus the share of the embedding outside that subspace (the reconstruction error), which
    is what moves for inputs unlike anything in the reference (Lee et al., 2018).

  The two p-values are combined with a Bonferroni minimum.

- **Per window** (``forensix.monitoring.drift_report``): has the stream of inputs changed? Recent
  inputs are compared with the reference sample kept here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FORMAT = "forensix-reference/1"
_EPS = 1e-9


def conformal_p(scores, calibration) -> np.ndarray:
    """``(1 + #{calibration >= s}) / (n + 1)`` per score: a valid p-value for exchangeable inputs."""
    cal = np.sort(np.asarray(calibration, np.float64))
    s = np.atleast_1d(np.asarray(scores, np.float64))
    above = cal.size - np.searchsorted(cal, s, side="left")
    return (1.0 + above) / (cal.size + 1.0)


def robust_center(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column median and scale: the scaled MAD, or the standard deviation when most values tie,
    floored at 0.1% of the median's magnitude so a near-constant feature (a peak normalised to full
    scale) doesn't turn rounding differences into huge z-scores."""
    med = np.nanmedian(x, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(x - med), axis=0)
    std = np.nanstd(x, axis=0)
    scale = np.where(mad > _EPS, mad, std)
    scale = np.maximum(np.nan_to_num(scale), 1e-3 * np.abs(np.nan_to_num(med)))
    return np.nan_to_num(med), np.where(scale > _EPS, scale, 1.0)


@dataclass
class Reference:
    model: str
    modality: str | None
    feature_names: list[str]
    features: np.ndarray            # (n, d) reference media features (NaN where unavailable)
    scores: np.ndarray              # (n,) raw detector scores
    labels: np.ndarray              # (n,) 1 fake, 0 real, -1 unknown
    feat_median: np.ndarray
    feat_scale: np.ndarray
    stat_calibration: np.ndarray    # sorted statistical novelty of held-out reference inputs
    emb_mean: np.ndarray | None = None       # (D,)
    components: np.ndarray | None = None     # (k, D) PCA axes
    eigen: np.ndarray | None = None          # (k,) variance along each axis
    projections: np.ndarray | None = None    # (n, k) whitened reference embeddings
    class_means: np.ndarray | None = None    # (c, k) in whitened space
    precision: np.ndarray | None = None      # (k, k) shared within-class precision (whitened space)
    residual_scale: float = 1.0
    learned_calibration: np.ndarray | None = None
    threshold: float | None = None
    version: str | None = None
    source: str = ""
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    # -- fitting ----------------------------------------------------------------------------------

    @classmethod
    def fit(cls, model: str, features, scores, labels=None, embeddings=None, feature_names=None,
            modality: str | None = None, threshold: float | None = None, components: int = 32,
            holdout: float = 0.25, seed: int = 0, version: str | None = None, source: str = "") -> "Reference":
        """Fit on reference inputs: ``features`` (n, d), ``scores`` (n,), optional ``labels`` (1 fake,
        0 real) and ``embeddings`` (n, D). A random ``holdout`` share (at least half the inputs, up to
        100) calibrates the p-values. The smallest p-value is ``1 / (held-out + 1)``, and two are
        combined (x2), so flagging at ``alpha = 0.05`` needs at least 40 held-out inputs: use 200+."""
        x = np.asarray(features, np.float64)
        n = x.shape[0]
        if n < 20:
            raise ValueError(f"a reference needs at least 20 inputs, got {n}")
        y = np.full(n, -1) if labels is None else np.asarray(labels, int)
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        n_cal = max(10, int(round(n * holdout)), min(n // 2, 100))
        cal, fit = order[:n_cal], order[n_cal:]

        med, scale = robust_center(x[fit])
        ref = cls(model=model, modality=modality, feature_names=list(feature_names or []), features=x,
                  scores=np.asarray(scores, np.float64), labels=y, feat_median=med, feat_scale=scale,
                  stat_calibration=np.array([]), threshold=threshold, version=version, source=source)
        ref.stat_calibration = np.sort(ref.stat_novelty(x[cal]))

        if embeddings is not None:
            e = np.asarray(embeddings, np.float64)
            mean = e[fit].mean(axis=0)
            _, s, vt = np.linalg.svd(e[fit] - mean, full_matrices=False)
            k = int(min(components, len(fit) - 1, e.shape[1], np.sum(s > s[0] * 1e-6)))
            ref.emb_mean, ref.components = mean, vt[:k]
            ref.eigen = (s[:k] ** 2) / max(len(fit) - 1, 1)
            z = ref.whiten(e)
            ref.projections = z
            classes = [c for c in (0, 1) if np.sum(y[fit] == c) >= 5] or [-1]
            means, resid = [], []
            for c in classes:
                zc = z[fit][y[fit] == c] if c >= 0 else z[fit]
                means.append(zc.mean(axis=0))
                resid.append(zc - means[-1])
            r = np.concatenate(resid)
            cov = r.T @ r / max(len(r) - 1, 1)
            cov = 0.9 * cov + 0.1 * np.eye(k) * np.trace(cov) / k   # shrinkage: stable with few inputs
            ref.class_means, ref.precision = np.stack(means), np.linalg.inv(cov)
            ref.residual_scale = float(np.mean(ref._residual(e[fit]))) or 1.0
            ref.learned_calibration = np.sort(ref.learned_novelty(e[cal]))
        return ref

    # -- novelty ----------------------------------------------------------------------------------

    def robust_z(self, features) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, np.float64))
        return (x - self.feat_median) / self.feat_scale

    def stat_novelty(self, features) -> np.ndarray:
        """RMS of the robust z-scores (each capped at 20) over the features available per input."""
        z = np.clip(np.abs(self.robust_z(features)), 0, 20)
        ok = np.isfinite(z)
        return np.sqrt(np.where(ok, z**2, 0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1))

    def whiten(self, embeddings) -> np.ndarray:
        e = np.atleast_2d(np.asarray(embeddings, np.float64))
        return (e - self.emb_mean) @ self.components.T / np.sqrt(self.eigen + _EPS)

    def _residual(self, embeddings) -> np.ndarray:
        c = np.atleast_2d(np.asarray(embeddings, np.float64)) - self.emb_mean
        recon = (c @ self.components.T) @ self.components
        return np.sum((c - recon) ** 2, axis=1) / max(c.shape[1], 1)

    def learned_novelty(self, embeddings) -> np.ndarray:
        """Min class-conditional Mahalanobis distance (per dimension) plus the normalised residual."""
        z = self.whiten(embeddings)
        d = np.stack([np.einsum("ij,jk,ik->i", z - m, self.precision, z - m) for m in self.class_means])
        return d.min(axis=0) / z.shape[1] + self._residual(embeddings) / self.residual_scale

    @property
    def has_embeddings(self) -> bool:
        return self.components is not None

    def assess(self, features=None, embedding=None, alpha: float = 0.05) -> dict:
        """How unusual one input is: conformal p-values (statistical, learned, combined), whether it is
        out of distribution at ``alpha``, and the features furthest from the reference."""
        out: dict = {}
        ps = []
        if features is not None and len(self.feature_names):
            v = np.asarray(features, np.float64)
            if np.isfinite(v).any():
                nov = float(self.stat_novelty(v)[0])
                out["p_stat"] = round(float(conformal_p(nov, self.stat_calibration)[0]), 4)
                z = self.robust_z(v)[0]
                top = np.argsort(-np.nan_to_num(np.abs(z)))[:3]
                out["unusual_features"] = {self.feature_names[i]: round(float(z[i]), 2)
                                           for i in top if np.isfinite(z[i]) and abs(z[i]) >= 3}
                ps.append(out["p_stat"])
        if embedding is not None and self.has_embeddings and np.size(embedding) == self.emb_mean.size:
            nov = float(self.learned_novelty(np.asarray(embedding).reshape(1, -1))[0])
            out["p_learned"] = round(float(conformal_p(nov, self.learned_calibration)[0]), 4)
            ps.append(out["p_learned"])
        if ps:
            out["p_value"] = round(min(1.0, len(ps) * min(ps)), 4)
            out["out_of_distribution"] = bool(out["p_value"] < alpha)
        return out

    # -- persistence ------------------------------------------------------------------------------

    _ARRAYS = ("features", "scores", "labels", "feat_median", "feat_scale", "stat_calibration", "emb_mean",
               "components", "eigen", "projections", "class_means", "precision", "learned_calibration")

    def save(self, path: str | Path) -> None:
        meta = {"format": FORMAT, "model": self.model, "modality": self.modality,
                "feature_names": self.feature_names, "residual_scale": self.residual_scale,
                "threshold": self.threshold, "version": self.version, "source": self.source,
                "created": self.created}
        arrays = {k: getattr(self, k) for k in self._ARRAYS if getattr(self, k) is not None}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:   # a file object, so numpy doesn't append .npz to the name
            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            arrays = {k: z[k] for k in cls._ARRAYS if k in z.files}
        meta.pop("format")
        return cls(**meta, **arrays)

    def summary(self) -> dict:
        return {"model": self.model, "version": self.version, "modality": self.modality, "n": int(len(self.scores)),
                "n_real": int(np.sum(self.labels == 0)), "n_fake": int(np.sum(self.labels == 1)),
                "held_out": int(self.stat_calibration.size),
                "smallest_p_value": round(2 / (self.stat_calibration.size + 1), 4),
                "features": self.feature_names, "embedding_dims": None if self.components is None
                else int(self.components.shape[1]), "pca_components": None if self.components is None
                else int(self.components.shape[0]), "created": self.created, "source": self.source}
