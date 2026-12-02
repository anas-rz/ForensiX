"""person-anomaly: a per-person deepfake detector learned from real media only (with optional negative refinement).

Give it real photos, videos or voice recordings of one person; it flags media
that isn't consistent with them and explicitly reports ``verdict="unsure"``
whenever a clip lands in the ambiguous band or lacks sufficient evidence.

- **Faces**: YuNet finds faces (letterboxed 640x640, matching Browser Studio),
  5-point similarity alignment gives 112x112 crops, and SFace embeds them (128-d).
  In multi-person test frames, all detected faces are checked and the closest
  match to the enrolled person is evaluated (preventing false alarms from other
  speakers).
- **Voice**: ECAPA-TDNN (SpeechBrain spkrec-ecapa-voxceleb), 3 s segments with
  1.5 s hop (whole up to 6 s).
- **Audio-Visual (`kind="audiovisual"`)**: Enrolls *both* face and voice from
  talking videos into a single tiny JSON file (~10 KB), catching face swaps,
  voice clones, and full impersonations in one pass.
- **Multi-prototype profile**: For >= 8 enrollment samples, spherical k-means++
  captures up to 6 diverse poses/lighting/mic clusters alongside the global
  centroid so multi-pose genuine media stays accurate without loosening the
  boundary.
- **Optional contrastive adapter**: When the user also provides fake or impostor
  examples, ``refine_with_negatives`` fits a tiny L2-regularized logistic head
  (< 200 params) on top of the frozen embeddings in milliseconds.
- **Honest 3-state verdict (`real` / `unsure` / `fake`)**: Combines the
  encoder's population floor with the person's own held-out OOF similarity
  distribution and partial-manipulation checks (sustained frame/segment drops).

Models are small JSON files (``forensix-person-anomaly/1``), shared identically
with Browser Studio (``/ui/studio/``).
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
from datetime import date
from os import PathLike
from pathlib import Path

import numpy as np

from forensix.identity.media import is_image, sample_frames
from forensix.registry import ModelSpec, register
from forensix.types import Prediction

FORMAT = "forensix-person-anomaly/1"
ENCODERS = {"face": "sface-2021dec", "voice": "ecapa-voxceleb-0f99f2d"}
THRESHOLDS = {"face": 0.363, "voice": 0.25}   # population cosine thresholds (OpenCV Zoo / SpeechBrain)
# Minimum margin above population floor for the "unsure" band when OOF distribution is tight
UNSURE_MARGIN = {"face": 0.08, "voice": 0.15}
DETECT_SIZE = 640
FPS, MAX_FRAMES = 2.0, 60
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}


# ------------------------------------------------------------------ encoders
class FaceEncoder:
    """YuNet + SFace face encoder with letterboxed 640x640 detection (mirrors Browser Studio)."""

    def __init__(self):
        import cv2

        from forensix.hub import fetch
        from forensix.identity.face import SFACE, YUNET

        self.cv2 = cv2
        self.rec = cv2.FaceRecognizerSF.create(str(fetch(SFACE)), "")
        self.det = cv2.FaceDetectorYN.create(str(fetch(YUNET)), "", (DETECT_SIZE, DETECT_SIZE), 0.8, 0.3, 5000)

    def detect_all(self, rgb: np.ndarray) -> list[np.ndarray]:
        """All detected faces (largest first) in original pixel coordinates."""
        cv2 = self.cv2
        h, w = rgb.shape[:2]
        s = min(DETECT_SIZE / w, DETECT_SIZE / h)
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), np.uint8)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas[:nh, :nw] = cv2.resize(np.ascontiguousarray(rgb[:, :, ::-1]), (nw, nh),
                                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        _, faces = self.det.detect(canvas)
        if faces is None or not len(faces):
            return []
        order = np.argsort(-(faces[:, 2] * faces[:, 3]))
        out = []
        for idx in order:
            f = faces[int(idx)].copy()
            f[:14] /= s
            out.append(f)
        return out

    def detect(self, rgb: np.ndarray) -> np.ndarray | None:
        """The largest face (YuNet row: box, 5 landmarks, score) in original pixel coordinates."""
        all_faces = self.detect_all(rgb)
        return all_faces[0] if all_faces else None

    def _embed_face(self, bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        e = self.rec.feature(self.rec.alignCrop(bgr, face[:-1])).ravel().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-12)

    def embed_frame(self, rgb: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray | None:
        faces = self.detect_all(rgb)
        if not faces:
            return None
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if reference is None or len(faces) == 1:
            return self._embed_face(bgr, faces[0])
        # Multi-person frame during verification: match the face closest to the target person
        embs = [self._embed_face(bgr, f) for f in faces]
        ref = np.asarray(reference, np.float32)
        ref = ref / (np.linalg.norm(ref) + 1e-12)
        best = int(np.argmax([float(e @ ref) for e in embs]))
        return embs[best]

    def embed_media(self, media, reference: np.ndarray | None = None) -> tuple[np.ndarray, list[float], int]:
        """(embeddings of frames with a face, their times, number of frames sampled)."""
        frames, times = sample_frames(media, FPS, MAX_FRAMES)
        out, t_used = [], []
        for f, t in zip(frames, times):
            e = self.embed_frame(f, reference=reference)
            if e is not None:
                out.append(e)
                t_used.append(round(t, 2))
        return (np.stack(out) if out else np.zeros((0, 128), np.float32)), t_used, len(frames)


class VoiceEncoder:
    """Unit ECAPA embeddings of a clip's segments (the id-voice segmentation)."""

    def __init__(self, device: str = "cpu"):
        from forensix.audiovisual.avid import ECAPA_WEIGHTS
        from forensix.hub import fetch
        from forensix.identity.voice import VoiceVerifier

        self.v = VoiceVerifier(fetch(ECAPA_WEIGHTS), device=device)

    def embed_media(self, media, reference: np.ndarray | None = None) -> tuple[np.ndarray, list[float], int]:
        e, starts = self.v.embed_media(media)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
        return e.astype(np.float32), starts, len(starts)


def kind_of(media) -> str:
    """'face' for images and videos, 'voice' for audio files."""
    if isinstance(media, np.ndarray):
        return "voice" if media.ndim == 1 else "face"
    return "voice" if Path(str(media)).suffix.lower() in AUDIO_EXT else "face"


# ------------------------------------------------------------------ multi-prototype & adapter math
def _unit_rows(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def fit_prototypes(E: np.ndarray, max_k: int = 6, iters: int = 10) -> np.ndarray:
    """Deterministic spherical k-means++ prototypes over unit embeddings ``(N, D)``.

    Returns ``(K, D)`` unit prototypes (K=1 when N < 8). Deterministic farthest-point
    seeding mirrors Browser Studio's ``fitPrototypes`` in ``engine.js``.
    """
    E = _unit_rows(E)
    n = len(E)
    if n < 8:
        c = E.mean(0)
        return (c / max(np.linalg.norm(c), 1e-12))[None].astype(np.float32)
    k = min(max_k, max(2, n // 6))
    # Deterministic seed 0: point closest to global centroid; subsequent seeds: farthest point
    g = E.mean(0)
    g /= max(np.linalg.norm(g), 1e-12)
    chosen = [int(np.argmax(E @ g))]
    for _ in range(1, k):
        sims = E @ E[chosen].T  # (N, len(chosen))
        max_sim = sims.max(axis=1)
        chosen.append(int(np.argmin(max_sim)))
    centers = E[chosen].copy()
    for _ in range(iters):
        assign = np.argmax(E @ centers.T, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = assign == j
            if mask.any():
                c = E[mask].mean(0)
                new_centers[j] = c / max(np.linalg.norm(c), 1e-12)
        if np.allclose(new_centers, centers, atol=1e-5):
            break
        centers = new_centers
    return centers.astype(np.float32)


def _prototype_similarities(E: np.ndarray, centroid: np.ndarray, prototypes: np.ndarray | None) -> np.ndarray:
    U = _unit_rows(E)
    c_sim = U @ centroid
    if prototypes is None or len(prototypes) <= 1:
        return c_sim
    p_sim = (U @ prototypes.T).max(axis=1)
    return (0.65 * p_sim + 0.35 * c_sim).astype(np.float32)


def fit_logistic_adapter(E_pos: np.ndarray, E_neg: np.ndarray, l2: float = 0.5, steps: int = 25) -> dict:
    """Fit a tiny L2-regularized linear adapter ``p_fake = sigmoid(w @ e + b)`` on frozen embeddings.

    Class-balanced IRLS / damped Newton takes < 3 ms on CPU and produces a < 2 KB JSON block.
    Positive (real) = label 0, negative (fake/impostor) = label 1.
    """
    P = _unit_rows(E_pos).astype(np.float64)
    N = _unit_rows(E_neg).astype(np.float64)
    if len(P) < 1 or len(N) < 1:
        raise ValueError("Need at least 1 real and 1 fake/impostor embedding to fit an adapter")
    X = np.concatenate([P, N], axis=0)
    y = np.concatenate([np.zeros(len(P)), np.ones(len(N))])
    # Balanced sample weights so few fakes still shape the boundary cleanly
    sw = np.where(y == 1, 0.5 / len(N), 0.5 / len(P)) * len(y)
    d = X.shape[1]
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)  # bias in last col
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([l2] * d + [1e-4])
    for _ in range(steps):
        z = np.clip(Xb @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xb.T @ (sw * (p - y)) + reg @ theta
        w_diag = sw * np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * w_diag) @ Xb + reg
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        theta -= delta
        if float(np.linalg.norm(delta)) < 1e-6:
            break
    return {
        "w": [round(float(v), 6) for v in theta[:-1]],
        "b": round(float(theta[-1]), 6),
        "n_pos": int(len(P)),
        "n_neg": int(len(N)),
        "l2": float(l2),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ------------------------------------------------------------------ the model
class PersonAnomaly:
    """One person's identity profile with multi-prototype matching, optional contrastive adapter,
    joint audiovisual support, and honest 3-state ``real`` / ``unsure`` / ``fake`` verdicts."""

    def __init__(
        self,
        person: str,
        kind: str,
        centroid: np.ndarray | None,
        calibration: dict,
        n_enroll: int,
        n_files: int,
        threshold: float | None = None,
        device: str = "cpu",
        meta: dict | None = None,
        prototypes: np.ndarray | None = None,
        adapter: dict | None = None,
        submodels: dict[str, PersonAnomaly] | None = None,
    ):
        if kind not in (*ENCODERS, "audiovisual"):
            raise ValueError(f"kind must be 'face', 'voice', or 'audiovisual', not {kind!r}")
        self.name = "person-anomaly"
        self.person, self.kind, self.device = person, kind, device
        self.submodels = submodels or {}
        if centroid is not None:
            c = np.asarray(centroid, np.float32)
            self.centroid: np.ndarray | None = c / max(np.linalg.norm(c), 1e-12)
        else:
            self.centroid = None
        self.prototypes = _unit_rows(prototypes) if prototypes is not None and len(prototypes) > 1 else None
        self.adapter = adapter
        self.calibration = calibration
        self.n_enroll, self.n_files = n_enroll, n_files
        default_thr = THRESHOLDS.get(kind, 0.363)
        self.threshold_similarity = default_thr if threshold is None else float(threshold)
        self.meta = meta or {}
        self._encoder = None

    @property
    def threshold(self) -> float:
        return round(1.0 - self.threshold_similarity, 4)

    @property
    def unsure_upper_similarity(self) -> float:
        """Upper edge of the honest 'unsure' band above ``threshold_similarity``.

        Anchored using the person's own 5th-percentile held-out OOF similarity (capped
        above the population floor) so borderline deepfakes below the person's real
        distribution are flagged ``unsure`` rather than silently passed as ``real``.
        """
        margin = UNSURE_MARGIN.get(self.kind, 0.10)
        base_upper = self.threshold_similarity + margin
        q = self.calibration.get("oof_similarity_quantiles") if self.calibration else None
        if q and len(q) >= 2 and self.calibration.get("oof_n", 0) >= 4:
            oof_p05 = float(q[1])  # 5th percentile of 21-point grid (0, 5, 10, ..., 100%)
            return round(max(base_upper, min(oof_p05, self.threshold_similarity + 0.22)), 4)
        return round(base_upper, 4)

    def __repr__(self) -> str:
        k_str = f", prototypes={len(self.prototypes)}" if self.prototypes is not None else ""
        return (f"PersonAnomaly(person={self.person!r}, kind={self.kind!r}, n_enroll={self.n_enroll}, "
                f"files={self.n_files}, threshold_similarity={self.threshold_similarity}{k_str})")

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = FaceEncoder() if self.kind == "face" else VoiceEncoder(self.device)
        return self._encoder

    # -- fitting -----------------------------------------------------------------
    @classmethod
    def fit(cls, person: str, real_media, kind: str = "auto", device: str = "cpu", folds: int = 3,
            use_prototypes: bool = True, verbose: bool = False) -> PersonAnomaly:
        """Enroll ``person`` from their real media. ``kind`` is 'face', 'voice', 'audiovisual', or 'auto'."""
        media = [real_media] if isinstance(real_media, (str, PathLike, np.ndarray)) else list(real_media)
        if not media:
            raise ValueError("No real media given")
        kind = kind_of(media[0]) if kind == "auto" else kind
        if kind == "audiovisual":
            face_m = cls.fit(person, media, kind="face", device=device, folds=folds,
                             use_prototypes=use_prototypes, verbose=verbose)
            voice_m = cls.fit(person, media, kind="voice", device=device, folds=folds,
                              use_prototypes=use_prototypes, verbose=verbose)
            return cls(
                person=person, kind="audiovisual", centroid=None,
                calibration={"face": face_m.calibration, "voice": voice_m.calibration},
                n_enroll=face_m.n_enroll + voice_m.n_enroll,
                n_files=max(face_m.n_files, voice_m.n_files),
                threshold=0.5, device=device, submodels={"face": face_m, "voice": voice_m},
            )
        enc = FaceEncoder() if kind == "face" else VoiceEncoder(device)
        embs, groups = [], []
        for i, m in enumerate(media):
            e, _, n = enc.embed_media(m)
            if verbose:
                print(f"[person-anomaly] {m if not isinstance(m, np.ndarray) else 'array'}: {len(e)}/{n} usable")
            embs.append(e)
            groups += [i] * len(e)
        E = np.concatenate(embs) if embs else np.zeros((0, 1), np.float32)
        model = cls.from_embeddings(person, kind, E, np.array(groups), folds=folds,
                                    device=device, use_prototypes=use_prototypes)
        model._encoder = enc
        return model

    @classmethod
    def from_embeddings(cls, person: str, kind: str, embeddings: np.ndarray, groups=None, folds: int = 3,
                        device: str = "cpu", use_prototypes: bool = True) -> PersonAnomaly:
        """Fit from precomputed unit embeddings; ``groups`` keep a file's samples in one fold."""
        E = np.asarray(embeddings, np.float32)
        if len(E) < 2:
            raise ValueError(f"Need at least 2 usable samples (frames with a face, or speech segments); got {len(E)}")
        E = _unit_rows(E)
        g = np.arange(len(E)) if groups is None else np.asarray(groups)
        n_files = len(np.unique(g))
        if n_files < folds:
            g = (np.arange(len(E)) * folds) // len(E)
        oof = np.empty(len(E), np.float32)
        for f in np.unique(g):
            test = g == f
            train_e = E[~test]
            c = train_e.mean(0)
            c /= max(np.linalg.norm(c), 1e-12)
            p = fit_prototypes(train_e) if (use_prototypes and len(train_e) >= 8) else None
            oof[test] = _prototype_similarities(E[test], c, p)
        calibration = {
            "oof_similarity_quantiles": np.round(np.quantile(oof, np.linspace(0, 1, 21)), 5).tolist(),
            "oof_n": int(len(oof)),
            "folds": int(len(np.unique(g))),
        }
        protos = fit_prototypes(E) if (use_prototypes and len(E) >= 8) else None
        return cls(person, kind, E.mean(0), calibration, n_enroll=len(E), n_files=n_files,
                   device=device, prototypes=protos)

    @classmethod
    def from_submodels(cls, person: str, face: PersonAnomaly, voice: PersonAnomaly,
                       device: str = "cpu") -> PersonAnomaly:
        """Combine fitted ``face`` and ``voice`` models into one joint audiovisual model."""
        if face.kind != "face" or voice.kind != "voice":
            raise ValueError("from_submodels requires a 'face' model and a 'voice' model")
        return cls(
            person=person, kind="audiovisual", centroid=None,
            calibration={"face": face.calibration, "voice": voice.calibration},
            n_enroll=face.n_enroll + voice.n_enroll,
            n_files=max(face.n_files, voice.n_files),
            threshold=0.5, device=device, submodels={"face": face, "voice": voice},
        )

    def refine_with_negatives(self, real_embeddings: np.ndarray, fake_embeddings: np.ndarray,
                              l2: float = 0.5) -> dict:
        """Attach a tiny L2-regularized contrastive adapter trained on real vs fake/impostor embeddings."""
        if self.kind == "audiovisual":
            raise ValueError("Call refine_with_negatives on submodels['face'] or submodels['voice']")
        self.adapter = fit_logistic_adapter(real_embeddings, fake_embeddings, l2=l2)
        return self.adapter

    # -- scoring -----------------------------------------------------------------
    def person_percentile(self, similarity: float) -> float:
        """Share of the person's own held-out media that was less similar (0 = less like them than any of it)."""
        q = np.asarray(self.calibration["oof_similarity_quantiles"])
        return float(np.interp(similarity, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0))

    def score_embeddings(self, E: np.ndarray) -> dict:
        U = _unit_rows(E)
        sims = _prototype_similarities(U, self.centroid, self.prototypes)
        s = float(np.median(sims))
        min_s = float(np.min(sims))
        p10_s = float(np.percentile(sims, 10))
        pct = self.person_percentile(s)
        frac_below = float(np.mean(sims < self.threshold_similarity))
        unsure_upper = self.unsure_upper_similarity

        adapter_prob = None
        if self.adapter is not None:
            w = np.asarray(self.adapter["w"], dtype=np.float32)
            b = float(self.adapter["b"])
            logits = np.clip(U @ w + b, -30.0, 30.0)
            adapter_prob = float(np.median(1.0 / (1.0 + np.exp(-logits))))

        verdict = "real"
        unsure_reason = None
        if s < self.threshold_similarity:
            verdict = "fake"
        elif adapter_prob is not None and adapter_prob >= 0.75:
            verdict = "fake"
        elif s < unsure_upper:
            verdict = "unsure"
            unsure_reason = (
                f"Similarity {s:.3f} is inside the uncertain band [{self.threshold_similarity:.3f}, "
                f"{unsure_upper:.3f}] (percentile {pct:.0%} of {self.person}'s real media)"
            )
        elif len(sims) >= 4 and frac_below >= 0.25:
            verdict = "unsure"
            unsure_reason = (
                f"{frac_below:.0%} of frames/segments fell below identity threshold "
                f"(possible partial manipulation)"
            )
        elif len(sims) < 2 and s < self.threshold_similarity + 0.15:
            verdict = "unsure"
            unsure_reason = "Only 1 usable sample found near threshold — add more footage for certainty"
        elif adapter_prob is not None and 0.35 <= adapter_prob < 0.75:
            verdict = "unsure"
            unsure_reason = f"Contrastive adapter is borderline ({adapter_prob:.2f})"

        out = {
            "similarity": round(s, 4),
            "min_similarity": round(min_s, 4),
            "p10_similarity": round(p10_s, 4),
            "item_similarity": np.round(sims, 4).tolist(),
            "person_percentile": round(pct, 3),
            "unsure_upper_similarity": unsure_upper,
            "verdict": verdict,
            "unsure_reason": unsure_reason,
        }
        if adapter_prob is not None:
            out["adapter_fake_prob"] = round(adapter_prob, 4)
        return out

    def _predict_audiovisual(self, media) -> Prediction:
        sub_results = {}
        for mod in ("face", "voice"):
            if mod not in self.submodels:
                continue
            try:
                p = self.submodels[mod].predict(media)
                sub_results[mod] = {
                    "status": "ok",
                    "fake_prob": p.fake_prob,
                    "similarity": p.details["similarity"],
                    "verdict": p.details["verdict"],
                    "unsure_reason": p.details.get("unsure_reason"),
                }
            except Exception as e:
                sub_results[mod] = {"status": "unavailable", "reason": str(e)}
        ok = {k: v for k, v in sub_results.items() if v["status"] == "ok"}
        if not ok:
            raise ValueError(f"Neither face nor voice could be extracted from {media}")
        verdicts = {v["verdict"] for v in ok.values()}
        fake_prob = max(v["fake_prob"] for v in ok.values())
        if "fake" in verdicts:
            verdict = "fake"
            failed = [k for k, v in ok.items() if v["verdict"] == "fake"]
            reason = f"Identity mismatch on: {', '.join(failed)}"
        elif "unsure" in verdicts or len(ok) < len(self.submodels):
            verdict = "unsure"
            reasons = [f"{k}: {v.get('unsure_reason') or v.get('reason')}"
                       for k, v in sub_results.items() if v.get("verdict") == "unsure" or v["status"] != "ok"]
            reason = "; ".join(reasons)
        else:
            verdict = "real"
            reason = None
        return Prediction(
            model=self.name,
            fake_prob=round(float(fake_prob), 4),
            threshold=self.threshold if verdict != "unsure" else None,
            score_type="anomaly",
            details={
                "person": self.person,
                "kind": "audiovisual",
                "verdict": verdict,
                "unsure_reason": reason,
                "modalities": sub_results,
            },
        )

    def predict(self, media) -> Prediction:
        if self.kind == "audiovisual":
            return self._predict_audiovisual(media)
        embed_fn = self.encoder.embed_media
        if "reference" in inspect.signature(embed_fn).parameters:
            E, times, n = embed_fn(media, reference=self.centroid)
        else:
            E, times, n = embed_fn(media)
        if not len(E):
            raise ValueError("No face found" if self.kind == "face" else "No speech found")
        r = self.score_embeddings(E)
        details = {
            "person": self.person, "kind": self.kind, **r,
            "threshold_similarity": self.threshold_similarity,
            "items_below_threshold": round(float(np.mean(np.array(r["item_similarity"]) < self.threshold_similarity)), 4),
            ("frame_time_s" if self.kind == "face" else "segment_start_s"): times,
        }
        if self.kind == "face":
            details["frames_without_face"] = n - len(E)
        raw_fake = round(1.0 - r["similarity"], 4)
        if "adapter_fake_prob" in r:
            raw_fake = round(0.5 * raw_fake + 0.5 * r["adapter_fake_prob"], 4)
        return Prediction(
            model=self.name,
            fake_prob=raw_fake,
            threshold=self.threshold,
            score_type="anomaly",
            segment_fake_probs=tuple(round(1.0 - s, 4) for s in r["item_similarity"]),
            details=details,
        )

    # -- files (shared with the browser studio) ------------------------------------
    def to_dict(self) -> dict:
        if self.kind == "audiovisual":
            return {
                "format": FORMAT,
                "kind": "audiovisual",
                "person": self.person,
                "encoder": ENCODERS,
                "created": self.meta.get("created", date.today().isoformat()),
                "trained_in": self.meta.get("trained_in", "python"),
                "submodels": {k: m.to_dict() for k, m in self.submodels.items()},
                "n_enroll": self.n_enroll,
                "n_files": self.n_files,
            }
        out = {
            "format": FORMAT, "kind": self.kind, "person": self.person, "encoder": ENCODERS[self.kind],
            "created": self.meta.get("created", date.today().isoformat()),
            "trained_in": self.meta.get("trained_in", "python"),
            "centroid": [round(float(v), 7) for v in self.centroid],
            "threshold_similarity": self.threshold_similarity,
            "calibration": self.calibration, "n_enroll": self.n_enroll, "n_files": self.n_files,
        }
        if self.prototypes is not None and len(self.prototypes) > 1:
            out["prototypes"] = [[round(float(v), 6) for v in row] for row in self.prototypes]
        if self.adapter is not None:
            out["adapter"] = self.adapter
        return out

    def save(self, path: str | PathLike) -> Path:
        p = Path(path)
        _atomic_write(p, json.dumps(self.to_dict()))
        return p

    @classmethod
    def from_dict(cls, d: dict, device: str = "cpu") -> PersonAnomaly:
        if d.get("format") != FORMAT:
            raise ValueError(f"is not a {FORMAT} file")
        kind = d["kind"]
        if kind == "audiovisual":
            subs = {k: cls.from_dict(v, device=device) for k, v in d["submodels"].items()}
            return cls(
                d["person"], "audiovisual", None,
                {k: m.calibration for k, m in subs.items()},
                d.get("n_enroll", sum(m.n_enroll for m in subs.values())),
                d.get("n_files", max((m.n_files for m in subs.values()), default=0)),
                threshold=0.5, device=device,
                meta={k: d.get(k) for k in ("created", "trained_in")},
                submodels=subs,
            )
        if d.get("encoder") != ENCODERS[kind]:
            raise ValueError(f"Made with encoder {d.get('encoder')!r}; this version uses {ENCODERS[kind]!r}")
        protos = np.array(d["prototypes"], dtype=np.float32) if d.get("prototypes") else None
        return cls(
            d["person"], kind, np.array(d["centroid"]), d["calibration"], d["n_enroll"], d["n_files"],
            threshold=d.get("threshold_similarity"), device=device,
            meta={k: d.get(k) for k in ("created", "trained_in")},
            prototypes=protos, adapter=d.get("adapter"),
        )

    @classmethod
    def load(cls, path: str | PathLike, device: str = "cpu") -> PersonAnomaly:
        try:
            return cls.from_dict(json.loads(Path(path).read_text()), device=device)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None


def fit_person(person: str, real_media, kind: str = "auto", **kw) -> PersonAnomaly:
    """Enroll a person from their real media; see :class:`PersonAnomaly`."""
    return PersonAnomaly.fit(person, real_media, kind=kind, **kw)


# ------------------------------------------------------------------ browser assets
def export_ecapa_onnx(path: str | PathLike) -> Path:
    """Export the ECAPA network (log-filterbank input, (1, frames, 80)) to ONNX for the browser studio.
    The studio computes the filterbank itself; the network and weights are the ones id-voice uses."""
    import torch

    try:
        import onnx  # noqa: F401  (torch.onnx.export needs it)
    except ImportError:
        raise ImportError("Exporting the studio's voice model needs the onnx package: pip install onnx "
                          "(included in forensix[server])") from None

    from forensix.audiovisual.avid import ECAPA_WEIGHTS
    from forensix.audiovisual.avid.ecapa import SpeakerEncoder
    from forensix.hub import fetch, torch_load

    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    enc = SpeakerEncoder(); enc.embedding_model.load_state_dict(torch_load(fetch(ECAPA_WEIGHTS))); enc.eval()
    feats = torch.zeros(1, 300, 80)
    tmp = p.with_suffix(".tmp")
    torch.onnx.export(enc.embedding_model, (feats,), str(tmp), input_names=["feats"], output_names=["embedding"],
                      dynamic_axes={"feats": {1: "frames"}}, opset_version=17, dynamo=False)
    tmp.replace(p)
    return p


def _build(weights_path: Path | str | None, device: str = "cpu") -> PersonAnomaly:
    if weights_path is None:
        raise ValueError("person-anomaly needs a person file: enroll one with forensix.identity.anomaly.fit_person("
                         "'alice', real_files).save('alice.json') or in the browser studio (/ui/studio/), "
                         "then pass weights_path=...")
    return PersonAnomaly.load(weights_path, device=device)


register(
    ModelSpec(
        name="person-anomaly",
        family="identity",
        builder=_build,
        weights=None,
        license="MIT (ForensiX). Encoders: SFace (Apache-2.0; trained on research-only face datasets, see id-face), "
        "YuNet (MIT), ECAPA-TDNN (Apache-2.0, SpeechBrain; trained on VoxCeleb)",
        source="",
        paper="",
        description="Per-person deepfake detector learned from the person's real media only (photos, video, "
        "voice, or joint audiovisual): multi-prototype identity profile with honest real/unsure/fake verdicts "
        "and optional negative refinement. Enroll in Python or in Browser Studio; same JSON format.",
    )
)


__all__ = [
    "FORMAT", "PersonAnomaly", "FaceEncoder", "VoiceEncoder",
    "fit_person", "fit_prototypes", "fit_logistic_adapter",
    "export_ecapa_onnx", "kind_of", "is_image",
]
