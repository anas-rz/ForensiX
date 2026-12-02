"""Multi-face tracking and per-face video deepfake attribution.

Standard video deepfake detectors typically crop only the single largest face per
frame, allowing a deepfaked secondary speaker to hide behind a real foreground
person. ``analyze_faces`` detects *all* faces per sampled frame, links them into
persistent per-person tracks via Hungarian IoU + proximity matching, and scores
each track independently with any ForensiX image/face detector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from os import PathLike
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from forensix.types import Prediction

DETECT_SIZE = 640


@dataclass
class FaceObservation:
    frame_idx: int
    time_s: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    det_score: float
    fake_prob: float | None = None


@dataclass
class FaceTrack:
    track_id: int
    observations: list[FaceObservation] = field(default_factory=list)
    missed: int = 0

    @property
    def last_bbox(self) -> tuple[float, float, float, float]:
        return self.observations[-1].bbox

    @property
    def scores(self) -> list[float]:
        return [o.fake_prob for o in self.observations if o.fake_prob is not None]

    @property
    def mean_fake_prob(self) -> float:
        s = self.scores
        return float(np.mean(s)) if s else 0.5

    @property
    def max_fake_prob(self) -> float:
        s = self.scores
        return float(np.max(s)) if s else 0.5

    def to_dict(self, threshold: float = 0.5) -> dict[str, Any]:
        mean_p = round(self.mean_fake_prob, 4)
        return {
            "track_id": self.track_id,
            "n_frames": len(self.observations),
            "start_s": round(self.observations[0].time_s, 3),
            "end_s": round(self.observations[-1].time_s, 3),
            "mean_fake_prob": mean_p,
            "max_fake_prob": round(self.max_fake_prob, 4),
            "is_fake": mean_p >= threshold,
            "timeline": [
                {
                    "frame": o.frame_idx,
                    "time_s": round(o.time_s, 3),
                    "bbox": [round(c, 1) for c in o.bbox],
                    "fake_prob": round(o.fake_prob, 4) if o.fake_prob is not None else None,
                }
                for o in self.observations
            ],
        }


@dataclass
class MultiFaceReport:
    detector: str
    n_frames_sampled: int
    tracks: list[FaceTrack]
    threshold: float = 0.5

    @property
    def fake_prob(self) -> float:
        """Clip-level score: highest mean fake probability across all tracked faces."""
        if not self.tracks:
            return 0.5
        return max(t.mean_fake_prob for t in self.tracks)

    @property
    def suspicious_track_ids(self) -> list[int]:
        return [t.track_id for t in self.tracks if t.mean_fake_prob >= self.threshold]

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "n_frames_sampled": self.n_frames_sampled,
            "n_tracks": len(self.tracks),
            "fake_prob": round(self.fake_prob, 4),
            "threshold": self.threshold,
            "label": None if not self.tracks else ("fake" if self.fake_prob >= self.threshold else "real"),
            "suspicious_track_ids": self.suspicious_track_ids,
            "tracks": [t.to_dict(self.threshold) for t in self.tracks],
        }

    def to_prediction(self) -> Prediction:
        seg_probs = tuple(round(t.mean_fake_prob, 4) for t in self.tracks)
        return Prediction(
            model=f"multiface:{self.detector}",
            fake_prob=round(self.fake_prob, 4),
            threshold=self.threshold if self.tracks else None,
            segment_fake_probs=seg_probs,
            details=self.to_dict(),
        )


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _center_dist_norm(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ca = ((a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5)
    cb = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
    diag = np.hypot(max(a[2] - a[0], b[2] - b[0]), max(a[3] - a[1], b[3] - b[1]))
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / max(diag, 1.0))


def track_detections(
    detections_per_frame: Sequence[Sequence[tuple[float, float, float, float, float]]],
    times: Sequence[float],
    iou_threshold: float = 0.25,
    max_center_dist: float = 0.9,
    max_missed: int = 3,
    min_track_len: int = 1,
) -> list[FaceTrack]:
    """Associate per-frame ``(x1, y1, x2, y2, score)`` face detections into persistent tracks."""
    active: list[FaceTrack] = []
    finished: list[FaceTrack] = []
    next_id = 1

    for frame_idx, (dets, t_s) in enumerate(zip(detections_per_frame, times)):
        dets_list = list(dets)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if active and dets_list:
            cost = np.full((len(active), len(dets_list)), 1e6, dtype=np.float64)
            for ti, tr in enumerate(active):
                for di, d in enumerate(dets_list):
                    bbox = (float(d[0]), float(d[1]), float(d[2]), float(d[3]))
                    iou = _bbox_iou(tr.last_bbox, bbox)
                    cdist = _center_dist_norm(tr.last_bbox, bbox)
                    if iou >= iou_threshold or cdist <= max_center_dist:
                        cost[ti, di] = (1.0 - iou) + 0.35 * cdist
            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] < 1e5:
                    d = dets_list[di]
                    active[ti].observations.append(
                        FaceObservation(frame_idx, float(t_s), (float(d[0]), float(d[1]), float(d[2]), float(d[3])),
                                        float(d[4]))
                    )
                    active[ti].missed = 0
                    matched_tracks.add(ti)
                    matched_dets.add(di)

        still_active: list[FaceTrack] = []
        for ti, tr in enumerate(active):
            if ti not in matched_tracks:
                tr.missed += 1
            if tr.missed > max_missed:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        for di, d in enumerate(dets_list):
            if di not in matched_dets:
                tr = FaceTrack(
                    track_id=next_id,
                    observations=[
                        FaceObservation(frame_idx, float(t_s), (float(d[0]), float(d[1]), float(d[2]), float(d[3])),
                                        float(d[4]))
                    ],
                )
                next_id += 1
                active.append(tr)

    all_tracks = [t for t in (finished + active) if len(t.observations) >= min_track_len]
    all_tracks.sort(key=lambda t: t.track_id)
    return all_tracks


def _crop_face(rgb: np.ndarray, bbox: tuple[float, float, float, float], margin: float = 0.25) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    cx1 = max(0, int(round(x1 - mx)))
    cy1 = max(0, int(round(y1 - my)))
    cx2 = min(w, int(round(x2 + mx)))
    cy2 = min(h, int(round(y2 + my)))
    if cx2 <= cx1 or cy2 <= cy1:
        return rgb
    return np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])


def _yunet_multi_detector(score_threshold: float = 0.65):
    """Build a multi-face YuNet detector returning all faces ``(x1, y1, x2, y2, score)`` per frame."""
    import cv2

    from forensix.hub import fetch
    from forensix.identity.face import YUNET

    det = cv2.FaceDetectorYN.create(str(fetch(YUNET)), "", (DETECT_SIZE, DETECT_SIZE), score_threshold, 0.3, 5000)

    def detect_all(rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        h, w = rgb.shape[:2]
        s = min(DETECT_SIZE / w, DETECT_SIZE / h)
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), np.uint8)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas[:nh, :nw] = cv2.resize(
            np.ascontiguousarray(rgb[:, :, ::-1]),
            (nw, nh),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
        )
        _, faces = det.detect(canvas)
        if faces is None or not len(faces):
            return []
        out = []
        for f in faces:
            x, y, bw, bh, score = float(f[0] / s), float(f[1] / s), float(f[2] / s), float(f[3] / s), float(f[-1])
            out.append((x, y, x + bw, y + bh, score))
        return out

    return detect_all


def analyze_faces(
    video_or_frames: str | PathLike | Sequence[np.ndarray],
    detector,
    *,
    times: Sequence[float] | None = None,
    n_frames: int = 16,
    margin: float = 0.25,
    batch_size: int = 16,
    min_track_len: int = 1,
    face_detector: Callable[[np.ndarray], Sequence[tuple[float, float, float, float, float]]] | None = None,
) -> MultiFaceReport:
    """Detect and track every face in a video (or frame sequence) and score each face track.

    Args:
        video_or_frames: Path to a video file, or a sequence of ``(H, W, 3)`` uint8 RGB frames.
        detector: Any ForensiX image/face detector implementing ``predict_batch(crops, batch_size=...)``.
        times: Optional timestamps (seconds) when passing a sequence of frames.
        n_frames: Number of evenly spaced frames to sample from a video file.
        margin: Relative crop margin added around each face bounding box.
        batch_size: Batch size for scoring crops through ``detector``.
        min_track_len: Drop spurious tracks shorter than this many observations.
        face_detector: Optional custom multi-face detector ``(rgb) -> [(x1, y1, x2, y2, score), ...]``.
    """
    if isinstance(video_or_frames, (str, PathLike)):
        import cv2
        from forensix.video.io import read_frames

        frames, frame_indices = read_frames(video_or_frames, n_frames)
        cap = cv2.VideoCapture(str(video_or_frames))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap.release()
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        frame_times = [float(i) / fps for i in frame_indices]
    else:
        frames = list(video_or_frames)
        frame_times = list(times) if times is not None else [float(i) for i in range(len(frames))]

    detect_fn = face_detector or _yunet_multi_detector()
    dets_per_frame = [detect_fn(f) for f in frames]
    tracks = track_detections(dets_per_frame, frame_times, min_track_len=min_track_len)

    # Batch-score every face crop across all tracks in one pass
    crops: list[np.ndarray] = []
    obs_refs: list[FaceObservation] = []
    for tr in tracks:
        for obs in tr.observations:
            crops.append(_crop_face(frames[obs.frame_idx], obs.bbox, margin=margin))
            obs_refs.append(obs)

    if crops:
        preds = detector.predict_batch(crops, batch_size=batch_size)
        for obs, pred in zip(obs_refs, preds):
            obs.fake_prob = float(pred.fake_prob)

    threshold = float(getattr(detector, "threshold", 0.5) or 0.5)
    return MultiFaceReport(
        detector=getattr(detector, "name", "detector"),
        n_frames_sampled=len(frames),
        tracks=tracks,
        threshold=threshold,
    )
