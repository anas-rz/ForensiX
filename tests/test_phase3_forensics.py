"""Tests for Phase 3 Forensics Depth:
- Unified Verdict & Policy Engine (Python + HTTP API)
- Pixel-level manipulation localization (img-localize + patch attribution + overlays)
- Multi-face tracking and per-face video attribution
- Social-media laundering and channel robustness suite
"""

import io

import numpy as np
import pytest
from PIL import Image
from torch import nn
from torchvision import transforms

import forensix
from forensix.audio.detector import AudioDetector
from forensix.image.detector import ImageDetector
from forensix.image.localize import ImageLocalizer, localize_with_detector, render_heatmap_overlay
from forensix.policy import evaluate_policy, get_policy, list_policies
from forensix.robustness import (
    AUDIO_TRANSFORMS,
    IMAGE_TRANSFORMS,
    evaluate_robustness,
    launder_audio,
    launder_image,
    robustness_to_markdown,
)
from forensix.types import Prediction
from forensix.video.multiface import analyze_faces, track_detections


class _ToyBrightness(ImageDetector):
    def _fake_probs(self, batch):
        return batch.mean(dim=(1, 2, 3))


class _ToyLoudness(AudioDetector):
    def _fake_probs(self, windows):
        return windows.abs().mean(dim=1)


# -- 1. Unified Verdict & Policy Engine -------------------------------------------------------

def test_policy_provenance_hierarchy_and_conflict_escalation():
    # C2PA tampering overrides a low statistical detector score
    res = {
        "commfor": {"status": "ok", "family": "image", "score": 0.12, "threshold": 0.5, "label": "real"},
        "c2pa": {
            "status": "ok", "family": "provenance", "score": 1.0, "label": "fake",
            "provenance": {"verdict": "tampered", "summary": "Modified after signing"},
        },
    }
    v = evaluate_policy(res, "default")
    assert v["action"] == "block" and v["verdict"] == "fake" and v["primary_tier"] == "provenance"

    # EU AI Act Art. 50 friendly: signed C2PA AI declaration gets 'label_ai' under trust_and_safety
    res_ai = {
        "c2pa": {
            "status": "ok", "family": "provenance", "score": 1.0, "label": "fake",
            "provenance": {"verdict": "ai_generated", "summary": "Signed AI generation"},
        },
    }
    v_ts = evaluate_policy(res_ai, "trust_and_safety")
    assert v_ts["action"] == "label_ai" and v_ts["verdict"] == "fake"
    assert evaluate_policy(res_ai, "kyc_strict")["action"] == "block"

    # Verified C2PA capture + low detector -> allow
    res_real = {
        "commfor": {"status": "ok", "family": "image", "score": 0.08, "threshold": 0.5, "label": "real"},
        "c2pa": {
            "status": "ok", "family": "provenance", "score": 0.0, "label": "real",
            "provenance": {"verdict": "verified_capture", "summary": "Trusted camera capture"},
        },
    }
    assert evaluate_policy(res_real, "newsroom_verify")["action"] == "allow"

    # Verified C2PA capture vs high detector score -> conflict -> escalate_human
    res_conflict = {
        "commfor": {"status": "ok", "family": "image", "score": 0.93, "threshold": 0.5, "label": "fake"},
        "c2pa": {
            "status": "ok", "family": "provenance", "score": 0.0, "label": "real",
            "provenance": {"verdict": "verified_capture", "summary": "Trusted camera capture"},
        },
    }
    vc = evaluate_policy(res_conflict, "newsroom_verify")
    assert vc["action"] == "escalate_human" and vc["verdict"] == "conflict" and vc["conflicts"]


def test_policy_predictions_conformal_identity_and_presets():
    # Works directly on Python Prediction objects
    cal_uncertain = Prediction(
        "commfor", 0.55, threshold=0.5,
        details={"prediction_set": ["real", "fake"], "p_real": 0.2, "p_fake": 0.3, "alpha": 0.05},
    )
    vu = evaluate_policy([cal_uncertain], "default")
    assert vu["verdict"] == "uncertain" and vu["action"] == "escalate_human"

    # Identity mismatch blocks under kyc_strict, escalates under default
    id_fail = {
        "id-face": {"status": "ok", "family": "identity", "score": 0.82, "threshold": 0.6, "label": "fake"},
        "commfor": {"status": "ok", "family": "image", "score": 0.15, "threshold": 0.5, "label": "real"},
    }
    assert evaluate_policy(id_fail, "kyc_strict")["action"] == "block"
    assert evaluate_policy(id_fail, "kyc_strict")["primary_tier"] == "identity"
    assert evaluate_policy(id_fail, "default")["action"] == "escalate_human"

    # Newsroom policy escalates edited metadata traces
    edited = {
        "commfor": {"status": "ok", "family": "image", "score": 0.10, "threshold": 0.5, "label": "real"},
        "metadata": {
            "status": "ok", "family": "provenance", "score": 0.5, "label": None,
            "provenance": {"verdict": "edited", "summary": "Edited in Photoshop"},
        },
    }
    assert evaluate_policy(edited, "newsroom_verify")["action"] == "escalate_human"
    assert evaluate_policy(edited, "trust_and_safety")["action"] == "allow"

    assert len(list_policies()) >= 5
    with pytest.raises(ValueError, match="Unknown policy"):
        get_policy("nonexistent")


# -- 2. Pixel-Level Manipulation Localization -------------------------------------------------

def test_image_localizer_detects_spliced_region_and_renders_overlay():
    rng = np.random.default_rng(7)
    # Clean image with uniform natural-like sensor noise
    clean = np.clip(128 + rng.normal(0, 8.0, (192, 192, 3)), 0, 255).astype(np.uint8)
    # Locally manipulated image: splice a smooth / differently-noised bright-textured patch in bottom-right
    spliced = clean.copy()
    patch = np.clip(128 + rng.normal(0, 42.0, (56, 56, 3)), 0, 255).astype(np.uint8)
    spliced[112:168, 112:168] = patch

    loc = forensix.load("img-localize")
    assert isinstance(loc, ImageLocalizer)
    assert "img-localize" in forensix.list_models("localization")

    p_clean = loc.predict(clean)
    p_spliced = loc.predict(spliced)
    assert p_spliced.fake_prob > p_clean.fake_prob + 0.25
    assert p_spliced.details["n_regions"] >= 1
    top_box = p_spliced.details["regions"][0]["bbox"]
    # Top detected region should overlap the bottom-right spliced quadrant [0.58, 0.58, 0.88, 0.88]
    assert top_box[2] > 0.55 and top_box[3] > 0.55

    overlay = render_heatmap_overlay(spliced, p_spliced.details["heatmap"])
    assert overlay.size == (192, 192) and overlay.mode == "RGB"


def test_localize_with_arbitrary_neural_detector():
    t = transforms.Compose([transforms.CenterCrop(16), transforms.ToTensor()])
    det = _ToyBrightness("toy-bright", nn.Identity(), t)
    # Dark image with bright manipulated top-left corner
    img = np.full((128, 128, 3), 20, dtype=np.uint8)
    img[0:48, 0:48] = 240
    out = localize_with_detector(det, img, grid=4)
    hm = np.array(out["heatmap"])
    assert hm.shape == (4, 4)
    assert hm[0, 0] > 0.8 and hm[3, 3] < 0.2
    assert out["regions"] and out["regions"][0]["bbox"][0] == 0.0 and out["regions"][0]["bbox"][1] == 0.0


# -- 3. Multi-Face Tracking & Per-Face Attribution --------------------------------------------

def test_multiface_tracks_and_catches_secondary_deepfaked_speaker():
    t = transforms.Compose([transforms.CenterCrop(16), transforms.ToTensor()])
    det = _ToyBrightness("toy-face", nn.Identity(), t, threshold=0.5)

    # 6 frames: large foreground face (real=dark=30) on left, smaller secondary face (fake=bright=230) on right
    frames = []
    for f in range(6):
        frame = np.full((120, 200, 3), 120, dtype=np.uint8)
        # Person 1 (large, dark = real), drifting slightly right
        x1 = 10 + f * 2
        frame[20:90, x1 : x1 + 70] = 30
        # Person 2 (smaller, bright = fake), drifting slightly left
        x2 = 140 - f * 2
        frame[35:75, x2 : x2 + 40] = 230
        frames.append(frame)

    def mock_detector(rgb):
        # Find frame index from x1 shift isn't needed; detect dark & bright boxes deterministically
        gray = rgb.mean(axis=2)
        ys1, xs1 = np.where(gray < 60)
        ys2, xs2 = np.where(gray > 190)
        return [
            (float(xs1.min()), float(ys1.min()), float(xs1.max() + 1), float(ys1.max() + 1), 0.99),
            (float(xs2.min()), float(ys2.min()), float(xs2.max() + 1), float(ys2.max() + 1), 0.95),
        ]

    report = analyze_faces(frames, det, margin=0.0, face_detector=mock_detector)
    assert len(report.tracks) == 2
    assert all(len(tr.observations) == 6 for tr in report.tracks)
    # Track 1 (large foreground) is real, Track 2 (smaller secondary) is fake
    assert report.tracks[0].mean_fake_prob < 0.25
    assert report.tracks[1].mean_fake_prob > 0.80
    assert report.suspicious_track_ids == [2]
    # Clip-level prediction catches the fake despite the largest face being real!
    pred = report.to_prediction()
    assert pred.label == "fake" and pred.fake_prob > 0.80


def test_track_detections_handles_occlusion_gap():
    dets = [
        [(10, 10, 50, 50, 0.9)],
        [],  # brief occlusion
        [(12, 11, 52, 51, 0.9)],
    ]
    tracks = track_detections(dets, [0.0, 0.5, 1.0], max_missed=2)
    assert len(tracks) == 1 and len(tracks[0].observations) == 2


# -- 4. Laundering Robustness Suite -----------------------------------------------------------

def test_robustness_suite_image_and_audio():
    t = transforms.Compose([transforms.CenterCrop(16), transforms.ToTensor()])
    img_det = _ToyBrightness("toy-img", nn.Identity(), t)
    reals = [np.full((64, 64, 3), 40 + i * 5, dtype=np.uint8) for i in range(4)]
    fakes = [np.full((64, 64, 3), 210 + i * 5, dtype=np.uint8) for i in range(4)]

    # Sanity-check every image transform executes cleanly
    for name in IMAGE_TRANSFORMS:
        out = launder_image(reals[0], name)
        assert isinstance(out, Image.Image) and out.mode == "RGB"

    rep = evaluate_robustness(
        img_det, reals, fakes,
        transforms=["clean", "jpeg_q50", "resize_0.5x", "whatsapp_sim", "gaussian_noise"],
    )
    assert rep["clean_auc"] == 1.0
    assert rep["mean_degraded_auc"] == 1.0
    assert rep["retention_ratio"] == 1.0
    md = robustness_to_markdown(rep)
    assert "Robustness Matrix" in md and "whatsapp_sim" in md

    # Audio laundering transforms & evaluator
    sr = 16000
    tt = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    real_wavs = [0.1 * np.sin(2 * np.pi * (200 + i * 20) * tt) for i in range(3)]
    fake_wavs = [0.7 * np.sin(2 * np.pi * (200 + i * 20) * tt) for i in range(3)]
    for name in AUDIO_TRANSFORMS:
        w, out_sr = launder_audio(real_wavs[0], sr, name)
        assert out_sr == sr and w.dtype == np.float32 and len(w) > 0

    aud_det = _ToyLoudness("toy-aud", nn.Identity(), 16000)
    aud_rep = evaluate_robustness(
        aud_det, real_wavs, fake_wavs,
        transforms=["clean", "resample_8k", "lowpass_3400hz", "telephony_sim"],
    )
    assert aud_rep["clean_auc"] == 1.0 and aud_rep["mean_degraded_auc"] >= 0.9


# -- 5. HTTP API Policy & Localization Integration --------------------------------------------

def test_server_policies_and_localization_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    from forensix.server import ServerConfig, create_app

    rng = np.random.default_rng(11)
    arr = np.clip(128 + rng.normal(0, 8.0, (128, 128, 3)), 0, 255).astype(np.uint8)
    arr[70:110, 70:110] = np.clip(128 + rng.normal(0, 45.0, (40, 40, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    cfg = ServerConfig(default_models={"image": ["img-localize", "metadata"]}, default_policy="default")
    with TestClient(create_app(cfg)) as c:
        pols = c.get("/v1/policies").json()
        assert pols["default_policy"] == "default"
        assert any(p["name"] == "kyc_strict" for p in pols["policies"])

        r = c.post("/v1/detect", files={"file": ("edit.png", img_bytes)},
                   data={"models": "img-localize,metadata", "policy": "kyc_strict", "details": "true"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["results"]["img-localize"]["status"] == "ok"
        assert "heatmap" in body["results"]["img-localize"]["details"]
        assert body["verdict"]["policy"] == "kyc_strict"
        assert body["verdict"]["action"] in {"block", "escalate_human", "allow", "flag"}

        # Unknown policy rejected with 400
        bad = c.post("/v1/detect", files={"file": ("edit.png", img_bytes)}, data={"policy": "nope"})
        assert bad.status_code == 400


def test_policy_honors_unsure_from_identity_and_physics():
    # 1. Borderline / unsure person-anomaly must escalate, never return "allow"/"real"
    id_unsure = Prediction(
        model="person-anomaly",
        fake_prob=0.55,
        threshold=0.637,
        score_type="anomaly",
        details={
            "person": "alice",
            "verdict": "unsure",
            "unsure_reason": "Similarity 0.450 is inside the uncertain band [0.363, 0.560]",
        },
    )
    out = evaluate_policy([id_unsure], policy="default")
    assert out["verdict"] == "uncertain"
    assert out["action"] == "escalate_human"
    assert "person-anomaly" in out["evidence_summary"]["identity"]["uncertain"]
    assert any("uncertain band" in r for r in out["reasons"])

    # 2. Uncalibrated provisional physics alone must abstain honestly, never certify real
    phys_unsure = Prediction(
        model="phys-lighting",
        fake_prob=0.1,
        threshold=None,
        score_type="anomaly",
        details={
            "scoring": "provisional",
            "verdict": "unsure",
            "unsure_reason": "Uncalibrated provisional priors cannot certify authenticity alone",
        },
    )
    out_p = evaluate_policy([phys_unsure], policy="default")
    assert out_p["verdict"] == "uncertain"
    assert out_p["action"] == "escalate_human"
    assert "phys-lighting" in out_p["evidence_summary"]["physics"]["uncertain"]
    assert any("Uncalibrated provisional" in r for r in out_p["reasons"])
