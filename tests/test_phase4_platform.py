"""End-to-end real-world tests for Phase 4 Differentiators:
- Real-time WebSocket audio & video streaming (WS /v1/stream/audio, WS /v1/stream/video)
- Cryptographic forensic dossiers (JSON-LD, HTML with heatmap overlay, Markdown, tamper verification)
- Perceptual-hash / C2PA soft-binding recovery across JPEG recompression & resizing (SQLite)
- Human-in-the-Loop (HITL) analyst review queue, auto-enqueue, resolution & CSV export (SQLite)
- Structural PDF document forgery forensics (doc-pdf) via Python API and HTTP server
"""

import io
import json

import numpy as np
import pytest
from PIL import Image
from torch import nn
from torchvision import transforms

import forensix
from forensix.audio.detector import AudioDetector
from forensix.dossier import build_dossier, dossier_to_html, dossier_to_markdown, verify_dossier
from forensix.image.detector import ImageDetector
from forensix.provenance.soft_binding import SoftBindingStore, audio_phash, hamming_distance, image_phash
from forensix.registry import _REGISTRY, ModelSpec, register
from forensix.robustness import launder_image
from forensix.types import Prediction

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402
from forensix.server import ServerConfig, create_app  # noqa: E402


class _ToyImage(ImageDetector):
    def _fake_probs(self, batch):
        return batch.mean(dim=(1, 2, 3))


class _ToyAudio(AudioDetector):
    def _fake_probs(self, windows):
        return windows.abs().mean(dim=1)


@pytest.fixture
def toy_stream_models():
    t = transforms.Compose([transforms.CenterCrop(8), transforms.ToTensor()])
    specs = [
        ModelSpec("p4-img", "image", lambda w, device="cpu": _ToyImage("p4-img", nn.Identity(), t, device),
                  None, "MIT", "", "", "toy"),
        ModelSpec("p4-aud", "audio", lambda w, device="cpu": _ToyAudio("p4-aud", nn.Identity(), 16000, device),
                  None, "MIT", "", "", "toy"),
    ]
    for s in specs:
        register(s)
    yield
    for s in specs:
        _REGISTRY.pop(s.name, None)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# -- 1. Real-Time WebSocket Audio & Video Streaming ------------------------------------------

def test_websocket_audio_and_video_streaming(toy_stream_models):
    cfg = ServerConfig(
        api_key="stream-secret",
        default_models={"audio": ["p4-aud"], "image": ["p4-img"]},
        warmup=False,
    )
    with TestClient(create_app(cfg)) as c:
        # Unauthenticated WebSocket rejected
        with pytest.raises(Exception):
            with c.websocket_connect("/v1/stream/audio?models=p4-aud"):
                pass

        # Authenticated live PCM audio stream (int16 16 kHz)
        with c.websocket_connect(
            "/v1/stream/audio?models=p4-aud&api_key=stream-secret&window_s=1.0&hop_s=0.5&min_window_s=0.5&policy=contact_center_fraud"
        ) as ws:
            ready = ws.receive_json()
            assert ready["event"] == "ready" and ready["models"] == ["p4-aud"]

            # Send 0.5 s of quiet audio (real) -> expect low score
            quiet = (np.full(8000, 0.05, dtype=np.float32) * 32767).astype("<i2").tobytes()
            ws.send_bytes(quiet)
            ev1 = ws.receive_json()
            assert ev1["event"] == "score" and ev1["chunk"] == 1
            assert ev1["results"]["p4-aud"]["score"] < 0.15
            assert ev1["verdict"]["action"] == "allow"

            # Send 1.0 s of loud audio (fake) -> rolling EMA rises & policy blocks
            loud = (np.full(16000, 0.9, dtype=np.float32) * 32767).astype("<i2").tobytes()
            ws.send_bytes(loud)
            ev2 = ws.receive_json()
            assert ev2["results"]["p4-aud"]["score"] > 0.8
            assert ev2["ema_risk"] > ev1["ema_risk"]
            assert ev2["verdict"]["action"] == "block"

            # Reset + close control messages
            ws.send_json({"type": "reset"})
            assert ws.receive_json()["event"] == "reset"
            ws.send_json({"type": "close"})

        # Authenticated live JPEG/PNG video frame stream
        with c.websocket_connect(
            "/v1/stream/video?models=p4-img&sample_every=2&policy=kyc_strict",
            headers={"X-API-Key": "stream-secret"},
        ) as ws:
            assert ws.receive_json()["event"] == "ready"
            # Frame 1 scored (dark = real), Frame 2 skipped (sample_every=2), Frame 3 scored (bright = fake)
            ws.send_bytes(_png_bytes(np.full((32, 32, 3), 20, dtype=np.uint8)))
            f1 = ws.receive_json()
            assert f1["event"] == "frame_score" and f1["frame"] == 1 and f1["verdict"]["action"] == "allow"

            ws.send_bytes(_png_bytes(np.full((32, 32, 3), 120, dtype=np.uint8)))  # skipped
            ws.send_bytes(_png_bytes(np.full((32, 32, 3), 240, dtype=np.uint8)))  # scored
            f3 = ws.receive_json()
            assert f3["frame"] == 3 and f3["results"]["p4-img"]["score"] > 0.9
            assert f3["verdict"]["action"] == "block"


# -- 2. Cryptographic Forensic Dossier & Chain of Custody ------------------------------------

def test_dossier_signing_tamper_detection_and_http_exports(tmp_path):
    photo = tmp_path / "evidence.jpg"
    photo.write_bytes(open("tests/data/face_public_domain.jpg", "rb").read())

    loc_pred = forensix.load("img-localize").predict(photo)
    dossier = build_dossier(
        results={"img-localize": loc_pred, "commfor": Prediction("commfor", 0.91)},
        media_path=photo,
        policy="newsroom_verify",
        case_id="CASE-2026-0042",
        analyst="detective.smith",
        signing_secret="dossier-hmac-key",
        signing_key_id="k-2026",
    )
    assert dossier["chain_of_custody"]["sha256"] and dossier["chain_of_custody"]["sha512"]
    assert dossier["artifacts"].get("localization_overlay_png_base64")
    assert verify_dossier(dossier, "dossier-hmac-key") is True
    assert verify_dossier(dossier, "wrong-key") is False

    # Mutating a single field invalidates the cryptographic signature
    tampered = json.loads(json.dumps(dossier))
    tampered["verdict"]["action"] = "allow"
    assert verify_dossier(tampered, "dossier-hmac-key") is False

    html_doc = dossier_to_html(dossier)
    assert "CASE-2026-0042" in html_doc and "data:image/png;base64," in html_doc and "HMAC-SHA256" in html_doc
    md_doc = dossier_to_markdown(dossier)
    assert "CASE-2026-0042" in md_doc and "Chain of Custody" in md_doc

    # End-to-end HTTP POST /v1/dossier (JSON-LD, HTML, Markdown)
    cfg = ServerConfig(dossier_signing_key="srv-sign-key", default_models={"image": ["img-localize", "metadata"]})
    with TestClient(create_app(cfg)) as c:
        r_json = c.post("/v1/dossier", files={"file": ("ev.jpg", photo.read_bytes())},
                        data={"models": "img-localize,metadata", "case_id": "CASE-99", "format": "jsonld"})
        assert r_json.status_code == 200
        assert "application/ld+json" in r_json.headers["content-type"]
        assert verify_dossier(r_json.json(), "srv-sign-key") is True

        r_html = c.post("/v1/dossier", files={"file": ("ev.jpg", photo.read_bytes())},
                        data={"models": "img-localize", "format": "html"})
        assert r_html.status_code == 200 and "<html" in r_html.text and "data:image/png;base64," in r_html.text

        r_md = c.post("/v1/dossier", files={"file": ("ev.jpg", photo.read_bytes())},
                      data={"models": "metadata", "format": "markdown"})
        assert r_md.status_code == 200 and "# ForensiX Forensic Dossier" in r_md.text


# -- 3. Perceptual-Hash / C2PA Soft-Binding Recovery Across Recompression --------------------

def test_soft_binding_recovers_stripped_c2pa_after_whatsapp_laundering(tmp_path):
    store = SoftBindingStore(tmp_path / "bindings.db")
    try:
        orig_path = "tests/data/face_public_domain.jpg"
        c2pa_manifest = {"claim_generator": "Leica M11-P", "digital_source_type": "digitalCapture"}
        reg = store.register_file(orig_path, label="real", source="nasa_archive", c2pa_manifest=c2pa_manifest)

        # Simulate WhatsApp laundering (resize + JPEG Q65 + metadata stripped -> completely different SHA-256)
        laundered_img = launder_image(orig_path, "whatsapp_sim")
        laundered_path = tmp_path / "whatsapp_stripped.jpg"
        laundered_img.save(laundered_path, format="JPEG", quality=60)

        found = store.lookup_file(laundered_path, max_distance=10)
        assert found["sha256"] != reg["sha256"]  # different file bytes
        assert found["matches"], "Perceptual hash failed to match laundered copy"
        top = found["matches"][0]
        assert top["id"] == reg["id"] and top["hamming_distance"] <= 6
        assert top["c2pa_manifest"]["claim_generator"] == "Leica M11-P"

        # Distinct person's photo should NOT match
        other_found = store.lookup_file("tests/data/other_face_public_domain.jpg", max_distance=8)
        assert not other_found["matches"]

        # Audio perceptual hash stability under mild noise
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        sig = 0.5 * np.sin(2 * np.pi * (220 + 180 * t) * t).astype(np.float32)
        h1 = audio_phash(sig, sr)
        h2 = audio_phash(sig + np.random.default_rng(0).normal(0, 0.01, sig.shape).astype(np.float32), sr)
        assert hamming_distance(h1, h2) <= 10
    finally:
        store.close()


def test_http_soft_binding_and_hitl_review_loop(tmp_path, toy_stream_models):
    cfg = ServerConfig(
        calibration_dir=str(tmp_path / "cal"),
        default_models={"image": ["p4-img"]},
        default_policy="default",
        auto_enqueue_review=True,
        warmup=False,
    )
    with TestClient(create_app(cfg)) as c:
        # 1. Soft-binding HTTP register + lookup after JPEG recompression
        orig = open("tests/data/face_public_domain.jpg", "rb").read()
        reg = c.post("/v1/bindings", files={"file": ("orig.jpg", orig)},
                     data={"label": "real", "c2pa_manifest": json.dumps({"issuer": "TrustedCam"})})
        assert reg.status_code == 201
        recomp = io.BytesIO()
        Image.open(io.BytesIO(orig)).resize((160, 160)).save(recomp, format="JPEG", quality=55)
        look = c.post("/v1/bindings/lookup", files={"file": ("recomp.jpg", recomp.getvalue())})
        assert look.status_code == 200
        assert look.json()["matches"][0]["c2pa_manifest"]["issuer"] == "TrustedCam"

        # 2. Borderline detection (pixel=128 -> score=0.50 in [0.35, 0.70)) auto-enqueues HITL review
        det = c.post("/v1/detect", files={"file": ("ambig.png", _png_bytes(np.full((32, 32, 3), 128, np.uint8)))},
                     data={"models": "p4-img", "policy": "default"}).json()
        assert det["verdict"]["verdict"] == "uncertain"
        review_id = det["review_id"]

        pending = c.get("/v1/reviews?status=pending").json()["reviews"]
        assert any(r["id"] == review_id for r in pending)

        resolved = c.post(f"/v1/reviews/{review_id}/resolve",
                          json={"label": "fake", "reviewer": "analyst.jane", "notes": "Confirmed splice"}).json()
        assert resolved["status"] == "resolved" and resolved["resolved_label"] == "fake"

        csv_export = c.get("/v1/reviews/export?format=csv").text
        assert "ambig.png,fake," in csv_export and "analyst.jane" in csv_export


# -- 4. Real Structural PDF Document Forensics (doc-pdf) -------------------------------------

def _make_clean_pdf() -> bytes:
    return (
        b"%PDF-1.7\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /BaseFont /ABCDEF+Roboto-Regular >> >> >> >> endobj\n"
        b"4 0 obj << /Producer (BankCore Statement Engine 4.2) /CreationDate (D:20260301090000Z) /ModDate (D:20260301090000Z) >> endobj\n"
        b"trailer << /Root 1 0 R /Info 4 0 R >>\nstartxref\n320\n%%EOF\n"
    )


def _make_forged_bank_pdf() -> bytes:
    base = _make_clean_pdf()
    # Add a digital signature whose ByteRange stops before the appended shadow-attack revision
    sig_end = len(base) + 120
    signed_chunk = (
        f"5 0 obj << /Type /Sig /SubFilter /adbe.pkcs7.detached /ByteRange [0 100 110 {sig_end - 110}] >> endobj\n"
        .encode("ascii")
    )
    # Shadow attack: incremental update after signing, using ILovePDF + unembedded Helvetica overlay + later ModDate
    forged_append = (
        b"6 0 obj << /Type /Font /BaseFont /Helvetica-Bold >> endobj\n"
        b"7 0 obj << /Producer (iLovePDF Editor) /CreationDate (D:20260301090000Z) /ModDate (D:20260315143000Z) >> endobj\n"
        b"trailer << /Prev 320 /Info 7 0 R >>\nstartxref\n600\n%%EOF\n"
    )
    return base + signed_chunk + forged_append


def test_pdf_document_forensics_python_and_http():
    assert "doc-pdf" in forensix.list_models("document")
    det = forensix.load("doc-pdf")

    clean_pred = det.predict(_make_clean_pdf())
    assert clean_pred.label == "real" and clean_pred.fake_prob < 0.1
    assert clean_pred.details["findings"] == []

    # Linearized PDF with 2 %%EOF markers should NOT false-alarm on incremental updates
    lin_pdf = b"%PDF-1.7\n1 0 obj << /Linearized 1 /L 500 >> endobj\n%%EOF\n2 0 obj << /Producer (BankCore) >> endobj\n%%EOF\n"
    assert det.predict(lin_pdf).details["extra_revisions"] == 0

    # Forged bank statement catches post-signature tampering, multiple producers, editor tool, date delta, font overlay
    forged_bytes = _make_forged_bank_pdf()
    forged_pred = det.predict(forged_bytes)
    codes = {f["code"] for f in forged_pred.details["findings"]}
    assert forged_pred.label == "fake" and forged_pred.fake_prob >= 0.9
    assert {
        "pdf.post_signature_modification",
        "pdf.multiple_producers",
        "pdf.editor_tool",
        "pdf.modified_after_creation",
        "pdf.mixed_font_overlay",
        "pdf.incremental_updates",
    } <= codes

    # Works seamlessly through HTTP POST /v1/detect with default document routing + kyc_strict policy
    with TestClient(create_app(ServerConfig(warmup=False))) as c:
        r = c.post("/v1/detect", files={"file": ("statement.pdf", forged_bytes)},
                   data={"policy": "kyc_strict", "details": "true"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["media"]["kind"] == "document"
        assert body["results"]["doc-pdf"]["label"] == "fake"
        assert body["verdict"]["action"] == "block"
