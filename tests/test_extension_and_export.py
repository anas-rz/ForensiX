"""Tests for ONNX browser/edge export (forensix.export) and ForensiX Shield MV3 extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from forensix.export import EXPORTABLE, export_model

REPO = Path(__file__).resolve().parents[1]
EXT = REPO / "extension"


def test_extension_manifest_is_valid_mv3_and_zero_cloud():
    manifest = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["background"]["service_worker"] == "background.js"
    assert manifest["side_panel"]["default_path"] == "panel.html"

    # Strict local-only CSP: no remote script origins allowed
    csp = manifest["content_security_policy"]["extension_pages"]
    assert "https://" not in csp and "http://" not in csp
    assert "'self'" in csp and "'wasm-unsafe-eval'" in csp

    # All referenced icons, service worker, panel, and forensic modules exist
    for icon_path in manifest["icons"].values():
        assert (EXT / icon_path).is_file(), f"missing icon {icon_path}"
    for rel in (
        "background.js",
        "content.js",
        "panel.html",
        "panel.css",
        "panel.js",
        "forensics/provenance.js",
        "forensics/localize.js",
        "forensics/voice_physics.js",
        "forensics/onnx_runner.js",
        "forensics/person_shield.js",
        "forensics/verdict.js",
    ):
        assert (EXT / rel).is_file(), f"missing extension file {rel}"

    # panel.html must load ORT strictly from local bundle, zero external CDNs
    html = (EXT / "panel.html").read_text(encoding="utf-8")
    assert "https://" not in html and "http://" not in html
    assert 'src="vendor/ort/ort.min.js"' in html
    assert 'src="panel.js"' in html


def test_extension_physics_reference_matches_packaged():
    ext_ref = EXT / "models" / "physics_reference.json"
    pkg_ref = REPO / "forensix" / "physics" / "reference.json"
    assert ext_ref.is_file(), "extension/models/physics_reference.json missing"
    assert json.loads(ext_ref.read_text()) == json.loads(pkg_ref.read_text())


def test_extension_verdict_engine_has_honest_abstention():
    verdict_js = (EXT / "forensics" / "verdict.js").read_text(encoding="utf-8")
    assert 'verdict: "unsure"' in verdict_js
    assert "refuses to guess" in verdict_js
    assert "Personal Shield" in verdict_js


def test_extension_person_shield_matches_python_constants():
    import re
    from forensix.identity.anomaly import ENCODERS, FORMAT, THRESHOLDS

    ps = (EXT / "forensics" / "person_shield.js").read_text(encoding="utf-8")
    assert f'FORMAT = "{FORMAT}"' in ps
    for k, v in ENCODERS.items():
        assert re.search(rf'{k}: "{re.escape(v)}"', ps)
    for k, v in THRESHOLDS.items():
        assert re.search(rf"{k}: {v}\b", ps)
    html = (EXT / "panel.html").read_text(encoding="utf-8")
    assert 'id="shield-upload"' in html and 'id="active-shield-bar"' in html
    assert "yunet" in EXPORTABLE and "sface" in EXPORTABLE and "ecapa" in EXPORTABLE


def test_export_rejects_unknown_model(tmp_path):
    with pytest.raises(ValueError, match="Unsupported export model"):
        export_model("nonexistent-model", tmp_path)


@pytest.mark.parametrize("model_name", ["aasist-l", "safe"])
def test_onnx_export_matches_pytorch_parity(tmp_path, model_name):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    assert model_name in EXPORTABLE
    entry = export_model(model_name, tmp_path, verify=True)
    onnx_file = tmp_path / entry["file"]
    assert onnx_file.is_file() and entry["size_bytes"] > 100_000
    assert entry["max_abs_diff"] is not None and entry["max_abs_diff"] < 1e-3
    assert len(entry["sha256"]) == 64


def test_aasist_l_onnx_scores_real_speech_identically_to_pytorch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import forensix
    from forensix.audio.detector import split_windows
    from forensix.audio.io import load_audio

    entry = export_model("aasist-l", tmp_path, verify=True)
    speech = load_audio(str(REPO / "tests" / "data" / "speech_cc0.flac"), 16000)

    # PyTorch prediction
    pt_det = forensix.load("aasist-l", device="cpu")
    pt_pred = pt_det.predict(speech, sample_rate=16000)

    # ONNX Runtime prediction on exact same windows
    sess = ort.InferenceSession(str(tmp_path / entry["file"]), providers=["CPUExecutionProvider"])
    wins = split_windows(speech, 64600)
    ort_probs = [float(sess.run(["fake_prob"], {"waveform": w[None].astype(np.float32)})[0][0]) for w in wins]
    ort_mean = float(np.mean(ort_probs))

    assert abs(pt_pred.fake_prob - ort_mean) < 1e-4
