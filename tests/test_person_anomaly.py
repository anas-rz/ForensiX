"""person-anomaly (forensix.identity.anomaly) and the browser studio's shared file format."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import forensix
from forensix.identity.anomaly import ENCODERS, FORMAT, THRESHOLDS, PersonAnomaly, kind_of

STUDIO = Path(forensix.__file__).parent / "server" / "static" / "studio"


def person(rng, center, n, spread=0.05):
    """Unit embeddings scattered around ``center``."""
    e = center + spread * rng.standard_normal((n, len(center)))
    return e / np.linalg.norm(e, axis=1, keepdims=True)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def unit(rng, d=128):
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def test_enrolled_person_passes_and_others_are_flagged(rng):
    alice, bob = unit(rng), unit(rng)
    m = PersonAnomaly.from_embeddings("alice", "face", person(rng, alice, 40), groups=np.repeat(np.arange(4), 10))
    same = m.score_embeddings(person(rng, alice, 6))
    other = m.score_embeddings(person(rng, bob, 6))
    assert same["similarity"] > THRESHOLDS["face"] > other["similarity"]
    assert same["person_percentile"] > 0.05 and other["person_percentile"] == 0.0
    assert m.n_files == 4 and m.calibration["folds"] == 4          # leave one file out
    q = m.calibration["oof_similarity_quantiles"]
    assert len(q) == 21 and q == sorted(q)


def test_single_file_falls_back_to_blocks(rng):
    m = PersonAnomaly.from_embeddings("a", "voice", person(rng, unit(rng, 192), 9), groups=np.zeros(9))
    assert m.n_files == 1 and m.calibration["folds"] == 3


def test_too_few_samples(rng):
    with pytest.raises(ValueError, match="at least 2"):
        PersonAnomaly.from_embeddings("a", "face", person(rng, unit(rng), 1))


def test_round_trip_and_registry(tmp_path, rng):
    m = PersonAnomaly.from_embeddings("alice", "voice", person(rng, unit(rng, 192), 12))
    path = m.save(tmp_path / "alice.json")
    d = json.loads(path.read_text())
    assert d["format"] == FORMAT and d["encoder"] == ENCODERS["voice"] and d["trained_in"] == "python"
    loaded = forensix.load("person-anomaly", weights_path=path)
    assert isinstance(loaded, PersonAnomaly) and loaded.person == "alice"
    np.testing.assert_allclose(loaded.centroid, m.centroid, atol=1e-6)
    assert loaded.calibration == m.calibration and loaded.threshold == pytest.approx(1 - THRESHOLDS["voice"])
    with pytest.raises(ValueError, match="person file"):
        forensix.load("person-anomaly")


def test_loads_a_browser_made_file(tmp_path, rng):
    """The studio writes the same keys (engine.js PersonModel.toJSON)."""
    c = unit(rng)
    browser = {"format": FORMAT, "kind": "face", "person": "bob", "encoder": ENCODERS["face"], "created": "2026-11-11",
               "trained_in": "browser", "centroid": c.round(7).tolist(), "threshold_similarity": 0.363,
               "calibration": {"oof_similarity_quantiles": np.linspace(0.6, 0.95, 21).round(5).tolist(), "oof_n": 30, "folds": 3},
               "n_enroll": 30, "n_files": 5}
    p = tmp_path / "bob.face.forensix.json"; p.write_text(json.dumps(browser))
    m = PersonAnomaly.load(p)
    assert m.meta["trained_in"] == "browser" and m.n_files == 5
    assert m.person_percentile(0.5) == 0.0 and m.person_percentile(0.99) == 1.0
    assert m.person_percentile(0.775) == pytest.approx(0.5, abs=0.01)
    assert set(m.to_dict()) == set(browser)


def test_rejects_other_formats_and_encoders(tmp_path, rng):
    d = PersonAnomaly.from_embeddings("a", "face", person(rng, unit(rng), 5)).to_dict()
    (tmp_path / "x.json").write_text(json.dumps({**d, "format": "something/1"}))
    with pytest.raises(ValueError, match="not a"):
        PersonAnomaly.load(tmp_path / "x.json")
    (tmp_path / "y.json").write_text(json.dumps({**d, "encoder": "other-net"}))
    with pytest.raises(ValueError, match="encoder"):
        PersonAnomaly.load(tmp_path / "y.json")


def test_predict_uses_the_encoder(rng):
    alice = unit(rng)
    m = PersonAnomaly.from_embeddings("alice", "face", person(rng, alice, 20))

    class Stub:
        def __init__(self, e): self.e = e
        def embed_media(self, media): return self.e, [0.0, 0.5, 1.0], 4

    m._encoder = Stub(person(rng, alice, 3))
    p = m.predict("clip.mp4")
    assert p.model == "person-anomaly" and p.score_type == "anomaly" and not p.is_fake
    assert p.threshold == pytest.approx(1 - 0.363) and p.details["frames_without_face"] == 1
    assert len(p.segment_fake_probs) == 3
    m._encoder = Stub(person(rng, unit(rng), 3))
    assert m.predict("clip.mp4").is_fake
    m._encoder = Stub(np.zeros((0, 128), np.float32))
    with pytest.raises(ValueError, match="No face"):
        m.predict("clip.mp4")


def test_kind_of():
    assert kind_of("a.wav") == "voice" and kind_of("a.MP3") == "voice"
    assert kind_of("a.jpg") == "face" and kind_of("a.mp4") == "face"
    assert kind_of(np.zeros(16000)) == "voice" and kind_of(np.zeros((8, 8, 3))) == "face"


def test_studio_matches_python_constants():
    js = (STUDIO / "engine.js").read_text()
    assert f'FORMAT = "{FORMAT}"' in js
    for k, v in ENCODERS.items():
        assert re.search(rf'{k}: "{re.escape(v)}"', js)
    for k, v in THRESHOLDS.items():
        assert re.search(rf"{k}: {v}\b", js)
    html = (STUDIO / "index.html").read_text()
    assert 'src="studio.js"' in html and 'href="../style.css"' in html


def test_server_serves_studio_and_exports_ecapa_once(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import forensix.identity.anomaly as A
    from forensix.server import ServerConfig, create_app

    monkeypatch.setenv("FORENSIX_CACHE", str(tmp_path))
    calls = []

    def fake_export(path):
        calls.append(path); Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_bytes(b"onnx")
        return Path(path)

    monkeypatch.setattr(A, "export_ecapa_onnx", fake_export)
    c = TestClient(create_app(ServerConfig(device="cpu")))
    assert c.get("/ui/studio/").status_code == 200
    assert "ForensiX Studio" in c.get("/ui/studio/").text
    for _ in range(2):
        r = c.get("/ui/studio/models/ecapa.onnx")
        assert r.status_code == 200 and r.content == b"onnx"
    assert len(calls) == 1


def test_multi_prototype_handles_multi_pose_person(rng):
    # A person photographed in 3 distinct conditions (front, profile, outdoor)
    # whose global centroid is diluted, while prototypes preserve each mode.
    c1, c2, c3 = unit(rng), unit(rng), unit(rng)
    # Correlate them moderately so they look like poses of one person (~0.55 cosine)
    base = unit(rng)
    poses = [0.65 * base + 0.75 * c for c in (c1, c2, c3)]
    poses = [p / np.linalg.norm(p) for p in poses]
    enroll = np.vstack([person(rng, p, 12, spread=0.03) for p in poses])
    groups = np.repeat(np.arange(3), 12)

    m_proto = PersonAnomaly.from_embeddings("alice", "face", enroll, groups=groups, use_prototypes=True)
    m_single = PersonAnomaly.from_embeddings("alice", "face", enroll, groups=groups, use_prototypes=False)
    assert m_proto.prototypes is not None and len(m_proto.prototypes) >= 2

    test_pose = person(rng, poses[0], 5, spread=0.03)
    s_proto = m_proto.score_embeddings(test_pose)
    s_single = m_single.score_embeddings(test_pose)
    assert s_proto["similarity"] > s_single["similarity"] + 0.05
    assert s_proto["verdict"] == "real"

    # Impostor is still rejected cleanly
    impostor = m_proto.score_embeddings(person(rng, unit(rng), 5, spread=0.03))
    assert impostor["verdict"] == "fake"


def test_three_state_verdict_and_partial_manipulation(rng):
    alice, bob = unit(rng), unit(rng)
    m = PersonAnomaly.from_embeddings("alice", "face", person(rng, alice, 24, spread=0.04))

    # 1. Borderline similarity -> explicitly "unsure" with explanation
    # Construct vector with cosine ~0.42 to alice (above 0.363 threshold, below unsure_upper)
    orth = bob - float(bob @ alice) * alice
    orth /= np.linalg.norm(orth)
    borderline = 0.42 * alice + np.sqrt(1.0 - 0.42**2) * orth
    res = m.score_embeddings(np.tile(borderline, (5, 1)))
    assert res["verdict"] == "unsure"
    assert res["unsure_reason"] and "uncertain band" in res["unsure_reason"]

    # 2. Partial deepfake: 6 real frames + 3 impostor frames (median looks real, 33% drop below threshold -> "unsure")
    mixed = np.vstack([person(rng, alice, 6, spread=0.03), person(rng, bob, 3, spread=0.03)])
    res_partial = m.score_embeddings(mixed)
    assert res_partial["verdict"] == "unsure"
    assert "partial manipulation" in res_partial["unsure_reason"]


def test_contrastive_adapter_refines_close_lookalike(tmp_path, rng):
    alice = unit(rng)
    orth = unit(rng)
    orth = orth - float(orth @ alice) * alice
    orth /= np.linalg.norm(orth)
    # Close lookalike / voice clone with ~0.62 cosine to alice (above raw population floor)
    clone = 0.62 * alice + np.sqrt(1.0 - 0.62**2) * orth

    real_e = person(rng, alice, 20, spread=0.04)
    clone_e = person(rng, clone, 12, spread=0.04)
    m = PersonAnomaly.from_embeddings("alice", "face", real_e)
    m.refine_with_negatives(real_e, clone_e)

    # Save & reload preserves prototypes and adapter cleanly
    p = m.save(tmp_path / "alice_refined.json")
    loaded = PersonAnomaly.load(p)
    assert loaded.adapter is not None and loaded.adapter["n_neg"] == 12

    r_real = loaded.score_embeddings(person(rng, alice, 5, spread=0.04))
    r_clone = loaded.score_embeddings(person(rng, clone, 5, spread=0.04))
    assert r_real["verdict"] == "real" and r_real["adapter_fake_prob"] < 0.2
    assert r_clone["verdict"] == "fake" and r_clone["adapter_fake_prob"] > 0.8


def test_audiovisual_joint_model_roundtrip_and_verdicts(tmp_path, rng):
    alice_f, bob_f = unit(rng, 128), unit(rng, 128)
    alice_v, bob_v = unit(rng, 192), unit(rng, 192)
    face_m = PersonAnomaly.from_embeddings("alice", "face", person(rng, alice_f, 16, spread=0.04))
    voice_m = PersonAnomaly.from_embeddings("alice", "voice", person(rng, alice_v, 16, spread=0.04))
    av = PersonAnomaly.from_submodels("alice", face_m, voice_m)

    p = av.save(tmp_path / "alice.av.json")
    loaded = PersonAnomaly.load(p)
    assert loaded.kind == "audiovisual" and set(loaded.submodels) == {"face", "voice"}

    class Stub:
        def __init__(self, e): self.e = e
        def embed_media(self, media, reference=None): return self.e, [0.0, 0.5, 1.0], 3

    # Real face + real voice -> real
    loaded.submodels["face"]._encoder = Stub(person(rng, alice_f, 3, spread=0.03))
    loaded.submodels["voice"]._encoder = Stub(person(rng, alice_v, 3, spread=0.03))
    pred_ok = loaded.predict("clip.mp4")
    assert pred_ok.details["verdict"] == "real" and not pred_ok.is_fake

    # Real face + cloned voice -> fake!
    loaded.submodels["voice"]._encoder = Stub(person(rng, bob_v, 3, spread=0.03))
    pred_voice_clone = loaded.predict("clip.mp4")
    assert pred_voice_clone.details["verdict"] == "fake" and pred_voice_clone.is_fake
    assert "voice" in pred_voice_clone.details["unsure_reason"]

    # Real face + silent/no voice -> unsure (honest abstention when modality missing)
    loaded.submodels["voice"]._encoder = Stub(np.zeros((0, 192), np.float32))
    pred_missing = loaded.predict("clip.mp4")
    assert pred_missing.details["verdict"] == "unsure" and pred_missing.threshold is None


def test_studio_ui_has_audiovisual_record_and_refine():
    html = (STUDIO / "index.html").read_text()
    js = (STUDIO / "studio.js").read_text()
    engine = (STUDIO / "engine.js").read_text()
    assert 'data-v="audiovisual"' in html
    assert 'id="record-real"' in html
    assert 'id="refine-fakes"' in html
    assert "fitPrototypes" in engine and "fitLogisticAdapter" in engine and "fitAudioVisual" in engine
    assert "verdict-unsure" in (STUDIO / "studio.css").read_text()
    assert "getUserMedia" in js and "refineWithNegatives" in js
