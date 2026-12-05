"""Probability-aware voice detectors (forensix.probabilistic, keras-proba) on a tiny registered toy audio
detector (no downloads): real clips are low tones, fakes are broadband noise; out-of-distribution clips
are loud, clipped square waves."""

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

pytest.importorskip("keras_proba")

import forensix  # noqa: E402
from forensix import probabilistic  # noqa: E402
from forensix.audio.detector import AudioDetector  # noqa: E402
from forensix.modelhub import ModelHub  # noqa: E402
from forensix.registry import ModelSpec, _REGISTRY, register  # noqa: E402
from tests.test_monitoring_lifecycle import TOY as TOY_IMAGE  # noqa: E402  (registers the image toy)

TOY = "toy-proba-audio"
SR = 16000


class _Stats(nn.Module):
    def forward(self, x):   # loudness and a high-frequency proxy per window
        return torch.stack([x.abs().mean(1), (x[:, 1:] - x[:, :-1]).abs().mean(1)], 1) * 10


class ToyAudio(AudioDetector):
    def __init__(self, device="cpu"):
        net = nn.Sequential(_Stats(), nn.Linear(2, 16), nn.LayerNorm(16), nn.ReLU(), nn.Linear(16, 1))
        with torch.no_grad():   # starts out knowing "high-frequency energy = fake"
            net[1].weight.zero_(); net[1].bias.zero_(); net[4].weight.zero_(); net[4].bias.zero_()
            net[1].weight[0, 1], net[1].weight[1, 0] = 1.0, 1.0
            net[4].weight[0, 0], net[4].weight[0, 1] = 3.0, -3.0
        super().__init__(TOY, net, window=SR, device=device)

    def _fake_probs(self, windows):
        return torch.sigmoid(self.network(windows)).squeeze(1)


if TOY not in _REGISTRY:
    register(ModelSpec(name=TOY, family="audio", builder=lambda path, device="cpu", **kw: ToyAudio(device),
                       weights=None, license="MIT", source="tests", paper="", description="test audio detector"))


def _clips(folder, n, kind, seed):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(SR) / SR
    paths = []
    for i in range(n):
        if kind == "real":     # a low tone with a little noise
            x = 0.3 * np.sin(2 * np.pi * rng.uniform(120, 300) * t) + rng.normal(0, 0.01, SR)
        elif kind == "fake":   # broadband noise
            x = rng.uniform(-0.3, 0.3, SR)
        else:                  # loud, clipped square wave: unlike either
            x = np.clip(2 * np.sign(np.sin(2 * np.pi * rng.uniform(2500, 4000) * t)), -0.99, 0.99)
        p = folder / f"{kind}_{seed}_{i}.wav"
        sf.write(p, x.astype(np.float32), SR)
        paths.append(p)
    return paths


def _dataset(root, n, seed=0):
    _clips(root / "real", n, "real", seed)
    _clips(root / "fake", n, "fake", seed + 1)
    return root


def _ood(folder, n=20):
    _clips(folder, n, "ood", 5)
    return folder


@pytest.mark.parametrize("method", ["sngp", "bayesian"])
def test_fit_assess_save_load(tmp_path, method):
    data = _dataset(tmp_path / "d", 120)
    det, rep = probabilistic.fit(TOY, dataset=data, method=method, epochs=15, ood=_ood(tmp_path / "ood"),
                                 log=lambda *a: None)
    head = rep["test"]["head"]
    assert head["auc"] > 0.95 and head["ece"] < 0.2
    assert rep["test"]["conformal"]["coverage"] >= 0.85
    assert "warnings" not in rep, rep.get("warnings")
    assert rep["ood"]["flagged_rate"] > 0.5 and rep["ood"]["in_distribution_flagged_rate"] < 0.15
    assert 0 <= head["brier"] <= 2 and head["nll"] >= 0

    real = _clips(tmp_path / "r", 1, "real", 77)[0]
    pred = det.predict(real)
    u = pred.details["uncertainty"]
    assert 0 <= pred.fake_prob <= 1 and pred.label in ("real", "fake") and "base_fake_prob" in pred.details
    assert {"prediction_set", "p_distance", "p_value", "out_of_distribution", "trust"} <= set(u)
    odd = det.predict(sorted((tmp_path / "ood").iterdir())[0]).details["uncertainty"]
    assert odd["out_of_distribution"] and odd["trust"] == "low"
    batch = det.predict_batch(_clips(tmp_path / "b", 3, "fake", 78))
    assert len(batch) == 3 and all("uncertainty" in p.details for p in batch)

    path = det.save(tmp_path / "head.zip")
    again = forensix.load(TOY, probabilistic=path)
    assert again.method == method
    p2 = again.predict(real)
    if method == "sngp":   # deterministic; Flipout samples weights
        assert p2.fake_prob == pytest.approx(pred.fake_prob, abs=1e-5)
    assert p2.label == pred.label


def test_image_and_video_detectors_are_refused(tmp_path):
    with pytest.raises(ValueError, match="audio detectors"):
        probabilistic.fit(TOY_IMAGE, dataset=tmp_path, log=lambda *a: None)
    with pytest.raises(ValueError, match="audio detectors"):
        probabilistic.check_family("gend")


def test_backbone_check_and_hub(tmp_path):
    from forensix.finetuning import head_module

    det, rep = probabilistic.fit(TOY, dataset=_dataset(tmp_path / "d", 40), epochs=5, log=lambda *a: None)
    assert any("no input can be flagged" in w for w in rep["warnings"])   # 16 calibration items are too few
    path = det.save(tmp_path / "head.zip")
    other = forensix.load(TOY)
    with torch.no_grad():
        head_module(other.network).weight.add_(0.1)   # another version's weights
    with pytest.raises(ValueError, match="other"):
        probabilistic.load(path, detector=other)

    hub = ModelHub(str(tmp_path / "hub"))
    hub.promote(TOY, hub.push(TOY, probabilistic=path, action="probabilistic head"))
    pd = forensix.load(TOY, hub=str(tmp_path / "hub"), probabilistic=True)
    assert pd.hub_version == "v1" and "uncertainty" in pd.predict(_clips(tmp_path / "x", 1, "real", 9)[0]).details
    with pytest.raises(ValueError):
        ModelHub(str(tmp_path / "hub2")).load(TOY, probabilistic=True)


def test_server_serves_probabilistic_head(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from forensix.server import ServerConfig, create_app

    det, _ = probabilistic.fit(TOY, dataset=_dataset(tmp_path / "d", 40), epochs=5, log=lambda *a: None)
    path = det.save(tmp_path / "head.zip")
    cfg = ServerConfig(probabilistic={TOY: str(path)}, warmup=False, default_models={"audio": [TOY]},
                       monitor_db=str(tmp_path / "p.db"))
    with TestClient(create_app(cfg)) as c:
        p = _clips(tmp_path / "x", 1, "fake", 3)[0]
        r = c.post("/v1/detect", files={"file": (p.name, p.read_bytes())}).json()["results"][TOY]
    assert r["status"] == "ok", r
    u = r["uncertainty"]
    assert {"prediction_set", "p_distance", "trust"} <= set(u) and 0 <= u["base_score"] <= 1
    assert "monitor" in r                       # monitoring still taps the same network


def test_lifecycle_versions_a_probabilistic_head(tmp_path):
    from forensix.lifecycle import run_cycle

    hub = str(tmp_path / "hub")
    rep = run_cycle(TOY, hub, replay=_dataset(tmp_path / "replay", 120, 200), probabilistic="sngp",
                    log=lambda *a: None)
    assert rep["promoted"] and "error" not in rep["probabilistic"], rep.get("probabilistic")
    assert rep["probabilistic"]["test"]["conformal"]["coverage"] >= 0.85
    det = forensix.load(TOY, hub=hub, probabilistic=True)       # head + the version's weights
    assert det.hub_version == "v1" and "uncertainty" in det.predict(_clips(tmp_path / "x", 1, "real", 4)[0]).details

    # an image detector's cycle still versions normally; the head is reported as refused
    from tests.test_monitoring_lifecycle import _dataset as image_dataset

    rep = run_cycle(TOY_IMAGE, str(tmp_path / "hub_img"), replay=image_dataset(tmp_path / "ri", 40, 2, 1),
                    probabilistic="sngp", log=lambda *a: None)
    assert rep["promoted"] and "audio detectors" in rep["probabilistic"]["error"]
