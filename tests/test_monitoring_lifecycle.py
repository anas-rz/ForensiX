"""Distribution monitoring, the model hub and the adaptation lifecycle, on a tiny registered toy detector
(no downloads): reals are reddish noise images, the original fakes bluish, a 'new generator' greenish."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import forensix
from forensix.dataset import Item
from forensix.image.detector import ImageDetector
from forensix.lifecycle import Gates, paired_auc_difference, run_cycle, split_items
from forensix.modelhub import ModelHub
from forensix.monitoring import (Monitor, PredictionStore, Reference, check_drift, conformal_p, drift_report,
                                 extract, fit_reference, psi)
from forensix.registry import ModelSpec, _REGISTRY, register

TOY = "toy-monitor-image"


class ToyDetector(ImageDetector):
    def __init__(self, device="cpu"):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16), nn.LayerNorm(16), nn.ReLU(), nn.Linear(16, 1))
        with torch.no_grad():   # starts out knowing "blue = fake"
            net[1].weight.zero_(); net[1].bias.zero_(); net[4].weight.zero_()
            net[1].weight[0, 128:192] = 0.5      # blue channel
            net[1].weight[1, 0:128] = 0.5        # red and green channels: looks real
            net[4].weight[0, 0], net[4].weight[0, 1] = 3.0, -3.0

        def transform(img):
            return torch.from_numpy(np.asarray(img.convert("RGB").resize((8, 8)), np.float32) / 255).permute(2, 0, 1)

        super().__init__(TOY, net, transform, device)

    def _fake_probs(self, batch):
        return torch.sigmoid(self.network(batch)).squeeze(1)


if TOY not in _REGISTRY:
    register(ModelSpec(name=TOY, family="image", builder=lambda path, device="cpu", **kw: ToyDetector(device),
                       weights=None, license="MIT", source="tests", paper="", description="test detector"))


def _images(folder, n, channel, seed, size=32):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        x = rng.integers(0, 90, (size, size, 3)).astype(np.uint8)
        x[..., channel] = rng.integers(150, 256, (size, size))
        p = folder / f"{seed}_{i}.png"
        Image.fromarray(x).save(p)
        paths.append(p)
    return paths


def _dataset(root, n, fake_channel, seed):
    _images(root / "real", n, 0, seed)
    _images(root / "fake", n, fake_channel, seed + 1)
    return root


# -- features and statistics ----------------------------------------------------------------------

def test_features_image_and_audio(tmp_path):
    img = _images(tmp_path, 1, 0, 0, size=64)[0]
    modality, f = extract(img)
    assert modality == "image" and np.isfinite(list(f.values())).all() and f["width"] == 64
    import soundfile as sf

    wav = tmp_path / "a.wav"
    t = np.arange(16000 * 2) / 16000
    sf.write(wav, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000)
    modality, f = extract(wav)
    assert modality == "audio" and abs(f["duration"] - 2) < 0.01 and f["native_rate"] == 16000
    assert f["centroid"] < 1000 and f["clipping"] == 0


def test_conformal_p_and_psi():
    cal = np.arange(99)
    assert conformal_p(1000, cal)[0] == pytest.approx(1 / 100)
    assert conformal_p(-1, cal)[0] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=2000), rng.normal(size=2000)) < 0.05
    assert psi(rng.normal(size=2000), rng.normal(1.5, size=2000)) > 0.5


def _synthetic(rng, m, feat_shift=0.0, emb_shift=0.0, w=None):
    f = rng.normal(size=(m, 5)); f[:, 0] += feat_shift
    lat = rng.normal(size=(m, 6)); e = lat @ w + 0.1 * rng.normal(size=(m, w.shape[1])); e[:, :4] += emb_shift
    y = rng.integers(0, 2, m)
    return f, e, 1 / (1 + np.exp(-(lat[:, 0] + 2 * y - 1))), y


def test_reference_novelty_and_drift(tmp_path):
    rng = np.random.default_rng(0)
    w = rng.normal(size=(6, 40))
    f, e, s, y = _synthetic(rng, 800, w=w)
    ref = Reference.fit("toy", f, s, y, e, [f"f{i}" for i in range(5)], "image", threshold=0.5)
    f2, e2, s2, _ = _synthetic(rng, 400, w=w)
    p_same = np.array([ref.assess(f2[i], e2[i])["p_value"] for i in range(400)])
    f3, e3, s3, _ = _synthetic(rng, 400, emb_shift=3, w=w)
    p_new = np.array([ref.assess(f3[i], e3[i])["p_value"] for i in range(400)])
    assert np.mean(p_same < 0.05) < 0.1 and np.mean(p_new < 0.05) > 0.9

    same = drift_report(ref, f2, s2, e2, p_same, permutations=100)
    assert same["severity"] == "stable", same["significant"]
    moved = drift_report(ref, f3, s3, e3, p_new, permutations=100)
    assert moved["severity"] == "shift" and {"novelty", "classifier"} <= set(moved["significant"])
    f4, e4, s4, _ = _synthetic(rng, 400, feat_shift=1.0, w=w)
    feat = drift_report(ref, f4, s4, e4, None, permutations=100)
    assert "features" in feat["significant"] and feat["families"]["features"]["changed"] == ["f0"]
    assert drift_report(ref, f2[:10], s2[:10])["severity"] == "insufficient"

    ref.save(tmp_path / "ref.npz")
    again = Reference.load(tmp_path / "ref.npz")
    assert again.assess(f3[0], e3[0]) == ref.assess(f3[0], e3[0])


def test_prediction_store(tmp_path):
    store = PredictionStore(tmp_path / "p.db")
    ids = [store.record("m", 0.1 * i, sha256=f"{i:064d}", label="fake" if i > 5 else "real", threshold=0.5,
                        p_value=0.01 if i == 3 else 0.5, features={"a": float(i)}, embedding=np.ones(4) * i,
                        ts=1_000_000 + i * 86400) for i in range(10)]
    assert len(ids) == 10 and store.set_truth("fake", sha256=f"{7:064d}") == 1
    w = store.window("m", ["a", "missing"])
    assert w["features"].shape == (10, 2) and np.isnan(w["features"][:, 1]).all() and w["embeddings"].shape == (10, 4)
    queue = store.labelling_queue("m", 3)
    assert queue[0]["sha256"] == f"{3:064d}"            # most novel first
    assert all(q["sha256"] != f"{7:064d}" for q in queue)   # labelled rows are not queued
    tl = store.timeline("m", bucket_days=7)
    assert [b["n"] for b in tl] == [7, 3] and tl[1]["labelled"] == 1 and tl[1]["accuracy"] == 1.0
    assert store.purge(0) == 10


# -- monitoring a detector ------------------------------------------------------------------------

def test_monitored_detector(tmp_path):
    data = _dataset(tmp_path / "ref", 40, 2, 0)
    ref, prof = fit_reference(TOY, dataset=data, log=lambda *a: None)
    assert ref.has_embeddings and ref.modality == "image" and len(prof["skipped"]) == 0
    mon = Monitor(store=tmp_path / "p.db", references={TOY: ref}, keep_media_dir=tmp_path / "kept")
    det = mon.wrap(forensix.load(TOY), version="v1")
    normal = det.predict(_images(tmp_path / "n", 1, 0, 50)[0])
    assert {"p_value", "p_stat", "p_learned", "out_of_distribution", "record_id"} <= set(normal.details["monitor"])
    odd = tmp_path / "odd.png"
    Image.fromarray(np.full((200, 90, 3), 255, np.uint8)).save(odd)   # white, new size: unlike the reference
    weird = det.predict(odd)
    assert weird.details["monitor"]["out_of_distribution"]
    batch = det.predict_batch(_images(tmp_path / "b", 3, 0, 60))
    assert all("p_value" in p.details["monitor"] for p in batch)
    rows = mon.store.rows(TOY)
    assert len(rows) == 5 and rows[0]["embedding"].size == 16 and rows[0]["version"] == "v1"
    assert (tmp_path / "kept").exists() and any(r["media_uri"] for r in rows)


# -- model hub ------------------------------------------------------------------------------------

def test_modelhub_versions_stages_rollback(tmp_path):
    hub = ModelHub(str(tmp_path / "hub"))
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"x": 1}))
    v1 = hub.push(TOY, calibration=cal, action="recalibrate", metrics={"auc": 0.9})
    assert v1 == "v1" and hub.stages(TOY)["candidate"] == "v1" and hub.pull(TOY) == {}   # no production yet
    hub.promote(TOY, "v1")
    v2 = hub.push(TOY, calibration=cal, parent="v1", action="finetune")
    hub.promote(TOY, v2)
    st = hub.stages(TOY)
    assert st["production"] == "v2" and st["previous"] == "v1"
    assert hub.rollback(TOY)["production"] == "v1"
    files = hub.pull(TOY, "v2")
    assert files["version"] == "v2" and files["calibration"].read_text() == cal.read_text()
    assert [m["version"] for m in hub.versions(TOY)] == ["v1", "v2"]
    assert "| production | v1 |" in (tmp_path / "hub" / TOY / "README.md").read_text()
    (tmp_path / "hub" / TOY / "versions" / "v2" / "calibration.json").write_text("tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        hub.pull(TOY, "v2")


# -- lifecycle ------------------------------------------------------------------------------------

def test_split_and_paired_auc():
    items = [Item(f"x{i}", "real" if i % 2 else "fake", f"g{i // 4}") for i in range(200)]
    tr, ca, te = split_items(items)
    assert not ({i.group for i in tr} & {i.group for i in te}) and len(tr) > len(ca)
    y = np.array([1] * 50 + [0] * 50)
    rng = np.random.default_rng(0)
    good, bad = y + rng.normal(0, 0.3, 100), y + rng.normal(0, 2, 100)
    d = paired_auc_difference(good, bad, y, n_boot=300)
    assert d["difference"] > 0 and d["ci95"][0] > 0


def test_lifecycle_cycle_finetunes_gates_and_promotes(tmp_path):
    golden = _dataset(tmp_path / "golden", 30, 2, 100)      # old fakes (blue)
    replay = _dataset(tmp_path / "replay", 40, 2, 200)
    new = _dataset(tmp_path / "new", 40, 1, 300)            # a new generator: green
    hub = str(tmp_path / "hub")
    store = tmp_path / "p.db"
    quiet = dict(log=lambda *a: None)

    # nothing labelled: nothing to decide
    r0 = run_cycle(TOY, hub, store=store, **quiet)
    assert r0["action"] == "no_change" and r0["to_version"] is None

    # bootstrap: calibrate the base model, record its reference
    r1 = run_cycle(TOY, hub, store=store, new_data=replay, golden=golden, force_action="recalibrate", **quiet)
    assert r1["action"] == "recalibrate" and r1["promoted"] and r1["to_version"] == "v1"

    # the toy only knows blue fakes; green ones slip through -> fine-tune on new + replay, gated on golden
    r2 = run_cycle(TOY, hub, store=store, new_data=new, golden=golden, replay=replay, mode="full", epochs=8,
                   lr=5e-3, gates=Gates(auc_floor=0.95, max_golden_auc_drop=0.05), **quiet)
    assert r2["action"] == "finetune", r2["reason"]
    assert r2["gates"]["new_data_auc"]["candidate"] > r2["gates"]["new_data_auc"]["production"]
    assert r2["gates_passed"] and r2["promoted"] and r2["to_version"] == "v2"

    det = forensix.load(TOY, hub=hub)                       # production v2: fine-tuned weights + calibration
    assert det.hub_version == "v2" and "reference" in det.hub_files
    green, red = _images(tmp_path / "check", 5, 1, 999), _images(tmp_path / "check_r", 5, 0, 998)
    assert min(det.predict(p).fake_prob for p in green) > max(det.predict(p).fake_prob for p in red)

    runs = PredictionStore(store).runs(TOY)
    assert [r["action"] for r in runs] == ["finetune", "recalibrate", "no_change"]

    # a candidate that fails a gate is pushed but never promoted
    r3 = run_cycle(TOY, hub, store=store, new_data=new, golden=golden, replay=replay, force_action="finetune",
                   mode="full", epochs=1, lr=5e-3, gates=Gates(min_new_auc_gain=1.0), **quiet)
    assert r3["to_version"] == "v3" and not r3["promoted"]
    assert ModelHub(hub).stages(TOY)["production"] == "v2"


def test_lifecycle_first_run_bootstraps_and_no_finetune(tmp_path):
    from forensix.lifecycle import main

    replay = _dataset(tmp_path / "replay", 40, 2, 200)
    new = _dataset(tmp_path / "new", 40, 1, 300)            # green fakes the base model misses
    hub, store = str(tmp_path / "hub"), tmp_path / "p.db"
    quiet = dict(log=lambda *a: None)

    # first run, no labels yet: calibrates the registered model on the replay data and publishes v1
    r1 = run_cycle(TOY, hub, store=store, replay=replay, **quiet)
    assert r1["bootstrap"] and r1["action"] == "recalibrate" and r1["promoted"] and r1["to_version"] == "v1"
    assert r1["golden_source"] == "bootstrap held-out split"
    assert {"calibration", "reference"} <= set(ModelHub(hub).pull(TOY, "production"))

    # once there is a version, the same inputs mean nothing to do
    r2 = run_cycle(TOY, hub, store=store, replay=replay, **quiet)
    assert not r2.get("bootstrap") and r2["action"] == "no_change" and r2["to_version"] is None

    # fine-tuning needed but not allowed (CPU runner): recalibrates and says so, exit status 5
    r3 = run_cycle(TOY, hub, store=store, new_data=new, replay=replay, allow_finetune=False,
                   gates=Gates(auc_floor=0.95), **quiet)
    assert r3["finetune_needed"] and r3["action"] == "recalibrate" and "finetune" not in r3
    with pytest.raises(SystemExit) as exit_:
        main(["--model", TOY, "--hub", hub, "--new-data", str(new), "--replay", str(replay), "--no-finetune",
              "--auc-floor", "0.95", "--promote", "never", "--report", str(tmp_path / "rep" / "r")])
    assert exit_.value.code == 5 and "Fine-tuning needed" in (tmp_path / "rep" / "r.md").read_text()

    # without bootstrap (or replay data), a first run with no labels still decides nothing
    r4 = run_cycle(TOY, str(tmp_path / "hub2"), replay=replay, bootstrap=False, **quiet)
    assert r4["action"] == "no_change" and r4["to_version"] is None


def test_monitor_bootstraps_reference_from_traffic(tmp_path):
    with pytest.raises(ValueError):
        Monitor(store=tmp_path / "p.db", bootstrap_n=30)                       # too few to ever flag an input
    mon = Monitor(store=tmp_path / "p.db", bootstrap_n=100, bootstrap_dir=tmp_path / "refs")
    det = mon.wrap(forensix.load(TOY), version="v1")
    first = [det.predict(p) for p in _images(tmp_path / "t", 70, 0, 1) + _images(tmp_path / "t2", 30, 2, 2)]
    assert all("p_value" not in p.details["monitor"] for p in first)       # nothing to compare with yet
    ref = mon.reference(TOY, "v1")
    assert ref is not None and ref.source.startswith("bootstrap") and ref.has_embeddings and ref.version == "v1"
    assert mon.reference(TOY, "v2") is None                                  # another version's embeddings differ
    assert "p_value" in det.predict(_images(tmp_path / "n", 1, 0, 3)[0]).details["monitor"]
    odd = tmp_path / "odd.png"
    Image.fromarray(np.full((200, 90, 3), 255, np.uint8)).save(odd)
    assert det.predict(odd).details["monitor"]["out_of_distribution"]
    # saved, so a restart keeps it; an explicit reference still wins
    again = Monitor(store=tmp_path / "p.db", bootstrap_n=100, bootstrap_dir=tmp_path / "refs")
    assert again.reference(TOY, "v1").source == ref.source
    again.set_reference(TOY, ref)
    assert TOY in again.references


def test_check_drift_from_store(tmp_path):
    data = _dataset(tmp_path / "ref", 40, 2, 0)
    ref, _ = fit_reference(TOY, dataset=data, log=lambda *a: None)
    mon = Monitor(store=tmp_path / "p.db", references={TOY: ref})
    det = mon.wrap(forensix.load(TOY))
    for p in _images(tmp_path / "w", 40, 1, 5, size=48):       # green, larger: a new kind of input
        det.predict(p)
    rep = check_drift(mon.store, TOY, ref, days=1)
    assert rep["severity"] == "shift" and PredictionStore(tmp_path / "p.db").drift_history(TOY)[0]["severity"] == "shift"


# -- server ---------------------------------------------------------------------------------------

def test_server_monitoring_and_hub(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from forensix.server import ServerConfig, create_app

    # a hub with a production version whose reference profile the server picks up
    data = _dataset(tmp_path / "ref", 40, 2, 0)
    ref, _ = fit_reference(TOY, dataset=data, log=lambda *a: None)
    ref.save(tmp_path / "ref.npz")
    hub = ModelHub(str(tmp_path / "hub"))
    hub.promote(TOY, hub.push(TOY, reference=tmp_path / "ref.npz", action="bootstrap"))

    cfg = ServerConfig(model_hub=str(tmp_path / "hub"), monitor_db=str(tmp_path / "p.db"), warmup=False,
                       default_models={"image": [TOY]}, monitor_keep_media_dir=str(tmp_path / "kept"))
    with TestClient(create_app(cfg)) as c:
        paths = _images(tmp_path / "traffic", 35, 1, 7, size=48)   # green, larger than the reference
        for p in paths:
            r = c.post("/v1/detect", files={"file": (p.name, p.read_bytes())}).json()["results"][TOY]
            assert r["status"] == "ok" and {"p_value", "out_of_distribution"} <= set(r["monitor"])
        assert r["monitor"]["out_of_distribution"]
        assert c.get(f"/v1/hub/{TOY}").json()["serving"] == "v1"
        tl = c.get(f"/v1/monitor/{TOY}/timeline").json()["timeline"]
        assert tl[0]["n"] == 35 and tl[0]["versions"] == ["v1"]
        drift = c.post(f"/v1/monitor/{TOY}/drift?days=1").json()
        assert drift["severity"] == "shift" and "novelty" in drift["significant"]
        queue = c.get(f"/v1/monitor/{TOY}/queue?n=5").json()["queue"]
        assert len(queue) == 5 and queue[0]["media_uri"]
        assert c.post("/v1/monitor/labels", json={"sha256": queue[0]["sha256"], "truth": "fake"}).json()["updated"] == 1
        assert c.get(f"/v1/monitor/{TOY}/drift").json()["reports"][0]["severity"] == "shift"
    rows = PredictionStore(tmp_path / "p.db").rows(TOY)
    assert all(r["embedding"] is not None and r["embedding"].size == 16 for r in rows)


def test_server_bootstraps_reference(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from forensix.server import ServerConfig, create_app

    cfg = ServerConfig(monitor_db=str(tmp_path / "mon" / "p.db"), monitor_bootstrap_n=80, warmup=False,
                       default_models={"image": [TOY]})
    with TestClient(create_app(cfg)) as c:
        for p in _images(tmp_path / "traffic", 80, 0, 7):
            r = c.post("/v1/detect", files={"file": (p.name, p.read_bytes())}).json()["results"][TOY]
            assert "p_value" not in r.get("monitor", {})
        overview = c.get("/v1/monitor").json()["models"][0]
        assert overview["reference"]["source"].startswith("bootstrap") and overview["predictions"] == 80
        p = _images(tmp_path / "later", 1, 0, 8)[0]
        assert "p_value" in c.post("/v1/detect", files={"file": (p.name, p.read_bytes())}).json()["results"][TOY]["monitor"]
        assert c.post(f"/v1/monitor/{TOY}/drift?days=1").json()["severity"] in ("stable", "warning", "insufficient")
    assert (tmp_path / "mon" / "references" / "p" / f"{TOY}.npz").exists()


def test_merge_stores(tmp_path):
    from forensix.monitoring import merge_stores

    a, b = PredictionStore(tmp_path / "a.db"), PredictionStore(tmp_path / "b.db")
    a.record("m", 0.1, sha256="1" * 64, ts=1.0)
    b.record("m", 0.9, sha256="2" * 64, ts=2.0)
    b.set_truth("fake", sha256="2" * 64)
    assert merge_stores([tmp_path / "a.db", tmp_path / "b.db"], tmp_path / "all.db") == 2
    assert merge_stores([tmp_path / "a.db", tmp_path / "b.db"], tmp_path / "all.db") == 0   # idempotent
    rows = PredictionStore(tmp_path / "all.db").rows("m")
    assert [r["truth"] for r in rows] == [None, "fake"]
