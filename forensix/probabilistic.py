"""Probability-aware voice detectors: uncertainty-aware heads from keras-proba on a detector's embedding.

A standard detector gives every input a score, including inputs unlike anything it was trained on. A
probabilistic detector keeps an audio detector and replaces its last decision with a head trained by `keras-proba <https://github.com/anas-rz/keras-proba>`_
(MIT, Keras 3 on the PyTorch backend):

- ``method="sngp"``: spectral-normalised hidden layer + random-feature Gaussian process
  (Liu et al., 2020). The posterior variance grows with the distance from the training embeddings, so
  the model itself knows when an input is far from what it learned.
- ``method="bayesian"``: Bayesian Flipout layers (Wen et al., 2018); 32 weight samples give a
  predictive distribution, and their disagreement (mutual information) is the epistemic uncertainty.
  It is not distance-aware: far from the data a ReLU head saturates and the samples agree, so on
  far-away inputs this uncertainty can be *lower* than on training-like ones. The reference p-values
  still flag them (``p_value`` combines both); prefer ``sngp`` (the default) for distance.

Then, on a held-out calibration split:

- **temperature scaling** (``keras_proba.postprocessing.fit_temperature``): ``fake_prob`` is a
  calibrated probability;
- **split conformal prediction sets** (``SplitConformalClassifier``): ``{"fake"}``, ``{"real"}`` or
  both. A set with both labels means "can't tell at the 1 - alpha level"; a single label contains the
  truth with probability at least 1 - alpha for inputs like the calibration data;
- **a distance p-value** (``p_distance``): the head's uncertainty compared with its uncertainty on
  the calibration inputs, so ``p_distance < alpha`` means "further from the training data than
  almost all of it";
- **the monitoring reference** (:class:`forensix.monitoring.Reference`): conformal p-values from the
  media's statistical features and the embedding's Mahalanobis distance.

    from forensix import probabilistic

    det, report = probabilistic.fit("aasist-l", dataset="train.zip", method="sngp", ood="librispeech/")
    det.save("aasist-l.proba.zip")
    pred = probabilistic.load("aasist-l.proba.zip").predict("call.wav")
    pred.fake_prob                      # calibrated
    pred.details["uncertainty"]         # {'prediction_set': ['fake'], 'p_distance': 0.41, 'p_value': 0.38,
                                        #  'out_of_distribution': False, 'trust': 'high', ...}

Audio detectors only. On ASVspoof 2019 LA an SNGP head on ``aasist-l`` raised held-out accuracy from
91.7% to 98.3% and flagged every LibriSpeech clip as unfamiliar. Heads on an image detector (``commfor``,
SDFVD face-swap frames) barely improved ranking, and on a video detector (``gend``, 106 SDFVD clips)
they were worse than the detector, so image and video detectors are refused.

Command line: ``python -m forensix.probabilistic fit MODEL --dataset ... --out head.zip``.

Install: ``pip install "forensix[probabilistic]"`` (keras-proba and Keras 3; runs on the PyTorch
backend ForensiX already uses).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from forensix.types import Prediction

FORMAT = "forensix-probabilistic/1"
FAMILIES = ("audio",)   # where heads were shown to help; see the module docstring
METHODS = ("sngp", "bayesian")
LABELS = ("real", "fake")


def _keras():
    os.environ.setdefault("KERAS_BACKEND", "torch")
    try:
        import keras
        import keras_proba
    except ImportError as e:
        raise ImportError('probabilistic heads need keras-proba: pip install "forensix[probabilistic]"') from e
    return keras, keras_proba


# -- the head -------------------------------------------------------------------------------------

def build_head(dim: int, method: str = "sngp", hidden: int = 128, n_train: int = 1000, seed: int = 0,
               lr: float = 1e-3):
    """A compiled Keras model from a ``dim``-dimensional embedding to two logits (real, fake)."""
    keras, kp = _keras()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    keras.utils.set_random_seed(seed)
    inp = keras.Input((dim,))
    if method == "sngp":
        h = kp.layers.SpectralNormalization(keras.layers.Dense(hidden, activation="relu"), norm_multiplier=0.95,
                                            name="body")(inp)
        out = kp.layers.GaussianProcessClassificationHead(
            inner_dim=hidden, num_classes=2, temperature=math.pi / 8, num_inducing=1024,
            gp_cov_momentum=-1, name="gp_head")(h)   # momentum -1: exact posterior over the last epoch
    else:
        kl = 1.0 / max(n_train, 1)   # the KL term is per dataset; Keras averages the loss per example
        h = kp.layers.DenseFlipout(hidden, activation="relu", kl_weight=kl, seed=seed, name="body")(inp)
        out = kp.layers.DenseFlipout(2, kl_weight=kl, seed=seed + 1, name="logits")(h)
    model = keras.Model(inp, out, name=f"forensix_{method}_head")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    return model


def head_outputs(model, method: str, x: np.ndarray, samples: int = 32, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """``(logits (n, 2), uncertainty (n,))`` for standardised embeddings ``x``: the GP posterior
    variance (SNGP) or the mutual information of ``samples`` weight draws (Bayesian)."""
    keras, _ = _keras()
    ops = keras.ops
    x = np.asarray(x, np.float32)
    logits, unc = [], []
    if method == "sngp":
        body, head = model.get_layer("body"), model.get_layer("gp_head")
        for i in range(0, len(x), chunk):
            l, cov = head(body(x[i : i + chunk], training=False), training=False, return_covmat=True)
            logits.append(ops.convert_to_numpy(l))
            unc.append(np.diag(ops.convert_to_numpy(cov)))
    else:
        for i in range(0, len(x), chunk):
            xb = x[i : i + chunk]
            p = np.stack([ops.convert_to_numpy(ops.softmax(model(xb, training=True))) for _ in range(samples)])
            mean = p.mean(axis=0).clip(1e-7, 1)
            entropy = -(mean * np.log(mean)).sum(-1)
            expected = -(p * np.log(p.clip(1e-7, 1))).sum(-1).mean(axis=0)
            logits.append(np.log(mean))
            unc.append(np.maximum(entropy - expected, 0.0))
    if not logits:
        return np.zeros((0, 2), np.float32), np.zeros(0)
    return np.concatenate(logits).astype(np.float64), np.concatenate(unc).astype(np.float64)


def check_family(detector) -> None:
    """Raise unless ``detector`` is an audio detector (the only family heads were shown to help)."""
    from forensix.registry import get_spec

    name = getattr(detector, "name", detector)
    try:
        family = get_spec(name).family
    except Exception as e:
        raise ValueError(f"{name}: not a registered model, so its family is unknown") from e
    if family not in FAMILIES:
        raise ValueError(f"probabilistic heads are for audio detectors; {name} is a {family} detector. On image "
                         "and video detectors they did not beat the detector itself in our tests: use "
                         "split-conformal calibration (forensix.calibration) and the monitoring reference instead")


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def calibration_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    """Expected calibration error and Brier score (keras-proba metrics), NLL and accuracy, for (n, 2)
    probabilities and 0/1 labels. The Brier score is ``sum_k (p_k - onehot_k)^2`` (0 best, 2 worst):
    keras-proba's ``sum_k p_k^2 - 2 p_label`` plus 1."""
    keras, kp = _keras()
    ece, brier = kp.metrics.ExpectedCalibrationError(num_bins=15), kp.metrics.BrierScore()
    p, yy = np.asarray(probs, np.float32), np.asarray(y, np.int32)
    ece.update_state(yy, p)
    brier.update_state(yy, p)
    nll = float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-7, 1))))
    return {"ece": round(float(keras.ops.convert_to_numpy(ece.result())), 4),
            "brier": round(float(keras.ops.convert_to_numpy(brier.result())) + 1.0, 4),
            "nll": round(nll, 4) + 0.0, "accuracy": round(float(np.mean(p.argmax(-1) == yy)), 4)}


def backbone_fingerprint(detector) -> str | None:
    """SHA-256 of the detector's output-layer weights: a head only fits the embedding space it was
    trained on, so loading it on other weights (another version) is refused."""
    net = getattr(detector, "network", None)
    if net is None:
        return None
    from forensix.finetuning import head_module

    try:
        w = head_module(net).weight.detach().cpu().float().numpy()
    except ValueError:
        return None
    return hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()


# -- the detector ---------------------------------------------------------------------------------

class ProbabilisticDetector:
    """A detector whose decision comes from a probabilistic head. ``predict`` / ``predict_batch`` as
    usual; ``fake_prob`` is calibrated and ``details["uncertainty"]`` says how much to trust it.
    Everything else (``network``, ``device``, ...) is the wrapped detector's."""

    def __init__(self, base, head, meta: dict, reference=None, statistical: bool = True):
        from forensix.monitoring.features import try_tap

        check_family(base)
        self.base, self.head, self.meta, self.reference = base, head, meta, reference
        self.name = base.name
        self.method = meta["method"]
        self.alpha = meta["alpha"]
        self.statistical = statistical and reference is not None
        self._mu = np.asarray(meta["embedding_mean"], np.float32)
        self._sd = np.asarray(meta["embedding_std"], np.float32)
        self._unc_cal = np.sort(np.asarray(meta["uncertainty_calibration"], np.float64))
        self._quantile = float(meta["conformal_quantile"])
        self.tap = try_tap(base)
        if self.tap is None:
            raise ValueError(f"{base.name}: no embedding tap, so no probabilistic head")

    threshold = 0.5
    score_type = "probability"

    def __getattr__(self, item):
        return getattr(self.__dict__["base"], item)

    # vectorised core
    def assess(self, embeddings, features=None) -> list[dict]:
        """Calibrated probability and uncertainty for raw (n, D) embeddings (and optional statistical
        feature vectors in the reference's order)."""
        from forensix.monitoring.reference import conformal_p

        e = (np.atleast_2d(np.asarray(embeddings, np.float32)) - self._mu) / self._sd
        logits, unc = head_outputs(self.head, self.method, e)
        probs = _softmax(logits / self.meta["temperature"])
        p_dist = conformal_p(unc, self._unc_cal)
        out = []
        for i in range(len(e)):
            pset = [LABELS[k] for k in range(2) if probs[i, k] >= 1.0 - self._quantile]
            d = {"fake_prob": float(probs[i, 1]), "prediction_set": pset,
                 "uncertainty": round(float(unc[i]), 6), "p_distance": round(float(p_dist[i]), 4)}
            ps = [d["p_distance"]]
            if self.reference is not None:
                vec = None if features is None else features[i]
                r = self.reference.assess(vec, np.asarray(embeddings[i]), self.alpha)
                d.update({k: r[k] for k in ("p_stat", "p_learned", "unusual_features") if k in r})
                if "p_value" in r:
                    d["p_reference"] = r["p_value"]
                    ps.append(r["p_value"])
            d["p_value"] = round(min(1.0, len(ps) * min(ps)), 4)   # Bonferroni over the distance tests
            d["out_of_distribution"] = d["p_value"] < self.alpha
            d["trust"] = "high" if len(pset) == 1 and not d["out_of_distribution"] else "low"
            d["reason"] = ("unlike the training data" if d["out_of_distribution"] else
                           "both labels plausible" if len(pset) == 2 else
                           "no label plausible" if not pset else "")
            out.append(d)
        return out

    def _features(self, media):
        if not self.statistical:
            return None
        from forensix.monitoring.features import extract, feature_vector

        try:
            _, f = extract(media)
            return feature_vector(f, self.reference.modality)
        except Exception:
            return None

    def _finish(self, base_pred: Prediction, embedding, media) -> Prediction:
        a = self.assess(embedding.reshape(1, -1),
                        None if (f := self._features(media)) is None else [f])[0]
        prob = a.pop("fake_prob")
        details = {**base_pred.details, "base_fake_prob": base_pred.fake_prob,
                   "uncertainty": {"method": self.method, "alpha": self.alpha, **a}}
        return Prediction(model=self.name, fake_prob=prob, threshold=0.5,
                          segment_fake_probs=base_pred.segment_fake_probs, details=details)

    def predict(self, media, **kwargs) -> Prediction:
        self.tap.take()
        pred = self.base.predict(media, **kwargs)
        rows = self.tap.take()
        if rows is None or not len(rows):
            raise RuntimeError(f"{self.name}: the embedding tap captured nothing")
        return self._finish(pred, rows.mean(axis=0), media)

    def predict_batch(self, items, **kwargs) -> list[Prediction]:
        self.tap.take()
        preds = self.base.predict_batch(items, **kwargs)
        rows = self.tap.take()
        per_item = [max(1, len(p.segment_fake_probs)) for p in preds]   # audio: one row per window
        if rows is None or len(rows) != sum(per_item):
            return [self.predict(m, **kwargs) for m in items]
        out, i = [], 0
        for p, m, k in zip(preds, items, per_item):
            out.append(self._finish(p, rows[i : i + k].mean(axis=0), m))
            i += k
        return out

    def close(self):
        self.tap.close()

    # persistence
    def save(self, path: str | Path) -> Path:
        """One ZIP: the Keras head, its metadata, and the monitoring reference."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            head_file = Path(tmp) / "head.keras"
            self.head.save(head_file)
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("meta.json", json.dumps(self.meta, indent=1))
                z.write(head_file, "head.keras")
                if self.reference is not None:
                    ref_file = Path(tmp) / "reference.npz"
                    self.reference.save(ref_file)
                    z.write(ref_file, "reference.npz")
        return path


def load(path: str | Path, detector=None, device: str = "cpu", check_backbone: bool = True,
         statistical: bool = True, **load_options) -> ProbabilisticDetector:
    """Load a saved head on ``detector`` (default: ``forensix.load(meta["model"])``). The detector's
    output-layer weights must be the ones the head was trained on."""
    keras, _ = _keras()
    from forensix.monitoring import Reference

    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("meta.json"))
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file")
        with tempfile.TemporaryDirectory() as tmp:
            z.extract("head.keras", tmp)
            head = keras.models.load_model(Path(tmp) / "head.keras")
            reference = None
            if "reference.npz" in z.namelist():
                reference = Reference.load(io.BytesIO(z.read("reference.npz")))
    if detector is None:
        import forensix

        detector = forensix.load(meta["model"], device=device, **load_options)
    detector = getattr(detector, "detector", detector)   # a calibration wrapper: the head decides instead
    if check_backbone and meta.get("backbone") and backbone_fingerprint(detector) != meta["backbone"]:
        raise ValueError(f"{path} was trained on other {meta['model']} weights (another version?); "
                         "fit it again for these, or pass check_backbone=False")
    return ProbabilisticDetector(detector, head, meta, reference, statistical)


# -- fitting --------------------------------------------------------------------------------------

def fit(model, dataset=None, items=None, method: str = "sngp", alpha: float = 0.05, epochs: int = 30,
        hidden: int = 128, batch_size: int = 64, lr: float = 1e-3, ood=None, device: str = "cpu",
        max_items: int | None = None, seed: int = 0, log=print, **load_options):
    """Train a probabilistic head for ``model`` (a name or a loaded detector) on a labelled dataset
    (folder, ZIP or ``hf-dataset://``) or ``items``. The items are split by group into train /
    calibration / test (60/20/20); ``ood`` (a folder/ZIP of media unlike the training data, any labels)
    measures how well the uncertainty separates it. Returns ``(detector, report)``."""
    import random

    import forensix
    from forensix.lifecycle import _auc, load_items, split_items
    from forensix.monitoring import Reference, profile

    keras, kp = _keras()
    started = time.time()
    tmp = tempfile.TemporaryDirectory()
    check_family(getattr(model, "name", model))
    det = forensix.load(model, device=device, **load_options) if isinstance(model, str) else model
    base = getattr(det, "detector", det)
    if items is None:
        items = load_items(dataset, Path(tmp.name) / "data")
    items = [it for it in items if it.label in LABELS]
    if max_items and len(items) > max_items:
        items = random.Random(seed).sample(items, max_items)
    splits = dict(zip(("train", "cal", "test"), split_items(items, seed=seed)))
    if min(len(v) for v in splits.values()) < 10:
        raise ValueError(f"too few items per split: { {k: len(v) for k, v in splits.items()} }")

    prof = {}
    for name, part in splits.items():
        log(f"{base.name}: embedding {len(part)} {name} items")
        prof[name] = profile(base, [it.path for it in part], [it.label for it in part], log)
        if prof[name]["embeddings"] is None:
            raise ValueError(f"{base.name}: no embeddings (no tap, or some inputs failed)")
    tr, ca, te = prof["train"], prof["cal"], prof["test"]
    mu = tr["embeddings"].mean(axis=0)
    sd = tr["embeddings"].std(axis=0) + 1e-6
    z = {k: ((p["embeddings"] - mu) / sd).astype(np.float32) for k, p in prof.items()}
    y = {k: (p["labels"] == 1).astype(np.int32) for k, p in prof.items()}
    if len(set(y["train"])) < 2 or len(set(y["cal"])) < 2:
        raise ValueError("train and calibration splits need both real and fake items")

    head = build_head(z["train"].shape[1], method, hidden, len(z["train"]), seed, lr)
    counts = np.bincount(y["train"], minlength=2)
    weights = {k: len(y["train"]) / (2.0 * counts[k]) for k in range(2)}
    callbacks = [kp.callbacks.ResetCovarianceCallback()] if method == "sngp" else []
    log(f"  training the {method} head on {len(z['train'])} embeddings ({z['train'].shape[1]} dims)")
    hist = head.fit(z["train"], y["train"], epochs=epochs, batch_size=batch_size, class_weight=weights,
                    callbacks=callbacks, verbose=0, shuffle=True)

    cal_logits, cal_unc = head_outputs(head, method, z["cal"])
    temperature = kp.postprocessing.fit_temperature(cal_logits, y["cal"])
    cal_probs = _softmax(cal_logits / temperature)
    conformal = kp.postprocessing.SplitConformalClassifier(alpha=alpha, score="lac").fit(y["cal"], cal_probs)
    quantile = conformal.get_config()["quantile"]
    reference = Reference.fit(base.name, np.concatenate([tr["features"], ca["features"]]),
                              np.concatenate([tr["scores"], ca["scores"]]),
                              np.concatenate([tr["labels"], ca["labels"]]),
                              np.concatenate([tr["embeddings"], ca["embeddings"]]), tr["feature_names"],
                              tr["modality"], getattr(base, "threshold", None), seed=seed,
                              source=f"probabilistic head training data ({len(items)} items)")
    meta = {"format": FORMAT, "model": base.name, "method": method, "alpha": alpha, "hidden": hidden,
            "temperature": float(temperature), "conformal_quantile": float(quantile),
            "embedding_mean": mu.tolist(), "embedding_std": sd.tolist(),
            "uncertainty_calibration": np.sort(cal_unc).tolist(), "modality": tr["modality"],
            "backbone": backbone_fingerprint(base), "keras_proba": kp.__version__,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "data": {k: {"n": int(len(v)), "fake": int(v.sum())} for k, v in y.items()}}
    pdet = ProbabilisticDetector(base, head, meta, reference)

    # held-out evaluation: the head against the detector's own score on the same test split
    assessed = pdet.assess(te["embeddings"], te["features"])
    probs = np.array([[1 - a["fake_prob"], a["fake_prob"]] for a in assessed])
    yt = y["test"]
    base_p = np.clip(np.nan_to_num(te["scores"], nan=0.5), 0, 1)
    sets = [a["prediction_set"] for a in assessed]
    single = np.array([len(s) == 1 for s in sets])
    covered = np.array([LABELS[t] in s for t, s in zip(yt, sets)])
    wrong = probs.argmax(-1) != yt
    unc_test = np.array([a["uncertainty"] for a in assessed])
    report = {"model": base.name, "method": method, "alpha": alpha, "temperature": round(float(temperature), 4),
              "splits": meta["data"], "train_loss": [round(float(v), 4) for v in hist.history["loss"][-3:]],
              "test": {
                  "head": {"auc": _auc(probs[:, 1], yt), **calibration_metrics(probs, yt)},
                  "base_detector": {"auc": _auc(base_p, yt), **calibration_metrics(np.c_[1 - base_p, base_p], yt)},
                  "conformal": {"coverage": round(float(covered.mean()), 4),
                                "target": 1 - alpha,
                                "decisive_rate": round(float(single.mean()), 4),
                                "accuracy_when_decisive": round(float(np.mean(~wrong[single])), 4) if single.any() else None},
                  "uncertainty_ranks_errors_auc": _auc(unc_test, wrong) if wrong.any() and (~wrong).any() else None,
                  "out_of_distribution_rate": round(float(np.mean([a["out_of_distribution"] for a in assessed])), 4),
              }}
    if ood is not None:
        try:
            media = [it.path for it in load_items(ood, Path(tmp.name) / "ood")]
        except Exception:   # not a labelled dataset: any media files in the folder
            media = []
        media = media or sorted(p for p in Path(ood).rglob("*") if p.is_file() and not p.name.startswith("."))
        log(f"  scoring {len(media)} out-of-distribution inputs")
        po = profile(base, media, None, log)
        if po["embeddings"] is not None and len(po["embeddings"]):
            ao = pdet.assess(po["embeddings"], po["features"] if po["modality"] == tr["modality"] else None)
            unc_ood = np.array([a["uncertainty"] for a in ao])
            p_ood = np.array([a["p_value"] for a in ao])
            p_test = np.array([a["p_value"] for a in assessed])
            labels = np.r_[np.zeros(len(unc_test)), np.ones(len(unc_ood))]
            report["ood"] = {"n": len(ao),
                             "flagged_rate": round(float(np.mean([a["out_of_distribution"] for a in ao])), 4),
                             "in_distribution_flagged_rate": report["test"]["out_of_distribution_rate"],
                             "head_uncertainty_auc": _auc(np.r_[unc_test, unc_ood], labels),
                             "combined_p_value_auc": _auc(-np.r_[p_test, p_ood], labels),
                             "low_trust_rate": round(float(np.mean([a["trust"] == "low" for a in ao])), 4)}
    warnings = []
    head_m, base_m = report["test"]["head"], report["test"]["base_detector"]
    if (head_m["auc"] is not None and base_m["auc"] is not None and head_m["auc"] < base_m["auc"] - 0.02) \
            or head_m["nll"] > base_m["nll"]:
        warnings.append(f"the head is worse than the detector on held-out data (AUC {head_m['auc']:.3f} vs "
                        f"{base_m['auc']:.3f}, NLL {head_m['nll']} vs {base_m['nll']}): don't use it; it needs "
                        "more training data")
        report["head_worse_than_detector"] = True
    smallest = 2.0 / (len(cal_unc) + 1)   # two distance tests, Bonferroni
    if smallest >= alpha:
        warnings += [f"only {len(cal_unc)} calibration items: the smallest possible p-value is "
                              f"{smallest:.3f}, so no input can be flagged out of distribution at alpha={alpha}; "
                              f"use at least {math.ceil(2 / alpha)} calibration items (~{math.ceil(10 / alpha)} in all)"]
    if warnings:
        report["warnings"] = warnings
    report["seconds"] = round(time.time() - started, 1)
    meta["report"] = report
    tmp.cleanup()
    return pdet, report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m forensix.probabilistic", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="train a probabilistic head for a detector")
    f.add_argument("model")
    f.add_argument("--dataset", required=True, help="labelled ForensiX dataset: folder, ZIP or hf-dataset://")
    f.add_argument("--out", required=True, help="where to save the head (.zip)")
    f.add_argument("--method", default="sngp", choices=METHODS)
    f.add_argument("--alpha", type=float, default=0.05)
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--hidden", type=int, default=128)
    f.add_argument("--ood", help="media unlike the training data, to measure the uncertainty on")
    f.add_argument("--weights", help="fine-tuned checkpoint of the detector")
    f.add_argument("--max-items", type=int)
    f.add_argument("--device", default="cpu")
    f.add_argument("--report", help="write the report here (.json)")
    p = sub.add_parser("predict", help="score files with a saved head")
    p.add_argument("head")
    p.add_argument("files", nargs="+")
    p.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        det, rep = fit(a.model, a.dataset, method=a.method, alpha=a.alpha, epochs=a.epochs, hidden=a.hidden,
                       ood=a.ood, device=a.device, max_items=a.max_items,
                       **({"weights_path": a.weights} if a.weights else {}))
        det.save(a.out)
        if a.report:
            Path(a.report).parent.mkdir(parents=True, exist_ok=True)
            Path(a.report).write_text(json.dumps(rep, indent=2, default=str))
        print(json.dumps(rep, indent=2, default=str))
    else:
        det = load(a.head, device=a.device)
        for path in a.files:
            pred = det.predict(path)
            print(json.dumps({"file": path, "fake_prob": round(pred.fake_prob, 4), "label": pred.label,
                              **pred.details["uncertainty"]}, default=str))


if __name__ == "__main__":
    main()
