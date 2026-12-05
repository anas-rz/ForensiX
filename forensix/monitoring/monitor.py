"""Monitor every prediction: novelty against the model's reference, and a durable record.

    from forensix.monitoring import Monitor, fit_reference

    ref, _ = fit_reference("commfor", dataset="training_sample.zip")     # once per model version
    ref.save("refs/commfor.npz")

    monitor = Monitor(store="predictions.db", references={"commfor": "refs/commfor.npz"})
    det = monitor.wrap(forensix.load("commfor"), version="v3")
    pred = det.predict("upload.jpg")
    pred.details["monitor"]   # {'p_stat': 0.41, 'p_learned': 0.003, 'p_value': 0.006,
                              #  'out_of_distribution': True, 'unusual_features': {...}}

``out_of_distribution`` means this input is unlike the model's reference inputs (in its media statistics
or in the detector's own embedding), so the score deserves less trust: route it to review, and it goes
to the top of the labelling queue for the next retraining.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np

from forensix.monitoring.features import FEATURES, extract, feature_vector, modality_of, try_tap
from forensix.monitoring.reference import Reference
from forensix.monitoring.store import PredictionStore


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Monitor:
    """Scores novelty and records predictions. ``store`` is a path or a :class:`PredictionStore`
    (None: assess only); ``references`` maps model names to :class:`Reference` objects or files.
    ``keep_media_dir`` copies the files of out-of-distribution inputs there (named by SHA-256) so they
    can be labelled and used for retraining; nothing else is kept.

    ``bootstrap_n``: a model (version) without a reference gets one from its first ``bootstrap_n``
    recorded predictions (:func:`~forensix.monitoring.reference_from_store`), saved in ``bootstrap_dir``
    when given, so monitoring starts learning what normal looks like as soon as traffic arrives. A
    reference given in ``references`` or set later (a model hub version's) always takes precedence."""

    def __init__(self, store=None, references: dict | None = None, alpha: float = 0.05,
                 store_embeddings: bool = True, keep_media_dir: str | Path | None = None,
                 bootstrap_n: int | None = None, bootstrap_dir: str | Path | None = None):
        self.store = PredictionStore(store) if isinstance(store, (str, Path)) else store
        self.references = {k: Reference.load(v) if isinstance(v, (str, Path)) else v
                           for k, v in (references or {}).items()}
        self.alpha = alpha
        self.store_embeddings = store_embeddings
        self.keep_media_dir = Path(keep_media_dir) if keep_media_dir else None
        if bootstrap_n and bootstrap_n < 80:
            raise ValueError("bootstrap_n must be at least 80: with fewer held-out inputs no p-value can "
                             "fall below 0.05, so nothing would ever be flagged (500+ is better)")
        self.bootstrap_n = bootstrap_n if bootstrap_n and self.store is not None else None
        self.bootstrap_dir = Path(bootstrap_dir) if bootstrap_dir else None
        self.bootstrapped: dict[str, Reference] = {}
        self._counts: dict[tuple, int] = {}
        if self.bootstrap_n and self.bootstrap_dir and self.bootstrap_dir.is_dir():
            for f in self.bootstrap_dir.glob("*.npz"):
                try:
                    self.bootstrapped[f.stem] = Reference.load(f)
                except Exception:   # a damaged file: fit again from the store
                    pass

    def reference(self, model: str, version: str | None = None) -> Reference | None:
        """The model's reference: one given or set explicitly, else a bootstrapped one fitted on the same
        version's traffic."""
        if model in self.references:
            return self.references[model]
        ref = self.bootstrapped.get(model)
        return ref if ref is not None and (version is None or ref.version == version) else None

    def _maybe_bootstrap(self, model: str, version: str | None) -> None:
        key = (model, version)
        if key not in self._counts:
            self._counts[key] = self.store.count(model, version)
        else:
            self._counts[key] += 1
        if self._counts[key] < self.bootstrap_n:
            return
        from forensix.monitoring import reference_from_store

        try:
            ref = reference_from_store(self.store, model, self.bootstrap_n, version)
        except ValueError:
            self._counts[key] = 0   # e.g. too few rows of one modality: try again after another bootstrap_n
            return
        self.bootstrapped[model] = ref
        if self.bootstrap_dir:
            ref.save(self.bootstrap_dir / f"{model}.npz")

    def set_reference(self, model: str, reference: Reference | str | Path) -> None:
        self.references[model] = Reference.load(reference) if isinstance(reference, (str, Path)) else reference

    def observe(self, model: str, prediction, media=None, *, sha256: str | None = None, embedding=None,
                version: str | None = None, source: str | None = None, modality: str | None = None,
                features: dict | None = None, sample_rate: int | None = None) -> dict:
        """Assess and record one prediction; returns the summary added to ``details["monitor"]``."""
        if features is None and media is not None:
            try:
                modality, features = extract(media, modality, sample_rate)
            except Exception:   # an input the detector read but the feature code can't: record without
                features = {}
        modality = modality or (modality_of(media) if media is not None else None)
        ref = self.reference(model, version)
        summary: dict = {}
        if ref is not None:
            vec = feature_vector(features, ref.modality) if features and ref.modality in FEATURES else None
            summary = ref.assess(vec, embedding, self.alpha)
        if sha256 is None and isinstance(media, (str, Path)):
            sha256 = sha256_of(media)
        media_uri = None
        if self.keep_media_dir and summary.get("out_of_distribution") and isinstance(media, (str, Path)) and sha256:
            self.keep_media_dir.mkdir(parents=True, exist_ok=True)
            dest = self.keep_media_dir / f"{sha256}{Path(media).suffix.lower()}"
            if not dest.exists():
                shutil.copyfile(media, dest)
            media_uri = str(dest)
        if self.store is not None:
            verdict = (prediction.details.get("confidence") or {}).get("verdict") if prediction.details else None
            summary["record_id"] = self.store.record(
                model, prediction.fake_prob, version=version, sha256=sha256, modality=modality,
                label=prediction.label, threshold=prediction.threshold, verdict=verdict,
                p_value=summary.get("p_value"), ood=summary.get("out_of_distribution"), features=features,
                embedding=embedding if self.store_embeddings else None, media_uri=media_uri, source=source)
            if ref is None and self.bootstrap_n:
                self._maybe_bootstrap(model, version)
        return summary

    def wrap(self, detector, version: str | None = None, source: str | None = None) -> "MonitoredDetector":
        return MonitoredDetector(detector, self, version, source)


class MonitoredDetector:
    """A detector whose predictions are assessed and recorded by a :class:`Monitor`. Same ``predict``
    and ``predict_batch`` as the detector; each prediction gains ``details["monitor"]``."""

    def __init__(self, detector, monitor: Monitor, version: str | None = None, source: str | None = None):
        self.detector, self.monitor, self.version, self.source = detector, monitor, version, source
        self.name = detector.name
        self.tap = try_tap(detector)

    def __getattr__(self, item):   # threshold, device, network, ... of the wrapped detector
        return getattr(self.detector, item)

    def _finish(self, pred, media, embedding, sample_rate=None):
        summary = self.monitor.observe(self.name, pred, media, embedding=embedding, version=self.version,
                                       source=self.source, sample_rate=sample_rate)
        pred.details["monitor"] = summary
        return pred

    def predict(self, media, **kwargs):
        if self.tap:
            self.tap.take()
        pred = self.detector.predict(media, **kwargs)
        rows = self.tap.take() if self.tap else None
        emb = rows.mean(axis=0) if rows is not None and len(rows) else None
        return self._finish(pred, media, emb, kwargs.get("sample_rate"))

    def predict_batch(self, items, **kwargs):
        if not self.tap:
            return [self._finish(p, m, None, kwargs.get("sample_rate"))
                    for p, m in zip(self.detector.predict_batch(items, **kwargs), items)]
        self.tap.take()
        preds = self.detector.predict_batch(items, **kwargs)
        rows = self.tap.take()
        per_item = [max(1, len(p.segment_fake_probs)) for p in preds]   # audio: one row per window
        if rows is None or len(rows) != sum(per_item):
            return [self.predict(m, **kwargs) for m in items]   # can't map rows to items: one at a time
        out, i = [], 0
        for p, m, k in zip(preds, items, per_item):
            out.append(self._finish(p, m, rows[i : i + k].mean(axis=0), kwargs.get("sample_rate")))
            i += k
        return out

    def close(self):
        if self.tap:
            self.tap.close()


def profile(detector, media, labels=None, log=None) -> dict:
    """Score ``media`` with ``detector`` and collect what a reference needs: scores, media features and
    embeddings. Files the detector or the feature code can't read are skipped and listed."""
    tap = try_tap(detector)
    scores, feats, embs, keep, skipped, modalities = [], [], [], [], [], []
    labels = list(labels) if labels is not None else [None] * len(media)
    try:
        for i, m in enumerate(media):
            try:
                if tap:
                    tap.take()
                pred = detector.predict(m)
                rows = tap.take() if tap else None
                modality, f = extract(m)
            except Exception as e:
                skipped.append({"file": str(m), "error": f"{type(e).__name__}: {e}"})
                continue
            scores.append(pred.fake_prob)
            feats.append(f)
            embs.append(rows.mean(axis=0) if rows is not None and len(rows) else None)
            modalities.append(modality)
            keep.append(i)
            if log and len(keep) % 100 == 0:
                log(f"  profiled {len(keep)}/{len(media)}")
    finally:
        if tap:
            tap.close()
    modality = max(set(modalities), key=modalities.count) if modalities else None
    names = list(FEATURES.get(modality, ()))
    x = np.array([[f.get(k, np.nan) for k in names] for f in feats], np.float64).reshape(len(feats), len(names))
    emb = None
    if embs and all(e is not None for e in embs) and len({e.size for e in embs}) == 1:
        emb = np.stack(embs)
    y = np.array([-1 if labels[i] is None else int(labels[i] in (1, True, "fake")) for i in keep])
    return {"scores": np.array(scores), "features": x, "feature_names": names, "embeddings": emb,
            "labels": y, "modality": modality, "kept": keep, "skipped": skipped}


def fit_reference(model, media=None, labels=None, dataset=None, version: str | None = None,
                  device: str = "cpu", max_items: int | None = 2000, seed: int = 0, log=print,
                  **load_options) -> tuple[Reference, dict]:
    """Fit a model version's :class:`Reference` from representative inputs: what it was trained or
    calibrated on (a ForensiX dataset folder/ZIP, or a list of files with optional labels). Returns
    ``(reference, profile)``; the profile holds the scores, so a lifecycle run reuses them."""
    import random
    import tempfile

    from forensix.dataset import extract_dataset, read_dataset

    tmp = None
    if dataset is not None:
        root = Path(dataset)
        if root.is_file():
            tmp = tempfile.TemporaryDirectory()
            root = extract_dataset(root, tmp.name)
        items = read_dataset(root).items
        media, labels = [it.path for it in items], [it.label for it in items]
    if media is None:
        raise ValueError("give media or dataset")
    media = list(media)
    labels = list(labels) if labels is not None else None
    if max_items and len(media) > max_items:
        idx = sorted(random.Random(seed).sample(range(len(media)), max_items))
        media = [media[i] for i in idx]
        labels = [labels[i] for i in idx] if labels is not None else None
    if isinstance(model, str):
        import forensix

        detector = forensix.load(model, device=device, **load_options)
    else:
        detector = model
    log(f"{detector.name}: profiling {len(media)} reference inputs")
    prof = profile(getattr(detector, "detector", detector), media, labels, log)
    if tmp is not None:
        tmp.cleanup()
    ref = Reference.fit(detector.name, prof["features"], prof["scores"], prof["labels"], prof["embeddings"],
                        prof["feature_names"], prof["modality"], getattr(detector, "threshold", None),
                        seed=seed, version=version, source=f"{len(prof['kept'])} inputs")
    return ref, prof
