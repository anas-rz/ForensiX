"""Distribution monitoring: is the data still what the models were trained on?

- :mod:`~forensix.monitoring.features`: statistical media features and the detector's learned embedding.
- :class:`Reference`: a model version's reference profile; per-input conformal novelty p-values.
- :func:`drift_report`: window-level drift tests (KS/PSI, MMD, classifier two-sample test, novelty rate).
- :class:`PredictionStore`: every prediction, ground truth as it arrives, drift reports, lifecycle runs.
- :class:`Monitor` / :class:`MonitoredDetector`: assess and record each prediction.

Command line: ``python -m forensix.monitoring --help`` (drift, timeline, queue, label, reference).
"""

from forensix.monitoring.drift import drift_report, mmd_test, psi
from forensix.monitoring.features import EmbeddingTap, extract
from forensix.monitoring.monitor import Monitor, MonitoredDetector, fit_reference, profile
from forensix.monitoring.reference import Reference, conformal_p
from forensix.monitoring.store import PredictionStore, merge_stores

__all__ = ["EmbeddingTap", "Monitor", "MonitoredDetector", "PredictionStore", "Reference", "conformal_p",
           "drift_report", "extract", "fit_reference", "merge_stores", "mmd_test", "profile", "psi", "check_drift",
           "reference_from_store"]


def check_drift(store, model: str, reference, days: float = 7, until: float | None = None,
                version: str | None = None, level: float = 0.01, save: bool = True) -> dict:
    """Run :func:`drift_report` on the last ``days`` of ``model``'s predictions in ``store`` and save it."""
    import time

    store = PredictionStore(store) if not isinstance(store, PredictionStore) else store
    ref = Reference.load(reference) if not isinstance(reference, Reference) else reference
    until = until or time.time()
    since = until - days * 86400
    w = store.window(model, ref.feature_names, since, until, version)
    report = drift_report(ref, w["features"], w["scores"], w["embeddings"], w["p_values"], level=level)
    report["window"] = {"days": days, "since": since, "until": until}
    if save:
        store.save_drift(model, report, version or ref.version, (since, until))
    return report


def reference_from_store(store, model: str, n: int = 500, version: str | None = None,
                         threshold: float | None = None, seed: int = 0) -> Reference:
    """A starting :class:`Reference` from the first ``n`` predictions ``model`` recorded (of ``version``,
    if given), for a model that has none yet: from then on, inputs and windows are compared with what
    the deployment saw when it started. Labels are used where analysts added them. It describes early
    traffic rather than training data, so replace it with a fitted one (:func:`fit_reference`, or a
    lifecycle run) when you can."""
    import time

    import numpy as np

    from forensix.monitoring.features import FEATURES

    store = PredictionStore(store) if not isinstance(store, PredictionStore) else store
    rows = store.rows(model, version=version, limit=n)
    if len(rows) < 20:
        raise ValueError(f"{model}: {len(rows)} stored predictions, a reference needs at least 20")
    modalities = [r["modality"] for r in rows if r["modality"]]
    modality = max(set(modalities), key=modalities.count) if modalities else None
    rows = [r for r in rows if r["modality"] == modality] if modality else rows
    names = list(FEATURES.get(modality, ()))
    x = np.array([[np.nan if r["features"].get(k) is None else r["features"][k] for k in names] for r in rows],
                 np.float64).reshape(len(rows), len(names))
    embs = [r["embedding"] for r in rows]
    emb = np.stack(embs) if all(e is not None for e in embs) and len({e.size for e in embs}) == 1 else None
    scores = np.array([np.nan if r["score"] is None else r["score"] for r in rows])
    labels = [{"fake": 1, "real": 0}.get(r["truth"], -1) for r in rows]
    span = time.strftime("%Y-%m-%d", time.gmtime(rows[0]["ts"])), time.strftime("%Y-%m-%d", time.gmtime(rows[-1]["ts"]))
    return Reference.fit(model, x, scores, labels, emb, names, modality, threshold, seed=seed,
                         version=version or rows[0]["version"],
                         source=f"bootstrap: first {len(rows)} stored predictions ({span[0]} to {span[1]})")
