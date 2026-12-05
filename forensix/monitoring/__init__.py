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
           "drift_report", "extract", "fit_reference", "merge_stores", "mmd_test", "profile", "psi", "check_drift"]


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
