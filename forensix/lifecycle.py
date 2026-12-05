"""The weekly adaptation cycle: monitor, decide, retrain or recalibrate, gate, version, promote.

New generators, codecs and capture devices arrive every week. Retraining that often is only safe if a
bad candidate can never reach production and a good one can be rolled back in one call, so every run
follows the same steps and leaves a report:

1. **Monitor** (no labels needed): the last ``days`` of predictions in the
   :class:`~forensix.monitoring.PredictionStore` against the production version's reference profile
   (:func:`~forensix.monitoring.drift_report`): media-feature, score, embedding, classifier
   two-sample and novelty-rate tests.
2. **Gather labelled evidence**: new labelled media (a dataset folder/ZIP or a Hugging Face dataset,
   e.g. fakes from a generator released this week, plus reals from your traffic) and predictions
   that analysts labelled in the store (only those whose media was kept). Split by group into
   train / calibration / test (60/20/20), so near-duplicates never straddle a split.
3. **Decide** what the evidence supports:

   - ``finetune`` when production's AUC on the new labelled data is below ``Gates.auc_floor``
     (the detector can't separate the new fakes: recalibration can't fix ranking);
   - ``recalibrate`` when the ranking holds but the calibration no longer does
     (:func:`forensix.calibration.drift_check`), or production has no calibration;
   - ``no_change`` otherwise; ``needs_labels`` when the inputs drifted but nothing is labelled
     (the report lists the labelling queue: most novel inputs first).

   On the **first run** (the hub has no version of the model) with too few new labels, the replay
   data is used instead: the registered model is calibrated and profiled on it and becomes v1, so a
   fresh deployment starts with a calibration and a reference profile. Without a reference profile,
   the drift tests compare recent traffic with the earliest stored predictions. With
   ``allow_finetune=False`` (``--no-finetune``, for CPU-only runners) a run that needs fine-tuning
   recalibrates instead and reports ``finetune_needed``.

4. **Build the candidate**: fine-tune production (``mode``: ``head``, ``norm``, ``lora`` or
   ``full``) on the new training split mixed with a *replay* sample of earlier training data, so the
   model learns the new fakes without forgetting the old ones (experience replay; Rolnick et al.,
   2019); then fit its calibration and its reference profile.
5. **Gate** (champion vs challenger, on data neither saw in training):

   - golden set: the candidate's AUC may not drop by more than ``max_golden_auc_drop`` (lower bound
     of a paired, stratified bootstrap 95% interval of the difference);
   - golden reals: the false-alarm rate at the candidate's conformal threshold may not exceed
     ``alpha + max_false_alarm_excess``, nor be significantly above ``alpha`` (binomial test);
   - new test split: a fine-tuned candidate must beat production's AUC by ``min_new_auc_gain``.

6. **Version and promote**: the candidate (delta weights, calibration, reference, this report) is
   pushed to the :class:`~forensix.modelhub.ModelHub` as a new immutable version under ``candidate``,
   and becomes ``production`` only if every gate passed and ``promote="auto"``. The run is recorded
   in the store, so the timeline shows when data drifted and what was done about it.

    python -m forensix.lifecycle --model commfor --hub hf://your-org/forensix-models \\
        --store /data/predictions.db --new-data hf-dataset://your-org/forensix-new-media \\
        --golden golden.zip --replay replay.zip --mode norm --device cuda

Schedule it weekly (``.github/workflows/adapt.yml``, or the Kubernetes CronJob in
``deploy/kubernetes/adapt/``). Exit status: 0 nothing to do or promoted, 3 candidate pushed but not
promoted (a human should look), 4 needs labels, 5 fine-tuning needed but not allowed in this run.
"""

from __future__ import annotations

import json
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ACTIONS = ("no_change", "needs_labels", "recalibrate", "finetune")


@dataclass
class Gates:
    auc_floor: float = 0.9                 # production AUC on new labelled data below this -> fine-tune
    max_golden_auc_drop: float = 0.01      # candidate vs production on the golden set (bootstrap lower bound)
    max_false_alarm_excess: float = 0.02   # golden false-alarm rate at most alpha + this
    min_new_auc_gain: float = 0.0          # fine-tuned candidate must beat production on the new test split
    min_per_class: int = 20                # fewer labelled items per class: decide nothing, ask for labels


# -- data -----------------------------------------------------------------------------------------

def load_items(source, workdir: Path) -> list:
    """Items from a dataset folder or ZIP, or ``hf-dataset://org/name[/subfolder]`` (a Hugging Face
    dataset repo in the ForensiX dataset format; ``HF_TOKEN`` for private ones)."""
    from forensix.dataset import extract_dataset, read_dataset

    if source is None:
        return []
    source = str(source)
    if source.startswith("hf-dataset://"):
        from huggingface_hub import snapshot_download

        parts = source[len("hf-dataset://"):].split("/")
        repo_id, rest = "/".join(parts[:2]), "/".join(parts[2:])
        root = Path(snapshot_download(repo_id, repo_type="dataset", local_dir=workdir / repo_id.replace("/", "__")))
        return read_dataset(root / rest if rest else root).items
    root = Path(source)
    if root.is_file():
        root = extract_dataset(root, workdir / root.stem)
    return read_dataset(root).items


def store_items(store, model: str, since: float) -> list:
    """Analyst-labelled predictions whose media the monitor kept (``keep_media_dir``)."""
    from forensix.dataset import Item

    out, seen = [], set()
    for r in store.rows(model, since=since, labelled_only=True):
        uri = r.get("media_uri")
        if uri and Path(uri).is_file() and uri not in seen:
            seen.add(uri)
            out.append(Item(Path(uri), r["truth"], r["sha256"] or uri))
    return out


def split_items(items: list, fractions=(0.6, 0.2, 0.2), seed: int = 0) -> tuple[list, list, list]:
    """Train / calibration / test, by group."""
    groups = sorted({it.group for it in items})
    random.Random(seed).shuffle(groups)
    cut1 = int(round(len(groups) * fractions[0]))
    cut2 = int(round(len(groups) * (fractions[0] + fractions[1])))
    part = {g: 0 if i < cut1 else 1 if i < cut2 else 2 for i, g in enumerate(groups)}
    out = ([], [], [])
    for it in items:
        out[part[it.group]].append(it)
    return out


def _balanced_sample(items: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    out = []
    for label in ("real", "fake"):
        pool = [it for it in items if it.label == label]
        rng.shuffle(pool)
        out += pool[: n // 2]
    return out


# -- metrics --------------------------------------------------------------------------------------

def _auc(scores, labels) -> float | None:
    from scipy.stats import rankdata

    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return None
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_auc_difference(a, b, labels, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) on the same items, with a stratified paired bootstrap 95% interval."""
    a, b, y = np.asarray(a, float), np.asarray(b, float), np.asarray(labels, bool)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, y = a[ok], b[ok], y[ok]
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(_auc(a[idx], y[idx]) - _auc(b[idx], y[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(_auc(a, y) - _auc(b, y), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _score(detector, items, log=None) -> np.ndarray:
    out = np.full(len(items), np.nan)
    for i, it in enumerate(items):
        try:
            out[i] = detector.predict(it.path).fake_prob
        except Exception as e:   # undecodable, no face, too short: the item doesn't count
            if log:
                log(f"  skipped {it.path.name}: {type(e).__name__}")
    return out


# -- the cycle ------------------------------------------------------------------------------------

def run_cycle(model: str, hub, *, store=None, new_data=None, golden=None, replay=None, days: float = 7,
              mode: str = "norm", epochs: int = 3, alpha: float = 0.05, device: str = "cpu",
              promote: str = "auto", force_action: str | None = None, gates: Gates | None = None,
              replay_ratio: float = 1.0, max_reference: int = 1000, seed: int = 0, workdir=None,
              allow_finetune: bool = True, bootstrap: bool = True, probabilistic: str | None = None,
              log=print, **finetune_options) -> dict:
    """One adaptation cycle for ``model`` (see the module docstring). Returns the report.

    ``bootstrap``: while production is still the registered model ("base": nothing in the hub yet) and
    there are too few new labels, the replay data (what the model should already handle) is used to
    calibrate it and fit its reference profile, so the first run creates v1 instead of waiting for
    labels. ``allow_finetune=False`` (e.g. on CPU-only CI): when the evidence calls for fine-tuning, the
    run recalibrates instead and sets ``report["finetune_needed"]``. ``probabilistic`` (``"sngp"`` or
    ``"bayesian"``): for voice detectors, also fit a probability-aware head (:mod:`forensix.probabilistic`) on the candidate's
    weights and store it with the version; a head that can't be fitted is reported, never fatal."""
    import torch

    import forensix
    from forensix import finetuning
    from forensix.calibration import Calibration, calibrate_scores, drift_check
    from forensix.modelhub import ModelHub
    from forensix.monitoring import PredictionStore, Reference, check_drift, fit_reference, reference_from_store

    if promote not in ("auto", "never"):
        raise ValueError("promote must be 'auto' or 'never' (promote manually with forensix.modelhub)")
    if force_action is not None and force_action not in ACTIONS:
        raise ValueError(f"force_action must be one of {ACTIONS}")
    gates = gates or Gates()
    hub = ModelHub(hub) if isinstance(hub, str) else hub
    store = PredictionStore(store) if isinstance(store, (str, Path)) else store
    tmp = tempfile.TemporaryDirectory()
    work = Path(workdir) if workdir else Path(tmp.name)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()

    prod_files = hub.pull(model, "production")
    prod_version = prod_files.get("version", "base")
    report = {"model": model, "from_version": prod_version, "to_version": None, "action": None,
              "promoted": False, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
              "gates_config": asdict(gates), "mode": mode, "alpha": alpha}
    log(f"{model}: production is {prod_version}")

    # 1. monitor
    prod_ref = Reference.load(prod_files["reference"]) if "reference" in prod_files else None
    if store is not None and prod_ref is None:   # no profile yet: compare with the earliest stored traffic
        try:
            prod_ref = reference_from_store(store, model, 500, None if prod_version == "base" else prod_version)
            report["drift_reference"] = prod_ref.source
        except ValueError as e:
            log(f"  no reference profile and {e}: skipping the drift tests")
    if store is not None and prod_ref is not None:
        report["drift"] = check_drift(store, model, prod_ref, days)
        log(f"  drift over the last {days:g} days: {report['drift']['severity']}")

    # 2. labelled evidence
    new = load_items(new_data, work / "new") + (store_items(store, model, started - days * 86400) if store else [])
    golden_items = load_items(golden, work / "golden")
    replay_items = load_items(replay, work / "replay")
    counts = {"real": sum(it.label == "real" for it in new), "fake": sum(it.label == "fake" for it in new)}
    report["new_data"] = counts
    replay_counts = {c: sum(it.label == c for it in replay_items) for c in ("real", "fake")}
    if (bootstrap and prod_version == "base" and min(counts.values()) < gates.min_per_class
            and min(replay_counts.values()) >= gates.min_per_class and force_action in (None, "recalibrate")):
        # first run: calibrate the registered model on the data it should already handle, so the hub has
        # a production version (calibration + reference profile) from the start
        new, replay_items = new + replay_items, []
        counts = {c: counts[c] + replay_counts[c] for c in counts}
        force_action = "recalibrate"
        report["bootstrap"] = True
        log(f"  bootstrap: no version yet, calibrating on {len(new)} replay (and new) items")
    if min(counts.values()) < gates.min_per_class and force_action != "recalibrate":
        drifted = report.get("drift", {}).get("severity") in ("warning", "shift")
        report["action"] = "needs_labels" if drifted else "no_change"
        report["reason"] = (f"{counts['real']} real and {counts['fake']} fake new labelled items "
                            f"(need {gates.min_per_class} per class to evaluate a change)")
        if store is not None:
            report["labelling_queue"] = store.labelling_queue(model, 20)
        return _finish(report, store, tmp, log)
    train, cal, test = split_items(new, seed=seed)
    replay_train, replay_cal, replay_test = split_items(replay_items, seed=seed) if replay_items else ([], [], [])
    if not golden_items:
        # without a golden set, held-out replay data guards against forgetting (on a bootstrap run the
        # replay data is the new data, so its held-out test split)
        golden_items = test if report.get("bootstrap") else replay_test
        report["golden_source"] = ("bootstrap held-out split" if report.get("bootstrap") else
                                   "replay held-out split") if golden_items else None
    else:
        report["golden_source"] = str(golden)

    # 3. score production and decide
    det = forensix.load(model, device=device)
    base_state = {k: v.detach().cpu().clone() for k, v in det.network.state_dict().items()} \
        if hasattr(det, "network") else None
    if "weights" in prod_files:
        finetuning.apply(det, prod_files["weights"])
    prod_cal = Calibration.load(prod_files["calibration"]) if "calibration" in prod_files else None
    evaluation = cal + test
    y_eval = [it.is_fake for it in evaluation]
    log(f"  scoring production on {len(evaluation)} new labelled and {len(golden_items)} golden items")
    prod_eval = _score(det, evaluation, log)
    prod_test = prod_eval[len(cal):]
    prod_golden = _score(det, golden_items, log) if golden_items else np.array([])
    prod_auc = _auc(prod_eval, y_eval)
    report["production"] = {"auc_new": prod_auc, "auc_golden": _auc(prod_golden, [it.is_fake for it in golden_items])
                            if golden_items else None}
    cal_drift = None
    if prod_cal is not None:
        y = np.array(y_eval)
        cal_drift = drift_check(prod_cal, prod_eval[y & np.isfinite(prod_eval)], prod_eval[~y & np.isfinite(prod_eval)])
        report["production"]["calibration_drift"] = cal_drift
    if report.get("bootstrap"):
        action = "recalibrate"
        report["reason"] = "first run: no production version yet"
        if prod_auc is not None and prod_auc < gates.auc_floor:
            report["finetune_needed"] = True
            report["reason"] += f" (AUC {prod_auc:.3f} on the replay data is below {gates.auc_floor}: consider fine-tuning)"
    elif force_action:
        action = force_action
        report["reason"] = "forced"
    elif prod_auc is not None and prod_auc < gates.auc_floor:
        action = "finetune"
        report["reason"] = f"production AUC {prod_auc:.3f} on the new data is below {gates.auc_floor}"
    elif prod_cal is None or (cal_drift and cal_drift["recalibrate"]):
        action = "recalibrate"
        report["reason"] = "no calibration yet" if prod_cal is None else "the calibration no longer matches the new data"
    else:
        action = "no_change"
        report["reason"] = f"production AUC {prod_auc:.3f} and calibration hold on the new data"
    if action == "finetune" and not allow_finetune:
        action = "recalibrate"
        report["finetune_needed"] = True
        report["reason"] += "; fine-tuning is off for this run, so recalibrating in the meantime"
    report["action"] = action
    log(f"  decision: {action} ({report['reason']})")
    if action in ("no_change", "needs_labels"):
        return _finish(report, store, tmp, log)
    if action == "finetune" and not hasattr(det, "network"):
        raise ValueError(f"{model} has no trainable network; use force_action='recalibrate'")

    # 4. candidate
    weights_path = prod_files.get("weights")
    if action == "finetune":
        n_replay = int(len(train) * replay_ratio)
        mix = train + (_balanced_sample(replay_train, n_replay, seed) if replay_train else [])
        log(f"  fine-tuning ({mode}) on {len(train)} new + {len(mix) - len(train)} replay items")
        det, ft = finetuning.finetune(det, items=mix, mode=mode, epochs=epochs, device=device, seed=seed,
                                      log=log, **finetune_options)
        report["finetune"] = {k: v for k, v in ft.items() if k != "history"} | {"history": ft.get("history")}
        delta = {k: v.detach().cpu().contiguous() for k, v in det.network.state_dict().items()
                 if k in base_state and not torch.equal(v.detach().cpu(), base_state[k])}
        weights_path = work / f"{model}-candidate.safetensors"
        finetuning.save(det, weights_path, "delta", ft, delta)
        report["finetune"]["changed_tensors"] = len(delta)
        cand_eval = _score(det, evaluation, log)
        cand_golden = _score(det, golden_items, log) if golden_items else np.array([])
    else:
        cand_eval, cand_golden = prod_eval, prod_golden
    del base_state

    cal_items = cal + replay_cal
    cal_scores = np.concatenate([cand_eval[: len(cal)], _score(det, replay_cal, log) if replay_cal else []])
    calibration, cal_report = calibrate_scores(model, cal_scores, [it.is_fake for it in cal_items],
                                               [it.group for it in cal_items], alpha,
                                               source=f"lifecycle {time.strftime('%Y-%m-%d')}",
                                               raw_threshold=getattr(det, "threshold", None))
    cal_path = work / f"{model}-calibration.json"
    calibration.save(cal_path)
    report["calibration"] = {k: cal_report[k] for k in ("n_real", "n_fake", "auc", "conformal_threshold", "cv",
                                                        "warnings") if k in cal_report}

    ref_items = (train + replay_train)[:max_reference] + cal_items
    reference, _ = fit_reference(det, [it.path for it in ref_items], [it.label for it in ref_items],
                                 max_items=max_reference, seed=seed, log=log)
    ref_path = work / f"{model}-reference.npz"
    reference.save(ref_path)

    # 5. gates
    gate = {}
    y_golden = [it.is_fake for it in golden_items]
    if golden_items:
        diff = paired_auc_difference(cand_golden, prod_golden, y_golden, seed=seed)
        gate["golden_auc"] = {"candidate": _auc(cand_golden, y_golden), "production": _auc(prod_golden, y_golden),
                              **diff, "passed": diff["ci95"][0] >= -gates.max_golden_auc_drop}
        real = cand_golden[~np.array(y_golden) & np.isfinite(cand_golden)]
        if real.size:
            from scipy.stats import binomtest

            flagged = int(np.sum(real > calibration.threshold))
            rate = flagged / real.size
            p = float(binomtest(flagged, real.size, alpha, alternative="greater").pvalue)
            gate["golden_false_alarms"] = {"rate": round(rate, 4), "n_real": int(real.size), "p_above_alpha": round(p, 4),
                                           "passed": rate <= alpha + gates.max_false_alarm_excess and p >= 0.05}
    else:
        gate["golden_auc"] = {"passed": False, "reason": "no golden set and no replay data to hold out"}
    if action == "finetune":
        y_test = [it.is_fake for it in test]
        diff = paired_auc_difference(cand_eval[len(cal):], prod_test, y_test, seed=seed)
        gate["new_data_auc"] = {"candidate": _auc(cand_eval[len(cal):], y_test), "production": _auc(prod_test, y_test),
                                **diff, "passed": diff["difference"] > gates.min_new_auc_gain}
    report["gates"] = gate
    passed = all(g.get("passed", False) for g in gate.values())
    report["gates_passed"] = passed
    log(f"  gates: {'passed' if passed else 'FAILED'} " + ", ".join(f"{k}={g.get('passed')}" for k, g in gate.items()))

    # 5b. probability-aware head on the candidate's own embedding
    proba_path = None
    if probabilistic:
        from forensix import probabilistic as proba

        try:
            phead, prep = proba.fit(det, items=train + cal + test + replay_items, method=probabilistic,
                                    alpha=alpha, seed=seed, log=log)
            report["probabilistic"] = {k: prep[k] for k in ("method", "splits", "test", "warnings") if k in prep}
            if prep.get("head_worse_than_detector"):   # never ship a head that loses to the detector
                report["probabilistic"]["stored"] = False
                log("  probabilistic head is worse than the detector on held-out data: not stored")
            else:
                proba_path = phead.save(work / f"{model}-probabilistic.zip")
        except Exception as e:   # e.g. too few items, or a detector without an embedding tap
            report["probabilistic"] = {"error": f"{type(e).__name__}: {e}"}
            log(f"  probabilistic head not fitted: {e}")

    # 6. version and promote
    metrics = {"auc_new": _auc(cand_eval, y_eval), "threshold": calibration.threshold,
               **({"auc_golden": gate["golden_auc"].get("candidate")} if golden_items else {})}
    metrics = {k: None if v is None else round(float(v), 4) for k, v in metrics.items()}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    version = hub.push(model, weights=weights_path, calibration=cal_path, reference=ref_path, report=report,
                       probabilistic=proba_path,
                       parent=None if prod_version == "base" else prod_version, action=action, metrics=metrics)
    report["to_version"] = version
    log(f"  pushed {model} {version} to {hub.location} (candidate)")
    if passed and promote == "auto":
        hub.promote(model, version, "production", reason=f"lifecycle {action}: gates passed")
        report["promoted"] = True
        log(f"  promoted {version} to production")
    return _finish(report, store, tmp, log)


def _finish(report: dict, store, tmp, log) -> dict:
    report.setdefault("finished", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if store is not None:
        store.save_run(report["model"], report)
    tmp.cleanup()
    return report


def report_to_markdown(report: dict) -> str:
    lines = [f"# {report['model']}: lifecycle run {report.get('started', '')}", "",
             f"- **Action:** {report['action']} ({report.get('reason', '')})",
             f"- **Versions:** {report['from_version']} -> {report.get('to_version') or 'unchanged'}"
             f"{' (promoted to production)' if report.get('promoted') else ''}",
             f"- **New labelled data:** {report.get('new_data')}"]
    if report.get("bootstrap"):
        lines += ["- **Bootstrap:** first run, calibrated on the replay data"]
    if report.get("finetune_needed"):
        lines += ["- **Fine-tuning needed:** run this cycle where fine-tuning is allowed (a GPU runner)"]
    if d := report.get("drift"):
        lines += [f"- **Drift (last window):** {d['severity']}; significant: {', '.join(d.get('significant', [])) or 'none'}"]
        lines += [f"  - {r}" for r in d.get("recommendations", [])]
    if p := report.get("production"):
        lines += [f"- **Production on new data:** AUC {p.get('auc_new')}; golden AUC {p.get('auc_golden')}"]
    if g := report.get("gates"):
        lines += ["", "| Gate | Passed | Detail |", "|---|---|---|"]
        for k, v in g.items():
            detail = {kk: vv for kk, vv in v.items() if kk != "passed"}
            lines.append(f"| {k} | {'yes' if v.get('passed') else 'no'} | `{json.dumps(detail, default=str)}` |")
    if q := report.get("labelling_queue"):
        lines += ["", f"Label these first ({len(q)} shown): " + ", ".join((r.get("sha256") or str(r["id"]))[:12] for r in q[:10])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="python -m forensix.lifecycle", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hub", required=True, help="hf://org/repo or a local registry folder")
    ap.add_argument("--store", help="PredictionStore SQLite file (drift + analyst labels)")
    ap.add_argument("--new-data", help="new labelled media: dataset folder/ZIP or hf-dataset://org/name")
    ap.add_argument("--golden", help="fixed regression set the candidate must not get worse on")
    ap.add_argument("--replay", help="earlier training data, mixed in so the model doesn't forget")
    ap.add_argument("--days", type=float, default=7)
    ap.add_argument("--mode", default="norm", choices=["head", "norm", "lora", "full"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--promote", default="auto", choices=["auto", "never"])
    ap.add_argument("--force-action", choices=list(ACTIONS))
    ap.add_argument("--no-finetune", action="store_true",
                    help="never fine-tune (CPU-only runners): recalibrate instead and exit 5 if fine-tuning is needed")
    ap.add_argument("--probabilistic", choices=["sngp", "bayesian"],
                    help="also fit a probability-aware head (forensix.probabilistic) and store it with the version")
    ap.add_argument("--no-bootstrap", action="store_true",
                    help="don't calibrate on the replay data when the hub has no version of the model yet")
    ap.add_argument("--auc-floor", type=float, default=Gates.auc_floor)
    ap.add_argument("--max-golden-auc-drop", type=float, default=Gates.max_golden_auc_drop)
    ap.add_argument("--report", help="write the report here (.json and .md)")
    a = ap.parse_args(argv)
    gates = Gates(auc_floor=a.auc_floor, max_golden_auc_drop=a.max_golden_auc_drop)
    rep = run_cycle(a.model, a.hub, store=a.store, new_data=a.new_data, golden=a.golden, replay=a.replay,
                    days=a.days, mode=a.mode, epochs=a.epochs, alpha=a.alpha, device=a.device, promote=a.promote,
                    force_action=a.force_action, gates=gates, allow_finetune=not a.no_finetune,
                    bootstrap=not a.no_bootstrap, probabilistic=a.probabilistic)
    if a.report:
        out = Path(a.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str))
        out.with_suffix(".md").write_text(report_to_markdown(rep))
    print(report_to_markdown(rep))
    if rep["action"] == "needs_labels":
        sys.exit(4)
    if rep.get("finetune_needed"):
        sys.exit(5)
    if rep.get("to_version") and not rep["promoted"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
