"""Has the stream of inputs changed since the model was trained? Window-level drift tests.

``drift_report(reference, window)`` compares a window of recent inputs (for example last week's, from
the :class:`~forensix.monitoring.store.PredictionStore`) with the model version's reference sample, with
five families of tests. No labels are needed.

1. **Media features** (statistical): a two-sample Kolmogorov-Smirnov test per feature, with the
   Benjamini-Hochberg correction across features, and the population stability index (PSI) as the
   effect size (< 0.1 stable, 0.1-0.25 moderate, > 0.25 large; Yurdakul, 2018).
2. **Scores**: KS and PSI on the detector's raw scores, and the flag rate at the model's threshold
   against the reference's (Fisher exact test). Score drift without labels can mean new fakes or new
   reals; it is the signal to label a sample and recalibrate.
3. **Embeddings** (learned): maximum mean discrepancy with a Gaussian kernel on the whitened PCA
   embedding, median-heuristic bandwidth, permutation p-value (Gretton et al., 2012; Rabanser et al.,
   2019, "Failing Loudly").
4. **Classifier two-sample test** (learned): a logistic regression trained to tell reference from
   window inputs on features and embeddings; cross-validated AUC well above 0.5 means the two differ,
   and its weights say how (Lopez-Paz & Oquab, 2017).
5. **Novelty rate**: the share of window inputs whose per-input conformal p-value is below ``alpha``,
   against the ``alpha`` expected when nothing changed (one-sided binomial test). This is the most
   direct "new kind of input" alarm.

Family p-values are combined with Holm's correction at ``level``; ``severity`` is ``stable``,
``warning`` (significant, small effect) or ``shift`` (significant and large), with recommendations.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest, fisher_exact, ks_2samp

from forensix.monitoring.reference import Reference

MIN_WINDOW = 30


def psi(reference, window, bins: int = 10) -> float:
    """Population stability index of ``window`` against ``reference`` on reference quantile bins."""
    ref = np.asarray(reference, np.float64)
    new = np.asarray(window, np.float64)
    ref, new = ref[np.isfinite(ref)], new[np.isfinite(new)]
    if ref.size < bins or new.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / ref.size
    b = np.bincount(np.searchsorted(edges, new, side="right"), minlength=len(edges) + 1) / new.size
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def mmd_test(x: np.ndarray, y: np.ndarray, permutations: int = 200, max_n: int = 300,
             seed: int = 0) -> tuple[float, float]:
    """``(MMD^2, permutation p-value)`` with a Gaussian kernel (median-heuristic bandwidth)."""
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        x = x[rng.choice(len(x), max_n, replace=False)]
    if len(y) > max_n:
        y = y[rng.choice(len(y), max_n, replace=False)]
    z = np.concatenate([x, y])
    sq = np.sum(z**2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0)
    bandwidth = np.median(d2[np.triu_indices(len(z), 1)]) or 1.0
    k = np.exp(-d2 / bandwidth)
    n = len(x)

    def stat(idx):
        a, b = idx[:n], idx[n:]
        return k[np.ix_(a, a)].mean() + k[np.ix_(b, b)].mean() - 2 * k[np.ix_(a, b)].mean()

    base = np.arange(len(z))
    observed = stat(base)
    null = [stat(rng.permutation(len(z))) for _ in range(permutations)]
    return float(observed), float((1 + np.sum(np.asarray(null) >= observed)) / (permutations + 1))


def _logistic_fit(x, y, l2: float = 1.0):
    def loss(w):
        z = x @ w[:-1] + w[-1]
        ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[:-1] ** 2)
        p = 1 / (1 + np.exp(-z))
        grad = np.concatenate([x.T @ (p - y) + l2 * w[:-1], [np.sum(p - y)]])
        return ll, grad

    return minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x


def _auc(scores, labels) -> float:
    from scipy.stats import rankdata

    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if not n1 or not n0:
        return float("nan")
    r = rankdata(scores)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def classifier_test(x_ref: np.ndarray, x_new: np.ndarray, names: list[str], folds: int = 5,
                    max_n: int = 1000, seed: int = 0) -> dict:
    """Cross-validated logistic-regression two-sample test: AUC, accuracy, binomial p-value, and the
    inputs that tell the window apart from the reference (largest standardized weights)."""
    rng = np.random.default_rng(seed)
    n = min(len(x_ref), len(x_new), max_n)   # balanced, so chance accuracy is 0.5
    a = x_ref[rng.choice(len(x_ref), n, replace=False)]
    b = x_new[rng.choice(len(x_new), n, replace=False)]
    x = np.concatenate([a, b])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
    x = (x - mu) / sd
    fold = rng.permutation(len(x)) % folds
    scores = np.empty(len(x))
    for f in range(folds):
        w = _logistic_fit(x[fold != f], y[fold != f])
        scores[fold == f] = x[fold == f] @ w[:-1] + w[-1]
    correct = int(np.sum((scores > 0) == (y == 1)))
    w = _logistic_fit(x, y)[:-1]
    top = np.argsort(-np.abs(w))[:5]
    return {"auc": round(_auc(scores, y), 4), "accuracy": round(correct / len(y), 4), "n_per_side": int(n),
            "p_value": float(binomtest(correct, len(y), 0.5, alternative="greater").pvalue),
            "distinguishing": {names[i]: round(float(w[i]), 3) for i in top}}


def _holm(pvals: dict[str, float], level: float) -> dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, m = {}, len(items)
    still = True
    for i, (k, p) in enumerate(items):
        still = still and p <= level / (m - i)
        out[k] = bool(still)
    return out


def drift_report(reference: Reference, features=None, scores=None, embeddings=None, p_values=None,
                 level: float = 0.01, alpha: float = 0.05, permutations: int = 200, seed: int = 0) -> dict:
    """Compare a window of inputs with ``reference`` (see the module docstring).

    ``features`` (m, d) in the reference's feature order, ``scores`` (m,) raw detector scores,
    ``embeddings`` (m, D) and ``p_values`` (m,) per-input combined novelty p-values; any may be None.
    """
    report: dict = {"model": reference.model, "reference_version": reference.version, "level": level,
                    "alpha": alpha, "families": {}}
    m = max((len(a) for a in (features, scores, embeddings, p_values) if a is not None), default=0)
    report["n_window"], report["n_reference"] = int(m), int(len(reference.scores))
    if m < MIN_WINDOW:
        report.update(severity="insufficient", significant=[],
                      recommendations=[f"only {m} inputs in the window; drift tests need at least {MIN_WINDOW}"])
        return report
    fam = report["families"]

    if features is not None and len(reference.feature_names):
        x = np.asarray(features, np.float64)
        rows, pv = {}, []
        for j, name in enumerate(reference.feature_names):
            r, w = reference.features[:, j], x[:, j]
            r, w = r[np.isfinite(r)], w[np.isfinite(w)]
            if r.size < 10 or w.size < 10 or (np.ptp(r) == 0 and np.ptp(w) == 0 and r[0] == w[0]):
                continue
            p = float(ks_2samp(r, w).pvalue)
            shift = (np.median(w) - reference.feat_median[j]) / reference.feat_scale[j]
            rows[name] = {"ks_p": p, "psi": round(psi(r, w), 4), "shift_mads": round(float(shift), 2),
                          "reference_median": round(float(np.median(r)), 4), "window_median": round(float(np.median(w)), 4)}
            pv.append(p)
        if pv:
            adj = benjamini_hochberg(pv)
            for (name, row), a in zip(rows.items(), adj):
                row["ks_p_adjusted"] = round(float(a), 6)
                row["ks_p"] = round(row["ks_p"], 6)
            changed = sorted((n for n, r in rows.items() if r["ks_p_adjusted"] < level),
                             key=lambda n: -abs(rows[n]["psi"] if np.isfinite(rows[n]["psi"]) else 0))
            fam["features"] = {"p_value": float(np.min(adj)), "changed": changed,
                               "max_psi": round(float(np.nanmax([r["psi"] for r in rows.values()])), 4),
                               "per_feature": rows}

    if scores is not None:
        s = np.asarray(scores, np.float64)
        s = s[np.isfinite(s)]
        out = {"ks_p": float(ks_2samp(reference.scores, s).pvalue), "psi": round(psi(reference.scores, s), 4),
               "reference_mean": round(float(np.mean(reference.scores)), 4), "window_mean": round(float(np.mean(s)), 4)}
        ps = [out["ks_p"]]
        if reference.threshold is not None:
            new_hit, old_hit = int(np.sum(s >= reference.threshold)), int(np.sum(reference.scores >= reference.threshold))
            out["reference_flag_rate"] = round(old_hit / len(reference.scores), 4)
            out["window_flag_rate"] = round(new_hit / len(s), 4)
            out["flag_rate_p"] = float(fisher_exact([[new_hit, len(s) - new_hit],
                                                    [old_hit, len(reference.scores) - old_hit]]).pvalue)
            ps.append(out["flag_rate_p"])
        out["p_value"] = min(1.0, len(ps) * min(ps))
        fam["scores"] = out

    proj_ref = proj_new = None
    if embeddings is not None and reference.has_embeddings:
        e = np.asarray(embeddings, np.float64)
        ok = np.isfinite(e).all(axis=1)
        if ok.sum() >= MIN_WINDOW and e.shape[1] == reference.emb_mean.size:
            proj_ref, proj_new = reference.projections, reference.whiten(e[ok])
            stat, p = mmd_test(proj_ref, proj_new, permutations, seed=seed)
            fam["embeddings"] = {"mmd2": round(stat, 6), "p_value": p, "n": int(ok.sum())}

    if features is not None and len(reference.feature_names):
        def design(feats, proj):
            z = np.nan_to_num(np.clip(reference.robust_z(feats), -20, 20))
            return z if proj is None else np.concatenate([z, proj], axis=1)
        names = list(reference.feature_names)
        if proj_ref is not None and len(proj_new) == len(features):
            names += [f"embedding_pc{i + 1}" for i in range(proj_ref.shape[1])]
            fam["classifier"] = classifier_test(design(reference.features, proj_ref),
                                                design(np.asarray(features, np.float64), proj_new), names, seed=seed)
        else:
            fam["classifier"] = classifier_test(design(reference.features, None),
                                                design(np.asarray(features, np.float64), None), names, seed=seed)

    if p_values is not None:
        p = np.asarray(p_values, np.float64)
        p = p[np.isfinite(p)]
        if p.size >= MIN_WINDOW:
            # Against the held-out reference rather than a fixed alpha: with a finite calibration set the
            # realised rate on unchanged data scatters around alpha, and a large window would flag that.
            k = int(np.sum(p < alpha))
            n_cal = int(reference.stat_calibration.size)
            k_cal = max(1, int(round(alpha * n_cal)))
            fam["novelty"] = {"rate": round(k / p.size, 4), "expected": alpha, "n": int(p.size),
                              "p_value": float(fisher_exact([[k, p.size - k], [k_cal, n_cal - k_cal]],
                                                            alternative="greater").pvalue)}

    sig = _holm({k: v["p_value"] for k, v in fam.items()}, level)
    report["significant"] = [k for k, v in sig.items() if v]
    large = []
    if "features" in fam and fam["features"]["max_psi"] > 0.25 and "features" in report["significant"]:
        large.append("features")
    if "scores" in fam and "scores" in report["significant"] and (
            fam["scores"]["psi"] > 0.25 or abs(fam["scores"].get("window_flag_rate", 0)
                                               - fam["scores"].get("reference_flag_rate", 0)) > 0.1):
        large.append("scores")
    if "classifier" in fam and "classifier" in report["significant"] and fam["classifier"]["auc"] > 0.7:
        large.append("classifier")
    if "novelty" in fam and "novelty" in report["significant"] and fam["novelty"]["rate"] > 3 * alpha:
        large.append("novelty")
    if "embeddings" in report["significant"] and ("classifier" in large or "novelty" in large):
        large.append("embeddings")
    report["large_effects"] = large
    report["severity"] = "shift" if large else "warning" if report["significant"] else "stable"
    report["recommendations"] = _recommend(report)
    return report


def _recommend(report: dict) -> list[str]:
    fam, sig = report["families"], set(report["significant"])
    rec = []
    if report["severity"] == "stable":
        return ["no change detected: keep the current model and calibration"]
    if sig & {"novelty", "embeddings"}:
        rec.append("inputs unlike the training data are arriving: label the media in the labelling queue "
                   "(most novel first) and fine-tune if the detector misses them")
    if "scores" in sig:
        s = fam["scores"]
        flag = (f", flag rate {s['reference_flag_rate']:.1%} -> {s['window_flag_rate']:.1%}"
                if "window_flag_rate" in s else "")
        rec.append(f"the detector's scores moved (mean {s['reference_mean']} -> {s['window_mean']}, PSI {s['psi']}"
                   f"{flag}): label a sample of recent media and check the calibration")
    if "features" in sig:
        changed = fam["features"]["changed"][:4]
        rec.append(f"input conditions changed ({', '.join(changed)}): check accuracy on labelled media "
                   "from the new conditions before acting")
    if "classifier" in sig and not rec:
        top = list(fam["classifier"]["distinguishing"])[:3]
        rec.append(f"recent inputs are distinguishable from the reference (mostly by {', '.join(top)}): "
                   "label a sample to see whether accuracy changed")
    return rec
