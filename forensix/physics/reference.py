"""Reference scoring: physics detectors calibrated on real media.

A hand-set range turns a measurement into "inside or outside"; most clips land inside and score
exactly 0, so the score can't rank them. Reference scoring keeps the measurement's information:

1. For each constraint, a **reference distribution** of the measurement over real media (stored as
   a quantile table, no raw data). A clip's measurement becomes a tail probability ``p``: the share
   of real media at least as extreme, in the direction the physics says is suspicious (one-sided, or
   two-sided for variation laws where both splicing and synthetic over-regularity violate physics).
   No fakes are ever used.
2. Active constraints are combined with **Covariance-Adjusted Stouffer Z + Bonferroni Guardrail**
   (``method="stouffer"``; legacy ``method="fisher"`` tables remain fully supported):
   - Smooth continuous laws (e.g., vocal-fold jitter, HNR, respiratory pause duration) convert via
     mid-p normal scores ``z_j = Φ⁻¹(1 - p_mid,j)`` and combine with
     ``Z_stouffer = sum(z_j) / sqrt(1ᵀ R 1)``, where ``R`` is the correlation matrix estimated on
     real media so correlated physics cues aren't double-counted.
   - Hard boundary guardrails (e.g., anatomical vocal-tract length outside 10-21 cm, pitch-jump
     discontinuities, digital silence, zero-inflated laws with >=50% mass at the floor) do not
     dilute the smooth Stouffer sum with zeros; instead they trigger the Bonferroni extreme-violation
     guard ``Z_bonf = Φ⁻¹(1 - k * min_j p_j)`` whenever any physical law is broken at the
     Bonferroni-adjusted ``ALPHA`` level (``k * min_j p_j <= 0.01``).
3. ``S`` is **calibrated on real clips scored out of fold**: speaker/channel groups are split into
   folds, each clip is scored against references built without its group, and the detector's score
   is the share of those real clips with a lower ``S``. A score of 0.99 means "more unusual than
   99% of real media", so thresholding at 0.99 gives ~1% false alarms on reference-like media.
4. **Honest 3-state verdict**: calibrated scores in ``[0.85, 0.99)`` — and ALL uncalibrated
   provisional detectors — explicitly emit ``verdict="unsure"`` with a plain-English reason rather
   than guessing.
"""

from __future__ import annotations

import json
import math
import random
from datetime import date
from pathlib import Path

import numpy as np
from scipy.special import ndtri

FORMAT = "forensix-physics-reference/1"
PACKAGED = Path(__file__).with_name("reference.json")
QUANTILES = 401          # grid points per stored distribution
MIN_REAL = 100           # real measurements a constraint needs to get a reference
MIN_CALIBRATION = 50     # held-out real clips needed to calibrate a detector
THRESHOLD = 0.99         # decision threshold: about 1% false alarms on reference-like media
UNSURE_THRESHOLD = 0.85  # calibrated scores in [0.85, 0.99) explicitly report "unsure"
ALPHA = 0.01             # false-alarm budget per detector for the per-constraint violations

# Physically two-sided variation laws: abnormally high = splice, abnormally low = synthetic
# over-regularity. Never learned from fakes.
TWO_SIDED_CONSTRAINTS: dict[str, set[str]] = {
    "phys-room": {"rt60_variation"},
}

# Hard boundary / splice guardrails: satisfactory inside normal human/room limits, fire via
# Bonferroni guard when broken instead of diluting continuous phonation/respiration cues.
GUARDRAIL_CONSTRAINTS: dict[str, set[str]] = {
    "phys-voice": {"f0_jump_rate_per_s", "vtl_out_of_range_cm", "vtl_variation"},
    "phys-room": {"digital_silence_fraction"},
}

# Anomaly-only physics detectors whose absence of a violation does NOT certify authenticity
# (e.g. a single-room TTS clip has no room splice; a face swap can keep the source head motion).
ANOMALY_ONLY_DETECTORS: set[str] = {
    "phys-room",
    "phys-motion",
    "phys-lighting",
    "phys-bloodflow",
}


def load(table=None) -> dict | None:
    """A reference table from a path or dict; None loads the packaged one, if any."""
    if table is None:
        return json.loads(PACKAGED.read_text()) if PACKAGED.exists() else None
    table = table if isinstance(table, dict) else json.loads(Path(table).read_text())
    return table if table.get("format") == FORMAT else None


def is_reference(table) -> bool:
    if table is None:
        return False
    if isinstance(table, dict):
        return table.get("format") == FORMAT
    try:
        return json.loads(Path(table).read_text()).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def tail_p(x: float, quantiles: list[float], n: int) -> float:
    """P(X >= x) under a distribution stored as an evenly spaced quantile grid, floored at 1/(n+1)
    (the reference can't show anything rarer than its own sample)."""
    q = np.asarray(quantiles, dtype=np.float64)
    m, floor = len(q), 1.0 / (n + 1)
    i = int(np.searchsorted(q, x, side="left"))   # grid points strictly below x
    if i == 0:
        return 1.0
    if i == m:
        return floor
    lo, hi = q[i - 1], q[i]
    frac = (x - lo) / (hi - lo) if hi > lo else 1.0
    return max(1.0 - ((i - 1) + frac) / (m - 1), floor)


def _tail_p_strict(x: float, quantiles: list[float], n: int) -> float:
    """P(X > x) under an evenly spaced quantile grid, floored at 1/(n+1)."""
    q = np.asarray(quantiles, dtype=np.float64)
    m, floor = len(q), 1.0 / (n + 1)
    i = int(np.searchsorted(q, x, side="right"))  # grid points <= x
    if i == 0:
        return 1.0
    if i == m:
        return floor
    lo, hi = q[i - 1], q[i]
    frac = (x - lo) / (hi - lo) if hi > lo else 0.0
    return max(1.0 - ((i - 1) + frac) / (m - 1), floor)


def _constraint_p(v: float, c: dict) -> tuple[float, float]:
    """Return ``(p_tail, p_mid)`` for one measurement ``v`` under constraint entry ``c``."""
    q = c["quantiles"]
    n = c["n"]
    floor = 1.0 / (n + 1)
    if c.get("direction") == "both":
        if q[-1] - q[0] <= 1e-12:
            return (1.0, 0.5) if abs(v - q[0]) <= 1e-12 else (floor, floor)
        p_hi = tail_p(v, q, n)
        p_hi_gt = _tail_p_strict(v, q, n)
        neg_q = [-val for val in reversed(q)]
        p_lo = tail_p(-v, neg_q, n)
        p_lo_gt = _tail_p_strict(-v, neg_q, n)
        p = max(floor, min(1.0, 2.0 * min(p_hi, p_lo)))
        mid_hi = 0.5 * (p_hi + p_hi_gt)
        mid_lo = 0.5 * (p_lo + p_lo_gt)
        p_mid = max(floor, min(1.0 - floor, 2.0 * min(mid_hi, mid_lo)))
        return p, p_mid
    xv = c["sign"] * v
    if q[-1] - q[0] <= 1e-12:
        # Degenerate constant constraint (e.g. 100% of real media == 0.0): exact neutral at floor,
        # extreme violation as soon as value strictly exceeds the floor.
        return (1.0, 0.5) if xv <= q[0] + 1e-12 else (floor, floor)
    p_ge = tail_p(xv, q, n)
    p_gt = _tail_p_strict(xv, q, n)
    p_mid = max(floor, min(1.0 - floor, 0.5 * (p_ge + p_gt)))
    return p_ge, p_mid


def _grid(values) -> list[float]:
    return [round(float(v), 6) for v in np.quantile(np.asarray(values, dtype=np.float64), np.linspace(0, 1, QUANTILES))]


def _sign(prior: tuple) -> float:
    start, full = prior[0], prior[1]
    return 1.0 if full > start else -1.0


def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def fisher_statistic(measured: dict, entry: dict) -> tuple[float | None, dict[str, float]]:
    """Legacy Fisher statistic ``(S, {constraint: p})`` over applicable constraints."""
    ps = {}
    for k, c in entry["constraints"].items():
        v = measured.get(k)
        if _finite(v):
            ps[k], _ = _constraint_p(v, c)
    if not ps:
        return None, ps
    return float(sum(-math.log(p) for p in ps.values())), ps


def stouffer_statistic(measured: dict, entry: dict) -> tuple[float | None, dict[str, float]]:
    """Covariance-adjusted Stouffer Z on continuous constraints + Bonferroni extreme guardrail."""
    ps: dict[str, float] = {}
    zs_cont: dict[str, float] = {}
    for k, c in entry["constraints"].items():
        v = measured.get(k)
        if _finite(v):
            p, p_mid = _constraint_p(v, c)
            ps[k] = p
            if not c.get("guardrail", False):
                zs_cont[k] = float(ndtri(np.clip(1.0 - p_mid, 1e-9, 1.0 - 1e-9)))
    if not ps:
        return None, ps

    if zs_cont:
        active = list(zs_cont.keys())
        if "corr" in entry and "corr_keys" in entry:
            idx_map = {k: i for i, k in enumerate(entry["corr_keys"])}
            corr_full = np.asarray(entry["corr"], dtype=np.float64)
            idx = [idx_map[k] for k in active if k in idx_map]
            if len(idx) == len(active):
                r_sub = corr_full[np.ix_(idx, idx)]
            else:
                r_sub = np.eye(len(active), dtype=np.float64)
        else:
            r_sub = np.eye(len(active), dtype=np.float64)
        denom = math.sqrt(max(float(r_sub.sum()), 1e-6))
        z_stouffer = float(sum(zs_cont[k] for k in active)) / denom
    else:
        z_stouffer = 0.0

    p_bonf = min(1.0 - 1e-9, max(1e-9, len(ps) * min(ps.values())))
    z_bonf = float(ndtri(1.0 - p_bonf))
    if not zs_cont:
        return z_bonf, ps
    if p_bonf <= ALPHA:
        return float(max(z_stouffer, z_bonf)), ps
    return float(z_stouffer), ps


def _statistic(measured: dict, entry: dict) -> tuple[float | None, dict[str, float]]:
    if entry.get("method", "fisher") == "stouffer":
        return stouffer_statistic(measured, entry)
    return fisher_statistic(measured, entry)


def verdict_for(
    score_value: float,
    scoring: str,
    constraints: dict,
    detector_name: str | None = None,
) -> tuple[str, str | None]:
    """Honest 3-state verdict (``'real' | 'unsure' | 'fake'``) and explanation for any physics detector.

    - Uncalibrated provisional detectors NEVER guess 'real' or 'fake' — they always return
      ``verdict='unsure'`` with a clear explanation of what they observed.
    - Scope-limited anomaly detectors (room splices, head kinematics, lighting, rPPG) flag
      ``'fake'`` only when calibrated and breaking the 99% physical threshold, and report
      ``'unsure'`` otherwise because absence of e.g. a room splice cannot certify single-clip
      synthetic speech is authentic.
    """
    applicable = [e for e in constraints.values() if e.get("applicable", True) and e.get("measured") is not None]
    if scoring != "reference":
        if not applicable:
            return "unsure", "No physical constraints could be measured on this clip"
        if score_value >= 0.5:
            return (
                "unsure",
                f"Uncalibrated provisional priors flagged a physical anomaly (score {score_value:.2f}); "
                "fit a domain reference or corroborate with a calibrated detector before deciding",
            )
        return (
            "unsure",
            "Uncalibrated provisional priors found no obvious physical violation, "
            "but uncalibrated physics checks cannot certify authenticity alone",
        )
    if not applicable:
        return "unsure", "No calibrated physical constraints could be measured on this clip"
    if score_value >= THRESHOLD:
        return "fake", None
    if score_value >= UNSURE_THRESHOLD:
        return (
            "unsure",
            f"Borderline physical anomaly (more unusual than {score_value:.0%} of real reference media, "
            f"below the {THRESHOLD:.0%} alert threshold)",
        )
    if detector_name in ANOMALY_ONLY_DETECTORS:
        return (
            "unsure",
            f"No calibrated {detector_name} physical violation detected, "
            "but this detector checks a narrow physical law and cannot certify authenticity alone",
        )
    if len(applicable) < 2:
        return "unsure", "Only 1 physical constraint could be measured — insufficient evidence to certify authenticity"
    return "real", None


def score(measured: dict, entry: dict, provisional: dict) -> tuple[float, dict]:
    """``(score, evidence)`` for one clip; same shape as ``base.constraint_report``.

    Constraints without a reference keep their provisional range for the evidence, but only
    referenced constraints count towards the score."""
    from forensix.physics.base import violation

    stat, ps = _statistic(measured, entry)
    cal = entry["calibration"]
    value = 0.0 if stat is None else 1.0 - tail_p(stat, cal["quantiles"], cal["n"])
    k_ref = max(len(entry["constraints"]), 1)
    evidence = {}
    for k, prior in provisional.items():
        v = measured.get(k)
        c = entry["constraints"].get(k)
        if c is None:   # no reference: report against the provisional range, outside the score
            start, full = prior[0], prior[1]
            e = {"expected_range_start": start, "worse": "higher" if full > start else "lower",
                 "prior": "provisional", "in_score": False}
            if _finite(v):
                e.update(measured=round(float(v), 4), violation=round(violation(v, start, full), 3))
            else:
                e.update(measured=None, violation=None, applicable=False)
            evidence[k] = e
            continue
        if c.get("direction") == "both":
            q_arr = np.asarray(c["quantiles"])
            q_lo = float(np.quantile(q_arr, ALPHA / (2.0 * k_ref)))
            q_hi = float(np.quantile(q_arr, 1.0 - ALPHA / (2.0 * k_ref)))
            e = {"expected_range_start": [round(q_lo, 4), round(q_hi, 4)],
                 "worse": "both", "prior": "reference", "in_score": True}
        else:
            # the value real media stay below (or above) at this detector's false-alarm budget
            q_start = np.quantile(np.asarray(c["quantiles"]), 1.0 - ALPHA / k_ref)
            e = {"expected_range_start": round(float(c["sign"] * q_start), 4),
                 "worse": "higher" if c["sign"] > 0 else "lower", "prior": "reference", "in_score": True}
        if k in ps:
            p = ps[k]
            lo, hi = -math.log(ALPHA / k_ref), -math.log(1.0 / (c["n"] + 1))
            ramp = float(np.clip((-math.log(p) - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else float(p <= ALPHA / k_ref)
            e.update(measured=round(float(v), 4), p_real=round(p, 5), violation=round(ramp, 3))
        else:
            e.update(measured=None, violation=None, applicable=False)
        evidence[k] = e
    return round(value, 4), evidence


def _constraints(measured: list[dict], prior_table: dict, min_real: int,
                 two_sided: set[str] | None = None,
                 guardrails: set[str] | None = None) -> dict:
    two_sided = two_sided or set()
    guardrails = guardrails or set()
    out = {}
    for k, prior in prior_table.items():
        is_both = k in two_sided
        s = 1.0 if is_both else _sign(prior)
        vals = [s * m[k] for m in measured if _finite(m.get(k))]
        if len(vals) >= min_real:
            q = _grid(vals)
            is_guard = (k in guardrails) or (q[len(q) // 2] - q[0] <= 1e-9)
            entry = {
                "sign": s,
                "n": len(vals),
                "median": round(float(s * np.median(vals)), 6),
                "quantiles": q,
            }
            if is_both:
                entry["direction"] = "both"
            if is_guard:
                entry["guardrail"] = True
            out[k] = entry
    return out


def _estimate_corr(measured: list[dict], constraints: dict) -> tuple[list[str], list[list[float]]]:
    """Pairwise real-data normal-score correlation matrix over continuous constraints."""
    keys = [k for k, c in constraints.items() if not c.get("guardrail", False)]
    k = len(keys)
    if k <= 1:
        return keys, [[1.0]] if k == 1 else []
    Z = np.full((len(measured), k), np.nan, dtype=np.float64)
    for j, name in enumerate(keys):
        c = constraints[name]
        for i, m in enumerate(measured):
            v = m.get(name)
            if _finite(v):
                _, p_mid = _constraint_p(v, c)
                Z[i, j] = float(ndtri(np.clip(1.0 - p_mid, 1e-9, 1.0 - 1e-9)))
    R = np.eye(k, dtype=np.float64)
    for a in range(k):
        for b in range(a + 1, k):
            ok = np.isfinite(Z[:, a]) & np.isfinite(Z[:, b])
            if ok.sum() >= 20 and Z[ok, a].std() > 1e-8 and Z[ok, b].std() > 1e-8:
                r = float(np.corrcoef(Z[ok, a], Z[ok, b])[0, 1])
                if math.isfinite(r):
                    R[a, b] = R[b, a] = float(np.clip(r, -0.95, 0.95))
    R = 0.90 * R + 0.10 * np.eye(k)
    vals, vecs = np.linalg.eigh(R)
    vals = np.maximum(vals, 0.1)
    R = (vecs * vals) @ vecs.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    return keys, [[round(float(x), 4) for x in row] for row in R]


def fit(rows: list[dict], provisional: dict[str, dict[str, tuple]], folds: int = 5, seed: int = 0,
        sources: list[str] | None = None, method: str = "stouffer") -> dict:
    """A reference table from real clips only.

    ``rows`` are measurement records (``scripts/calibrate_physics.py measure``): ``group`` and
    ``detectors[name]["measured"]``. The constraint distributions and inter-constraint correlation
    matrix use real clips only. The combined statistic is calibrated by cross-fitting over ``folds``
    folds of groups: each clip is scored against distributions built without its group, so no clip
    calibrates its own score and every group contributes to the calibration.
    """
    if method not in ("stouffer", "fisher"):
        raise ValueError(f"Unsupported method {method!r}; expected 'stouffer' or 'fisher'")
    table = {"format": FORMAT, "created": date.today().isoformat(), "sources": sources or [],
             "method": method, "threshold": THRESHOLD, "unsure_threshold": UNSURE_THRESHOLD,
             "alpha": ALPHA, "detectors": {}, "skipped": {}}
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    fold_of = {g: i % folds for i, g in enumerate(groups)}
    for name, prior_table in provisional.items():
        two_sided = TWO_SIDED_CONSTRAINTS.get(name, set()) if method == "stouffer" else set()
        guardrails = GUARDRAIL_CONSTRAINTS.get(name, set()) if method == "stouffer" else set()
        measured = [(fold_of[r["group"]], m) for r in rows if (m := r.get("detectors", {}).get(name, {}).get("measured"))]
        all_m = [m for _, m in measured]
        constraints = _constraints(all_m, prior_table, MIN_REAL, two_sided=two_sided, guardrails=guardrails)
        if not constraints:
            table["skipped"][name] = f"fewer than {MIN_REAL} real measurements for every constraint"
            continue
        stats = []
        for f in range(folds):
            train_m = [m for g, m in measured if g != f]
            others = _constraints(train_m, {k: prior_table[k] for k in constraints}, 1,
                                  two_sided=two_sided, guardrails=guardrails)
            if not others:
                continue
            fold_entry: dict = {"method": method, "constraints": others}
            if method == "stouffer":
                ck, cm = _estimate_corr(train_m, others)
                fold_entry["corr_keys"] = ck
                fold_entry["corr"] = cm
            stats += [s for s in (_statistic(m, fold_entry)[0] for g, m in measured if g == f)
                      if s is not None]
        if len(stats) < MIN_CALIBRATION or len(groups) < folds:
            table["skipped"][name] = (f"only {len(stats)} real clips in {len(groups)} groups to calibrate "
                                      f"(need {MIN_CALIBRATION} clips and {folds} groups)")
            continue
        cal_grid = _grid(stats)
        if cal_grid[-1] - cal_grid[0] <= 1e-6:
            table["skipped"][name] = "degenerate calibration distribution (all referenced constraints constant on real data)"
            continue
        det_entry: dict = {
            "method": method,
            "constraints": constraints,
            "n_fit": len(measured),
            "calibration": {"n": len(stats), "folds": folds, "quantiles": cal_grid},
            "kept_provisional": sorted(set(prior_table) - set(constraints)),
        }
        if method == "stouffer":
            ck, cm = _estimate_corr(all_m, constraints)
            det_entry["corr_keys"] = ck
            det_entry["corr"] = cm
        table["detectors"][name] = det_entry
    return table
