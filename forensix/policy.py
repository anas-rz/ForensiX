"""Unified Forensic Verdict & Policy Engine.

Combines heterogeneous ForensiX evidence into a single defensible decision
(``allow``, ``flag``, ``label_ai``, ``block``, ``escalate_human``) using a
three-tier forensic hierarchy:

1. **Tier 1 — Cryptographic & Deterministic Provenance** (C2PA tampering,
   signed AI declarations, invisible watermarks, verified camera capture).
2. **Tier 2 — Calibrated & Statistical Detectors** (conformal prediction sets,
   detector scores, cross-modal fusion, identity verification).
3. **Tier 3 — Corroborating Signals** (physics priors, metadata editing signs,
   manipulation localization cues).

Works identically on Python :class:`~forensix.types.Prediction` objects and
HTTP ``/v1/detect`` result dictionaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from forensix.types import Prediction


@dataclass(frozen=True)
class Policy:
    name: str
    description: str
    fake_threshold: float = 0.70
    uncertain_low: float = 0.35
    conflict_threshold: float = 0.85
    aggregation: str = "max"  # "max" | "mean"
    require_identity: bool = False
    action_on_fake: str = "block"
    action_on_declared_ai: str = "flag"
    action_on_tampered: str = "block"
    action_on_uncertain: str = "escalate_human"
    escalate_on_edited: bool = False
    escalate_on_physics_anomaly: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


POLICIES: dict[str, Policy] = {
    "default": Policy(
        name="default",
        description="Balanced forensic policy: honors cryptographic provenance, uses calibrated prediction "
                    "sets when available, flags/blocks high-confidence fakes, and escalates conflicts or uncertainty.",
        fake_threshold=0.70,
        uncertain_low=0.35,
        conflict_threshold=0.85,
        aggregation="max",
        action_on_fake="block",
        action_on_declared_ai="flag",
        action_on_tampered="block",
        action_on_uncertain="escalate_human",
        escalate_on_edited=False,
        escalate_on_physics_anomaly=True,
    ),
    "kyc_strict": Policy(
        name="kyc_strict",
        description="Strict identity verification / KYC onboarding policy: zero tolerance for identity mismatch, "
                    "tampering, or moderate-risk spoofing; escalates any uncertain or out-of-distribution evidence.",
        fake_threshold=0.55,
        uncertain_low=0.25,
        conflict_threshold=0.70,
        aggregation="max",
        require_identity=True,
        action_on_fake="block",
        action_on_declared_ai="block",
        action_on_tampered="block",
        action_on_uncertain="escalate_human",
        escalate_on_edited=True,
        escalate_on_physics_anomaly=True,
    ),
    "newsroom_verify": Policy(
        name="newsroom_verify",
        description="Editorial / fact-checking verification policy: prioritizes C2PA provenance and tampering, "
                    "escalates provenance-vs-detector conflicts and editing traces for journalist review.",
        fake_threshold=0.75,
        uncertain_low=0.35,
        conflict_threshold=0.75,
        aggregation="mean",
        action_on_fake="flag",
        action_on_declared_ai="flag",
        action_on_tampered="block",
        action_on_uncertain="escalate_human",
        escalate_on_edited=True,
        escalate_on_physics_anomaly=True,
    ),
    "trust_and_safety": Policy(
        name="trust_and_safety",
        description="High-precision platform moderation policy (EU AI Act Art. 50 friendly): applies 'label_ai' "
                    "to signed AI declarations, blocks tampered/high-confidence undeclared fakes, minimizes false alarms.",
        fake_threshold=0.85,
        uncertain_low=0.50,
        conflict_threshold=0.90,
        aggregation="mean",
        action_on_fake="block",
        action_on_declared_ai="label_ai",
        action_on_tampered="block",
        action_on_uncertain="flag",
        escalate_on_edited=False,
        escalate_on_physics_anomaly=False,
    ),
    "contact_center_fraud": Policy(
        name="contact_center_fraud",
        description="Voice fraud & call-center defense policy: aggressive on cloned voice and speaker mismatch, "
                    "rapidly escalates suspicious callers to step-up authentication.",
        fake_threshold=0.60,
        uncertain_low=0.30,
        conflict_threshold=0.75,
        aggregation="max",
        require_identity=True,
        action_on_fake="block",
        action_on_declared_ai="block",
        action_on_tampered="block",
        action_on_uncertain="escalate_human",
        escalate_on_edited=False,
        escalate_on_physics_anomaly=True,
    ),
}
POLICIES["balanced"] = POLICIES["default"]


def get_policy(policy: str | Policy = "default") -> Policy:
    if isinstance(policy, Policy):
        return policy
    key = str(policy).strip().lower()
    if key not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}. Available: {', '.join(sorted(POLICIES))}")
    return POLICIES[key]


def list_policies() -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for p in POLICIES.values():
        if p.name not in seen:
            seen.add(p.name)
            out.append(p.to_dict())
    return out


def _normalize_entry(name: str, raw: Prediction | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize either a Prediction object or an HTTP result dict into a uniform record."""
    if isinstance(raw, Prediction):
        family = _family_of(raw.model or name, raw.score_type)
        d = raw.details or {}
        prov = None
        if raw.score_type == "provenance" or family == "provenance":
            prov = {k: d.get(k) for k in ("verdict", "summary", "findings")}
        conf = None
        if "prediction_set" in d:
            ps = tuple(d["prediction_set"])
            verdict_map = {("fake",): "fake", ("real",): "real", ("real", "fake"): "uncertain", (): "out_of_distribution"}
            conf = {
                "fake_probability": raw.fake_prob,
                "verdict": verdict_map.get(ps, "uncertain"),
                "prediction_set": list(ps),
            }
        return {
            "name": raw.model or name,
            "status": "ok",
            "family": family,
            "score": raw.fake_prob,
            "score_type": raw.score_type,
            "threshold": raw.threshold,
            "label": d.get("label") if family == "provenance" else raw.label,
            "model_verdict": d.get("verdict") if family != "provenance" else None,
            "unsure_reason": d.get("unsure_reason"),
            "scoring": d.get("scoring"),
            "provenance": prov,
            "confidence": conf,
        }
    d = raw.get("details") or {}
    return {
        "name": name,
        "status": raw.get("status", "ok"),
        "family": raw.get("family") or _family_of(name, raw.get("score_type", "probability")),
        "score": raw.get("score"),
        "score_type": raw.get("score_type", "probability"),
        "threshold": raw.get("threshold"),
        "label": raw.get("label"),
        "model_verdict": raw.get("verdict") or d.get("verdict"),
        "unsure_reason": raw.get("unsure_reason") or d.get("unsure_reason"),
        "scoring": raw.get("scoring") or d.get("scoring"),
        "provenance": raw.get("provenance"),
        "confidence": raw.get("confidence"),
    }


def _family_of(name: str, score_type: str) -> str:
    if score_type == "provenance":
        return "provenance"
    try:
        from forensix.registry import get_spec

        return get_spec(name).family
    except KeyError:
        return "detector"


def evaluate_policy(
    results: Mapping[str, Prediction | Mapping[str, Any]] | Sequence[Prediction],
    policy: str | Policy = "default",
) -> dict[str, Any]:
    """Evaluate heterogeneous model & provenance outputs under ``policy``.

    Returns a structured verdict dictionary with ``action``, ``verdict``,
    ``risk_score``, ``confidence``, ``primary_tier``, ``reasons``, ``conflicts``,
    and ``evidence_summary``.
    """
    pol = get_policy(policy)
    if isinstance(results, Mapping):
        entries = [_normalize_entry(k, v) for k, v in results.items()]
    else:
        entries = [_normalize_entry(p.model, p) for p in results]

    ok = [e for e in entries if e["status"] == "ok"]
    prov_entries = [e for e in ok if e["family"] == "provenance"]
    id_entries = [e for e in ok if e["family"] == "identity"]
    phys_entries = [e for e in ok if e["family"] == "physics"]
    det_entries = [e for e in ok if e["family"] not in {"provenance", "identity", "physics"}]

    reasons: list[str] = []
    conflicts: list[str] = []

    # -- Tier 1: Cryptographic & deterministic provenance ------------------------------------
    prov_tampered = []
    prov_ai = []
    prov_watermark = []
    prov_verified_capture = []
    prov_edited = []

    for e in prov_entries:
        pv = (e.get("provenance") or {}).get("verdict") or ""
        summary = (e.get("provenance") or {}).get("summary") or f"{e['name']}: {pv}"
        if pv == "tampered":
            prov_tampered.append((e["name"], summary))
        elif pv == "ai_generated":
            prov_ai.append((e["name"], summary))
        elif pv in ("watermark_found", "partial_watermark"):
            prov_watermark.append((e["name"], summary))
        elif pv == "verified_capture":
            prov_verified_capture.append((e["name"], summary))
        elif pv in ("edited", "ai_enhanced", "invalid_credentials"):
            prov_edited.append((e["name"], summary))

    # -- Tier 2: Statistical & calibrated detectors + identity -------------------------------
    det_scores: list[float] = []
    det_conformal_verdicts: list[tuple[str, str, float]] = []
    det_flagged: list[tuple[str, float]] = []
    det_uncertain: list[tuple[str, str]] = []

    for e in det_entries:
        conf = e.get("confidence")
        score = e.get("score")
        if conf is not None:
            v = conf.get("verdict", "uncertain")
            p = float(conf.get("fake_probability", score or 0.5))
            det_scores.append(p)
            det_conformal_verdicts.append((e["name"], v, p))
            if v == "fake":
                det_flagged.append((e["name"], p))
            elif v in ("uncertain", "out_of_distribution"):
                det_uncertain.append((e["name"], v))
        elif isinstance(score, (int, float)) and e.get("score_type") == "probability":
            s = float(score)
            det_scores.append(s)
            thr = e.get("threshold")
            if thr is not None and s >= float(thr) and s >= pol.fake_threshold:
                det_flagged.append((e["name"], s))
            elif pol.uncertain_low <= s < pol.fake_threshold:
                det_uncertain.append((e["name"], "borderline"))

    id_mismatches: list[tuple[str, float]] = []
    id_matches: list[tuple[str, float]] = []
    id_uncertain: list[tuple[str, str]] = []
    for e in id_entries:
        s = e.get("score")
        mv = e.get("model_verdict")
        if mv == "unsure":
            id_uncertain.append((e["name"], e.get("unsure_reason") or "borderline identity score"))
        elif isinstance(s, (int, float)):
            if mv == "fake" or (mv is None and e.get("label") == "fake"):
                id_mismatches.append((e["name"], float(s)))
            elif mv == "real" or (mv is None and e.get("label") == "real"):
                id_matches.append((e["name"], float(s)))

    # -- Tier 3: Physics corroboration -------------------------------------------------------
    phys_flagged: list[tuple[str, float]] = []
    phys_uncertain: list[tuple[str, str]] = []
    phys_borderline: list[tuple[str, float, str]] = []
    for e in phys_entries:
        mv = e.get("model_verdict")
        s = e.get("score")
        score_f = float(s) if isinstance(s, (int, float)) else 0.0
        if mv == "fake" or (mv is None and e.get("label") == "fake"):
            phys_flagged.append((e["name"], score_f or 1.0))
        elif mv == "unsure":
            reason = e.get("unsure_reason") or "physics detector uncertain"
            phys_uncertain.append((e["name"], reason))
            is_ref = e.get("scoring") == "reference"
            if (is_ref and score_f >= 0.85) or (not is_ref and score_f >= 0.5):
                phys_borderline.append((e["name"], score_f, reason))

    # Aggregate statistical risk score
    all_risk_scores = list(det_scores) + [s for _, s in id_mismatches]
    if all_risk_scores:
        if pol.aggregation == "mean":
            stat_risk = sum(all_risk_scores) / len(all_risk_scores)
        else:
            stat_risk = max(all_risk_scores)
    else:
        stat_risk = None

    # Disagreement across statistical detectors
    if len(det_scores) >= 2 and (max(det_scores) - min(det_scores)) >= 0.5:
        conflicts.append(
            f"Statistical detectors disagree strongly (range {min(det_scores):.2f}–{max(det_scores):.2f})"
        )

    evidence_summary = {
        "models_evaluated": len(ok),
        "provenance": {
            "tampered": [n for n, _ in prov_tampered],
            "ai_generated": [n for n, _ in prov_ai],
            "watermarked": [n for n, _ in prov_watermark],
            "verified_capture": [n for n, _ in prov_verified_capture],
            "edited_or_enhanced": [n for n, _ in prov_edited],
        },
        "detectors": {
            "count": len(det_entries),
            "flagged": [n for n, _ in det_flagged],
            "uncertain": [n for n, _ in det_uncertain],
            "statistical_risk": round(stat_risk, 4) if stat_risk is not None else None,
        },
        "identity": {
            "mismatches": [n for n, _ in id_mismatches],
            "matches": [n for n, _ in id_matches],
            "uncertain": [n for n, _ in id_uncertain],
        },
        "physics": {
            "anomalies": [n for n, _ in phys_flagged],
            "uncertain": [n for n, _ in phys_uncertain],
        },
    }

    def _result(action: str, verdict: str, risk_score: float | None, confidence_level: str,
                primary_tier: str) -> dict[str, Any]:
        return {
            "policy": pol.name,
            "action": action,
            "verdict": verdict,
            "risk_score": round(float(risk_score), 4) if risk_score is not None else None,
            "confidence": confidence_level,
            "primary_tier": primary_tier,
            "reasons": reasons,
            "conflicts": conflicts,
            "evidence_summary": evidence_summary,
        }

    # --- Decision Resolution (Tier 1 -> Tier 2 -> Tier 3) ----------------------------------

    # 1a. C2PA tampering is the strongest signal
    if prov_tampered:
        for _, msg in prov_tampered:
            reasons.append(msg)
        return _result(pol.action_on_tampered, "fake", 1.0, "high", "provenance")

    # 1b. Invisible generator watermark or signed AI declaration
    if prov_watermark or prov_ai:
        for _, msg in prov_watermark + prov_ai:
            reasons.append(msg)
        # Watermark or metadata AI vs signed C2PA AI declaration
        c2pa_declared = any(n == "c2pa" for n, _ in prov_ai) and not prov_watermark
        action = pol.action_on_declared_ai if c2pa_declared else pol.action_on_fake
        return _result(action, "fake", 1.0, "high", "provenance")

    # 1c. Trusted C2PA capture — check for conflict against strong detector/identity flags
    if prov_verified_capture:
        for _, msg in prov_verified_capture:
            reasons.append(msg)
        if id_mismatches and pol.require_identity:
            conflicts.append("Verified camera capture conflicts with identity mismatch")
            reasons.append(f"Identity mismatch on {', '.join(n for n, _ in id_mismatches)}")
            return _result("escalate_human", "conflict", stat_risk or 0.5, "low", "provenance")
        if stat_risk is not None and stat_risk >= pol.conflict_threshold:
            conflicts.append(
                f"Verified C2PA capture conflicts with high detector score ({stat_risk:.2f} >= {pol.conflict_threshold:.2f})"
            )
            return _result("escalate_human", "conflict", stat_risk, "low", "provenance")
        return _result("allow", "real", min(stat_risk, 0.1) if stat_risk is not None else 0.0, "high", "provenance")

    # 2a. Identity mismatch when policy requires identity
    if id_mismatches and pol.require_identity:
        for n, s in id_mismatches:
            reasons.append(f"Identity verification failed on {n} (score {s:.2f})")
        return _result(pol.action_on_fake, "fake", max(s for _, s in id_mismatches), "high", "identity")

    # 2b. High-confidence statistical/calibrated fake
    if det_flagged and (stat_risk is None or stat_risk >= pol.fake_threshold):
        for n, s in det_flagged:
            reasons.append(f"{n} flagged media as fake (score {s:.2f})")
        if id_mismatches:
            reasons.append(f"Corroborated by identity mismatch ({', '.join(n for n, _ in id_mismatches)})")
        if phys_flagged:
            reasons.append(f"Corroborated by physics anomaly ({', '.join(n for n, _ in phys_flagged)})")
        conf = "high" if not conflicts else "medium"
        return _result(pol.action_on_fake, "fake", stat_risk, conf, "detector")

    # 2c. Identity mismatch (non-strict policy)
    if id_mismatches:
        for n, s in id_mismatches:
            reasons.append(f"Identity mismatch on {n} (score {s:.2f})")
        return _result(pol.action_on_uncertain, "uncertain", max(s for _, s in id_mismatches), "medium", "identity")

    # 2d. Uncertain / out-of-distribution / conflicting detectors or unsure identity
    if det_uncertain or id_uncertain or conflicts or (stat_risk is not None and stat_risk >= pol.uncertain_low):
        for n, reason in det_uncertain:
            reasons.append(f"{n} returned {reason}")
        for n, reason in id_uncertain:
            reasons.append(f"{n} is unsure: {reason}")
        for c in conflicts:
            reasons.append(c)
        if not reasons and stat_risk is not None:
            reasons.append(f"Borderline risk score ({stat_risk:.2f})")
        tier = "identity" if id_uncertain and not det_uncertain else "detector"
        return _result(pol.action_on_uncertain, "uncertain", stat_risk, "low", tier)

    # 3. Corroborating editing / physics signals when detectors are low
    if prov_edited and pol.escalate_on_edited:
        for _, msg in prov_edited:
            reasons.append(msg)
        return _result("escalate_human", "uncertain", stat_risk or 0.4, "low", "provenance")

    if (phys_flagged or phys_borderline) and pol.escalate_on_physics_anomaly:
        for n, _ in phys_flagged:
            reasons.append(f"Physics anomaly detected by {n}")
        for n, _, msg in phys_borderline:
            reasons.append(f"{n}: {msg}")
        return _result("escalate_human", "uncertain", stat_risk or 0.45, "low", "physics")

    # 4. No applicable scoring evidence at all
    if not det_entries and not id_entries:
        for n, msg in phys_uncertain:
            reasons.append(f"{n}: {msg}")
        if not reasons:
            reasons.append("No decisive provenance or detector evidence available")
        return _result(pol.action_on_uncertain, "uncertain", None, "low", "none")

    # 5. Clean / authentic verdict
    reasons.append("No provenance violations or high-risk detector signals found")
    conf = "high" if det_conformal_verdicts and all(v == "real" for _, v, _ in det_conformal_verdicts) else "medium"
    return _result("allow", "real", stat_risk if stat_risk is not None else 0.0, conf, "detector")
