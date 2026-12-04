// Local 3-Tier Verdict Engine mirroring forensix/policy.py with strict Zero Chance-Based Verdicts.
//
// Tier 1: Provenance (AI metadata / IPTC trainedAlgorithmicMedia)
// Tier 2: Local ONNX neural detectors (commfor-224, safe, aasist-l)
// Tier 3: Calibrated Stouffer Z voice physics (phys-voice) & pixel splice heatmap (img-localize)
//
// If no decisive Tier 1/2/3 evidence exists (or neural scores fall inside [0.35, 0.65], or
// neural ONNX models aren't loaded yet for an image/video), ALWAYS emit verdict="unsure" with
// a plain-English reason — NEVER guess "real" or "fake".

export function resolveVerdict({ modality, provenance, neural = {}, physics = null, localize = null, identity = null }) {
  const reasons = [];

  // Tier 1: Decisive AI provenance
  if (provenance && provenance.verdict === "ai_generated") {
    reasons.push(provenance.summary);
    return {
      verdict: "fake",
      headline: "AI-Generated (Provenance Verified)",
      confidence: "high",
      tier: "Tier 1 · Provenance",
      riskScore: 1.0,
      reasons,
    };
  }

  // Tier 2a: Enrolled Personal Identity Shield mismatch (catches impersonation even if generic detectors miss)
  if (identity && identity.status === "ok" && identity.verdict === "fake") {
    reasons.push(
      identity.unsureReason
      || `Does NOT match ${identity.person}'s enrolled ${identity.kind} shield (similarity ${identity.similarity.toFixed(3)} < ${identity.threshold}).`
    );
    return {
      verdict: "fake",
      headline: `Identity Mismatch (${identity.person})`,
      confidence: "high",
      tier: "Tier 2 · Personal Shield",
      riskScore: Number((1 - (identity.similarity ?? 0)).toFixed(4)),
      reasons,
    };
  }

  // Tier 2: Local ONNX neural detectors
  const neuralEntries = Object.entries(neural).filter(([, v]) => v && typeof v.fake_prob === "number");
  if (neuralEntries.length > 0) {
    const scores = neuralEntries.map(([, v]) => v.fake_prob);
    const maxScore = Math.max(...scores);
    const minScore = Math.min(...scores);

    // Strong disagreement across local detectors -> honest "unsure"
    if (scores.length >= 2 && (maxScore - minScore) >= 0.45) {
      reasons.push(`Local detectors disagree (${neuralEntries.map(([k, v]) => `${k}: ${(v.fake_prob * 100).toFixed(0)}%`).join(", ")}).`);
      return {
        verdict: "unsure",
        headline: "Unsure — Detectors Disagree",
        confidence: "low",
        tier: "Tier 2 · Neural Conflict",
        riskScore: Number(((maxScore + minScore) / 2).toFixed(4)),
        reasons,
      };
    }

    if (maxScore >= 0.65) {
      for (const [k, v] of neuralEntries) {
        if (v.fake_prob >= 0.65) reasons.push(`${k} flagged synthetic artifacts (${(v.fake_prob * 100).toFixed(1)}% fake probability).`);
      }
      if (physics && physics.verdict === "fake") {
        reasons.push(`Corroborated by calibrated voice physics (Stouffer Z score ${(physics.score * 100).toFixed(1)}%).`);
      }
      if (localize && localize.score >= 0.65) {
        reasons.push(`Corroborated by localized pixel splice anomaly (${(localize.score * 100).toFixed(0)}% hotspot intensity).`);
      }
      return {
        verdict: "fake",
        headline: "Likely AI-Generated / Manipulated",
        confidence: maxScore >= 0.85 ? "high" : "medium",
        tier: "Tier 2 · Local Neural",
        riskScore: Number(maxScore.toFixed(4)),
        reasons,
      };
    }

    if (maxScore >= 0.35) {
      reasons.push(`Borderline neural score (${(maxScore * 100).toFixed(1)}% — inside the [35%, 65%] uncertain band).`);
      if (physics && physics.verdict === "fake") {
        reasons.push(`Voice physics flagged an anomaly (${(physics.score * 100).toFixed(1)}%) — verify manually.`);
      }
      return {
        verdict: "unsure",
        headline: "Unsure — Verify Manually",
        confidence: "low",
        tier: "Tier 2 · Honest Abstention",
        riskScore: Number(maxScore.toFixed(4)),
        reasons,
      };
    }

    // Low neural score: check if personal identity shield or calibrated voice physics is unsure/flagged
    if (identity && identity.verdict === "unsure" && identity.status !== "skipped") {
      reasons.push(identity.unsureReason || `Personal shield for ${identity.person} is uncertain — verify manually.`);
      return {
        verdict: "unsure",
        headline: `Unsure — Verify Identity (${identity.person})`,
        confidence: "low",
        tier: "Tier 2 · Personal Shield",
        riskScore: Number(Math.max(maxScore, 0.45).toFixed(4)),
        reasons,
      };
    }

    // Low neural score: still check if calibrated voice physics disagrees. Only a measurement counts:
    // "insufficient" (too little voiced speech) is missing evidence, not an anomaly.
    if (physics && physics.status === "ok" && (physics.verdict === "fake" || physics.verdict === "unsure")) {
      reasons.push(physics.unsureReason || `Calibrated voice physics flagged an anomaly (${(physics.score * 100).toFixed(1)}%) despite low neural score.`);
      return {
        verdict: "unsure",
        headline: "Unsure — Physics Anomaly Noted",
        confidence: "low",
        tier: "Tier 3 · Physics Corroboration",
        riskScore: Number(Math.max(maxScore, 0.45).toFixed(4)),
        reasons,
      };
    }

    reasons.push(`Local neural detectors found no synthetic artifacts (${neuralEntries.map(([k, v]) => `${k}: ${(v.fake_prob * 100).toFixed(1)}%`).join(", ")}).`);
    if (identity && identity.status === "ok" && identity.verdict === "real") {
      reasons.push(`Matches ${identity.person}'s enrolled ${identity.kind} shield (similarity ${identity.similarity.toFixed(3)}).`);
    }
    if (provenance && provenance.hasC2pa) {
      reasons.push("C2PA Content Credentials container present.");
    }
    return {
      verdict: "real",
      headline: identity?.verdict === "real" ? `Matches ${identity.person} · No Artifacts` : "No Synthetic Artifacts Found",
      confidence: maxScore <= 0.15 ? "high" : "medium",
      tier: "Tier 2 · Local Neural",
      riskScore: Number(maxScore.toFixed(4)),
      reasons,
    };
  }

  // Personal identity shield when no generic neural ONNX model is loaded yet
  if (identity && identity.status === "ok") {
    if (identity.verdict === "unsure") {
      reasons.push(identity.unsureReason);
      return {
        verdict: "unsure",
        headline: `Unsure — Verify Identity (${identity.person})`,
        confidence: "low",
        tier: "Tier 2 · Personal Shield",
        riskScore: Number((1 - (identity.similarity ?? 0.5)).toFixed(4)),
        reasons,
      };
    }
    if (identity.verdict === "real") {
      reasons.push(`Consistent with ${identity.person}'s enrolled ${identity.kind} shield (similarity ${identity.similarity.toFixed(3)}).`);
      return {
        verdict: "real",
        headline: `Consistent with ${identity.person}`,
        confidence: "medium",
        tier: "Tier 2 · Personal Shield",
        riskScore: Number((1 - (identity.similarity ?? 1)).toFixed(4)),
        reasons,
      };
    }
  }

  // Tier 3 (when no neural ONNX model is loaded yet):
  // Calibrated Stouffer Z voice physics CAN flag >= 0.99 or borderline [0.85, 0.99),
  // while uncalibrated heuristics / metadata absence NEVER claim "real" or "fake"!
  if (physics && physics.status === "ok" && physics.scoring === "reference") {
    if (physics.verdict === "fake") {
      reasons.push(`Calibrated voice physics (Stouffer Z) exceeded 99% real-speech floor (score ${(physics.score * 100).toFixed(1)}%).`);
      return {
        verdict: "fake",
        headline: "Voice Physics Violation Detected",
        confidence: "medium",
        tier: "Tier 3 · Calibrated Physics",
        riskScore: physics.score,
        reasons,
      };
    }
    if (physics.verdict === "unsure") {
      reasons.push(physics.unsureReason);
      return {
        verdict: "unsure",
        headline: "Unsure — Borderline Voice Physics",
        confidence: "low",
        tier: "Tier 3 · Honest Abstention",
        riskScore: physics.score,
        reasons,
      };
    }
    reasons.push(`Voice physics within real-speech reference (score ${(physics.score * 100).toFixed(1)}%), but load aasist-l.onnx for full neural speech screening.`);
    return {
      verdict: "unsure",
      headline: "Unsure — Load Neural Model for Certainty",
      confidence: "low",
      tier: "Tier 3 · Partial Check",
      riskScore: physics.score,
      reasons,
    };
  }

  // Image / video with no neural ONNX loaded yet -> strict honest abstention!
  if (localize && localize.score >= 0.65) {
    reasons.push(`Pixel splice localizer found localized residual hotspots (${(localize.score * 100).toFixed(0)}%) — inspect the heatmap overlay and load commfor-224.onnx or safe.onnx to confirm.`);
  } else {
    reasons.push(`No AI metadata found, and no local ${modality} ONNX neural detector is loaded yet — ForensiX refuses to guess without a neural model.`);
  }
  return {
    verdict: "unsure",
    headline: "Unsure — Load Local ONNX Model",
    confidence: "low",
    tier: "Honest Abstention",
    riskScore: localize ? localize.score : null,
    reasons,
  };
}
