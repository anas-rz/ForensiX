// Pure-JS local voice-production physics detector (port of forensix/physics/voice.py + reference.py).
// Runs 100% locally via Web Audio API with zero model weights, scored against ForensiX's real
// packaged Covariance-Adjusted Stouffer Z reference (6,328 real voices, zero fake training data).

const SR = 16000;
const HOP_S = 0.01;
const FRAME_S = 0.04;
const MIN_VOICED_S = 1.5;

// Rational approximation to inverse standard normal CDF (Acklam's algorithm, accuracy < 1.15e-9)
function normInv(p) {
  const x = Math.min(1 - 1e-9, Math.max(1e-9, p));
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
  const pLow = 0.02425, pHigh = 1 - pLow;
  if (x < pLow) {
    const q = Math.sqrt(-2 * Math.log(x));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (x <= pHigh) {
    const q = x - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const q = Math.sqrt(-2 * Math.log(1 - x));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

function tailP(x, quantiles, n, strict = false) {
  const m = quantiles.length, floor = 1 / (n + 1);
  let lo = 0, hi = m;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (strict ? quantiles[mid] <= x : quantiles[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  const i = lo;
  if (i === 0) return 1.0;
  if (i === m) return floor;
  const q0 = quantiles[i - 1], q1 = quantiles[i];
  const frac = q1 > q0 ? (x - q0) / (q1 - q0) : (strict ? 0 : 1);
  return Math.max(1 - ((i - 1) + frac) / (m - 1), floor);
}

function yinF0(wave, sr = SR) {
  const hop = Math.round(HOP_S * sr);
  const frameLen = Math.round(FRAME_S * sr);
  const minLag = Math.max(2, Math.floor(sr / 450));
  const maxLag = Math.min(Math.floor(frameLen / 2), Math.floor(sr / 65));
  const nFrames = Math.max(0, Math.floor((wave.length - frameLen) / hop) + 1);
  const f0 = new Float32Array(nFrames).fill(NaN);
  const aper = new Float32Array(nFrames).fill(1);

  // Global energy gate (-35 dB below peak frame)
  const rms = new Float32Array(nFrames);
  let peakRms = 1e-9;
  for (let t = 0; t < nFrames; t++) {
    const start = t * hop;
    let e = 0;
    for (let i = 0; i < frameLen; i++) { const v = wave[start + i]; e += v * v; }
    rms[t] = Math.sqrt(e / frameLen);
    if (rms[t] > peakRms) peakRms = rms[t];
  }
  const gate = peakRms * 0.03;
  const diff = new Float32Array(maxLag + 1);

  for (let t = 0; t < nFrames; t++) {
    if (rms[t] < gate) continue;
    const start = t * hop;
    let runSum = 0;
    let bestLag = -1, bestVal = 1.0;
    for (let tau = 1; tau <= maxLag; tau++) {
      let d = 0;
      const limit = frameLen - maxLag;
      for (let i = 0; i < limit; i++) {
        const delta = wave[start + i] - wave[start + i + tau];
        d += delta * delta;
      }
      runSum += d;
      const cmnd = runSum > 1e-12 ? (d * tau) / runSum : 1.0;
      diff[tau] = cmnd;
      if (tau >= minLag && cmnd < bestVal) {
        bestVal = cmnd;
        bestLag = tau;
      }
    }
    if (bestLag > minLag && bestLag < maxLag && bestVal < 0.25) {
      // Parabolic interpolation around bestLag
      const y0 = diff[bestLag - 1], y1 = diff[bestLag], y2 = diff[bestLag + 1];
      const denom = y0 - 2 * y1 + y2;
      const shift = Math.abs(denom) > 1e-12 ? 0.5 * (y0 - y2) / denom : 0;
      const refined = bestLag + Math.max(-0.5, Math.min(0.5, shift));
      f0[t] = sr / refined;
      aper[t] = bestVal;
    }
  }
  return { f0, aper };
}

function estimateJitterPercent(f0) {
  const periods = [];
  for (let i = 0; i < f0.length; i++) {
    if (Number.isFinite(f0[i]) && f0[i] > 50) periods.push(1 / f0[i]);
  }
  if (periods.length < 10) return NaN;
  let diffSum = 0, pSum = 0, count = 0;
  for (let i = 1; i < periods.length; i++) {
    const ratio = periods[i] / periods[i - 1];
    if (ratio > 0.7 && ratio < 1.4) {
      diffSum += Math.abs(periods[i] - periods[i - 1]);
      pSum += periods[i];
      count++;
    }
  }
  return count >= 5 ? (100 * (diffSum / count)) / (pSum / count) : NaN;
}

function estimateHnrDb(wave, f0, sr = SR) {
  const hop = Math.round(HOP_S * sr);
  const frameLen = Math.round(FRAME_S * sr);
  const vals = [];
  for (let t = 0; t < f0.length; t++) {
    if (!Number.isFinite(f0[t])) continue;
    const lag = Math.round(sr / f0[t]);
    const start = t * hop;
    if (lag < 2 || start + frameLen > wave.length) continue;
    let r0 = 0, rl = 0;
    const n = frameLen - lag;
    for (let i = 0; i < n; i++) {
      const a = wave[start + i], b = wave[start + i + lag];
      r0 += a * a + b * b;
      rl += a * b;
    }
    const r = Math.min(0.9999, Math.max(0.01, (2 * rl) / (r0 + 1e-12)));
    vals.push(10 * Math.log10(r / (1 - r)));
  }
  if (!vals.length) return NaN;
  vals.sort((a, b) => a - b);
  return vals[vals.length >> 1];
}

function longestPauseFreeS(wave, sr = SR) {
  const hop = Math.round(0.02 * sr);
  const n = Math.floor(wave.length / hop);
  if (n < 5) return NaN;
  const db = new Float32Array(n);
  let maxDb = -120;
  for (let i = 0; i < n; i++) {
    let e = 0;
    const s = i * hop;
    for (let j = 0; j < hop; j++) e += wave[s + j] * wave[s + j];
    db[i] = 10 * Math.log10(e / hop + 1e-12);
    if (db[i] > maxDb) maxDb = db[i];
  }
  const thresh = maxDb - 28;
  const minPauseFrames = Math.round(0.20 / 0.02);
  let best = 0, run = 0, pause = 0;
  for (let i = 0; i < n; i++) {
    if (db[i] >= thresh) {
      run += pause + 1;
      pause = 0;
      if (run > best) best = run;
    } else {
      pause++;
      if (pause >= minPauseFrames) run = 0;
    }
  }
  return best * 0.02;
}

export function analyzeVoicePhysics(wave16k, refTable) {
  const { f0 } = yinF0(wave16k, SR);
  let voicedCount = 0;
  for (let i = 0; i < f0.length; i++) if (Number.isFinite(f0[i])) voicedCount++;
  const voicedS = voicedCount * HOP_S;
  if (voicedS < MIN_VOICED_S) {
    return {
      status: "insufficient",
      verdict: "unsure",
      score: 0,
      unsureReason: `Only ${voicedS.toFixed(1)}s of voiced speech detected (need >= ${MIN_VOICED_S}s for voice physics).`,
      measured: {},
    };
  }

  const measured = {
    jitter_percent: estimateJitterPercent(f0),
    hnr_db: estimateHnrDb(wave16k, f0, SR),
    longest_pause_free_s: longestPauseFreeS(wave16k, SR),
  };

  const entry = refTable?.detectors?.["phys-voice"];
  if (!entry) {
    return {
      status: "ok",
      verdict: "unsure",
      score: 0,
      unsureReason: "Physics reference table unavailable; cannot calibrate voice measurements.",
      measured,
    };
  }

  const ps = {}, zs = {};
  for (const [k, v] of Object.entries(measured)) {
    const c = entry.constraints[k];
    if (!c || !Number.isFinite(v)) continue;
    const xv = c.sign * v;
    const pGe = tailP(xv, c.quantiles, c.n, false);
    const pGt = tailP(xv, c.quantiles, c.n, true);
    const floor = 1 / (c.n + 1);
    const pMid = Math.max(floor, Math.min(1 - floor, 0.5 * (pGe + pGt)));
    ps[k] = pGe;
    if (!c.guardrail) zs[k] = normInv(1 - pMid);
  }

  const active = Object.keys(zs);
  if (!active.length) {
    return { status: "insufficient", verdict: "unsure", score: 0, unsureReason: "Could not measure continuous voice laws.", measured };
  }

  let rSum = active.length;
  if (entry.corr && entry.corr_keys) {
    const idx = active.map((k) => entry.corr_keys.indexOf(k));
    if (idx.every((i) => i >= 0)) {
      rSum = 0;
      for (const a of idx) for (const b of idx) rSum += entry.corr[a][b];
    }
  }
  const zStouffer = active.reduce((s, k) => s + zs[k], 0) / Math.sqrt(Math.max(rSum, 1e-6));
  const minP = Math.min(...Object.values(ps));
  const pBonf = Math.min(1 - 1e-9, Math.max(1e-9, Object.keys(ps).length * minP));
  const zBonf = normInv(1 - pBonf);
  const stat = pBonf <= 0.01 ? Math.max(zStouffer, zBonf) : zStouffer;

  const cal = entry.calibration;
  const score = Number((1 - tailP(stat, cal.quantiles, cal.n, false)).toFixed(4));

  let verdict = "real";
  let unsureReason = null;
  if (score >= 0.99) {
    verdict = "fake";
  } else if (score >= 0.85) {
    verdict = "unsure";
    unsureReason = `Borderline voice physics anomaly (more unusual than ${(score * 100).toFixed(0)}% of real reference voices, below the 99% alert floor).`;
  }

  return {
    status: "ok",
    scoring: "reference",
    score,
    verdict,
    unsureReason,
    voicedSeconds: Number(voicedS.toFixed(2)),
    measured: {
      jitter_percent: Number.isFinite(measured.jitter_percent) ? Number(measured.jitter_percent.toFixed(2)) : null,
      hnr_db: Number.isFinite(measured.hnr_db) ? Number(measured.hnr_db.toFixed(2)) : null,
      longest_pause_free_s: Number.isFinite(measured.longest_pause_free_s) ? Number(measured.longest_pause_free_s.toFixed(2)) : null,
    },
  };
}
