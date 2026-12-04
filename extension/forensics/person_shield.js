// 100% local per-person identity shield for ForensiX Shield extension.
// Loads *.forensix.json files trained in ForensiX Browser Studio or Python (forensix.identity.anomaly)
// and verifies faces (YuNet + SFace), voices (ECAPA-TDNN), or joint audiovisual clips on ANY website
// completely on-device with honest 3-state (real / unsure / fake) verdicts.

export const FORMAT = "forensix-person-anomaly/1";
export const ENCODERS = { face: "sface-2021dec", voice: "ecapa-voxceleb-0f99f2d" };
export const THRESHOLDS = { face: 0.363, voice: 0.25 };
export const UNSURE_MARGIN = { face: 0.08, voice: 0.15 };

const SR = 16000;
const NFFT = 400, HOP = 160, NMELS = 80;
const TEMPLATE = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

// ------------------------------------------------------------------ IndexedDB storage for shields
const DB_NAME = "forensix-shield-people";
const STORE = "shields";

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export function validateShieldJson(d) {
  if (!d || d.format !== FORMAT) {
    throw new Error(`Not a valid ${FORMAT} personal shield file.`);
  }
  if (!["face", "voice", "audiovisual"].includes(d.kind)) {
    throw new Error(`Unsupported shield kind: ${d.kind}`);
  }
  if (d.kind === "audiovisual") {
    if (!d.submodels || (!d.submodels.face && !d.submodels.voice)) {
      throw new Error("Audiovisual shield is missing face/voice submodels.");
    }
    for (const sub of Object.values(d.submodels)) validateShieldJson(sub);
    return d;
  }
  if (d.encoder !== ENCODERS[d.kind]) {
    throw new Error(`Encoder mismatch: file uses ${d.encoder}, expected ${ENCODERS[d.kind]}.`);
  }
  if (!Array.isArray(d.centroid) || d.centroid.length < 32) {
    throw new Error("Shield centroid is missing or malformed.");
  }
  return d;
}

export async function saveShield(jsonObj) {
  validateShieldJson(jsonObj);
  const id = `${jsonObj.person}::${jsonObj.kind}`;
  const record = { id, person: jsonObj.person, kind: jsonObj.kind, created: jsonObj.created || "", data: jsonObj };
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(record);
    tx.oncomplete = () => resolve(record);
    tx.onerror = () => reject(tx.error);
  });
}

export async function listShields() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

export async function deleteShield(id) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

// ------------------------------------------------------------------ math helpers
function unit(v) {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1e-12;
  return Float32Array.from(v, (x) => x / n);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function personPercentile(sim, quantiles) {
  if (!Array.isArray(quantiles) || quantiles.length < 2) return 0.5;
  if (sim <= quantiles[0]) return 0;
  if (sim >= quantiles[quantiles.length - 1]) return 1;
  for (let i = 1; i < quantiles.length; i++) {
    if (sim <= quantiles[i]) {
      const f = quantiles[i] === quantiles[i - 1] ? 0 : (sim - quantiles[i - 1]) / (quantiles[i] - quantiles[i - 1]);
      return (i - 1 + f) / (quantiles.length - 1);
    }
  }
  return 1;
}

export function scoreSingleShield(model, embeddings) {
  const centroid = unit(model.centroid);
  const protos = Array.isArray(model.prototypes) && model.prototypes.length > 1
    ? model.prototypes.map((p) => unit(p))
    : null;
  const thr = model.threshold_similarity ?? THRESHOLDS[model.kind];
  const qs = model.calibration?.oof_similarity_quantiles || [];
  const oofP05 = qs.length > 1 ? qs[1] : thr;
  const margin = UNSURE_MARGIN[model.kind] ?? 0.1;
  const unsureUpper = Number(Math.max(thr + margin, Math.min(oofP05, thr + 0.25)).toFixed(4));

  const sims = embeddings.map((e) => {
    const u = unit(e);
    const cSim = dot(u, centroid);
    if (!protos) return cSim;
    let pSim = -Infinity;
    for (const p of protos) { const s = dot(u, p); if (s > pSim) pSim = s; }
    return 0.65 * pSim + 0.35 * cSim;
  });

  const sim = median(sims);
  const pct = personPercentile(sim, qs);
  const fracBelow = sims.filter((x) => x < thr).length / sims.length;

  let adapterProb = null;
  if (model.adapter && Array.isArray(model.adapter.w)) {
    const w = model.adapter.w, b = Number(model.adapter.b || 0);
    const probs = embeddings.map((e) => {
      const u = unit(e);
      let z = b;
      for (let i = 0; i < w.length; i++) z += w[i] * u[i];
      return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    });
    adapterProb = median(probs);
  }

  let verdict = "real";
  let unsureReason = null;
  if (sim < thr) {
    verdict = "fake";
  } else if (adapterProb !== null && adapterProb >= 0.75) {
    verdict = "fake";
  } else if (sim < unsureUpper) {
    verdict = "unsure";
    unsureReason = `Similarity ${sim.toFixed(3)} to ${model.person} is in the uncertain band [${thr.toFixed(3)}, ${unsureUpper.toFixed(3)}] (percentile ${(pct * 100).toFixed(0)}%).`;
  } else if (sims.length >= 4 && fracBelow >= 0.25) {
    verdict = "unsure";
    unsureReason = `${(fracBelow * 100).toFixed(0)}% of frames/segments fell below ${model.person}'s identity threshold (possible partial manipulation).`;
  } else if (sims.length < 2 && sim < thr + 0.15) {
    verdict = "unsure";
    unsureReason = `Only 1 sample found near ${model.person}'s threshold — test a longer clip or more frames for certainty.`;
  } else if (adapterProb !== null && adapterProb >= 0.35) {
    verdict = "unsure";
    unsureReason = `Contrastive adapter for ${model.person} is borderline (${(adapterProb * 100).toFixed(0)}%).`;
  }

  return {
    person: model.person,
    kind: model.kind,
    similarity: Number(sim.toFixed(4)),
    threshold: thr,
    personPercentile: Number(pct.toFixed(3)),
    samples: sims.length,
    verdict,
    unsureReason,
    adapterFakeProb: adapterProb !== null ? Number(adapterProb.toFixed(4)) : null,
  };
}

// ------------------------------------------------------------------ face embedding (YuNet + SFace)
function nms(faces, thr) {
  const sorted = [...faces].sort((a, b) => b.score - a.score);
  const keep = [];
  const iou = (p, q) => {
    const x1 = Math.max(p[0], q[0]), y1 = Math.max(p[1], q[1]);
    const x2 = Math.min(p[0] + p[2], q[0] + q[2]), y2 = Math.min(p[1] + p[3], q[1] + q[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return inter / (p[2] * p[3] + q[2] * q[3] - inter + 1e-9);
  };
  for (const f of sorted) if (keep.every((k) => iou(k.box, f.box) <= thr)) keep.push(f);
  return keep;
}

function similarityTransform(src, dst) {
  const n = src.length, ms = [0, 0], md = [0, 0];
  for (let i = 0; i < n; i++) { ms[0] += src[i][0] / n; ms[1] += src[i][1] / n; md[0] += dst[i][0] / n; md[1] += dst[i][1] / n; }
  let sxx = 0, sxy = 0, vs = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i][0] - ms[0], y = src[i][1] - ms[1], u = dst[i][0] - md[0], v = dst[i][1] - md[1];
    sxx += x * u + y * v; sxy += x * v - y * u; vs += x * x + y * y;
  }
  const a = sxx / (vs || 1e-12), b = sxy / (vs || 1e-12);
  return [a, b, md[0] - (a * ms[0] - b * ms[1]), md[1] - (b * ms[0] + a * ms[1])];
}

async function embedFacesOnSources(engine, sources, referenceCentroid) {
  const detSess = await engine.getSession("yunet").catch(() => null);
  const recSess = await engine.getSession("sface").catch(() => null);
  if (!detSess || !recSess) {
    return { status: "missing_models", reason: "Export or load yunet.onnx and sface.onnx to run face identity shields locally." };
  }
  const ort = globalThis.ort;
  const ref = referenceCentroid ? unit(referenceCentroid) : null;
  const embeddings = [];

  for (const src of sources) {
    const sw = src.naturalWidth || src.videoWidth || src.width;
    const sh = src.naturalHeight || src.videoHeight || src.height;
    const S = 640, scale = Math.min(S / sw, S / sh);
    const c = document.createElement("canvas");
    c.width = S; c.height = S;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#000"; g.fillRect(0, 0, S, S);
    g.drawImage(src, 0, 0, Math.max(1, Math.round(sw * scale)), Math.max(1, Math.round(sh * scale)));
    const px = g.getImageData(0, 0, S, S).data;
    const inp = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) {
      inp[i] = px[4 * i + 2];
      inp[S * S + i] = px[4 * i + 1];
      inp[2 * S * S + i] = px[4 * i];
    }
    const out = await detSess.run({ input: new ort.Tensor("float32", inp, [1, 3, S, S]) });
    const faces = [];
    for (const stride of [8, 16, 32]) {
      const cols = S / stride;
      const cls = out[`cls_${stride}`].data, obj = out[`obj_${stride}`].data;
      const bb = out[`bbox_${stride}`].data, kp = out[`kps_${stride}`].data;
      for (let i = 0; i < cols * cols; i++) {
        const r = Math.floor(i / cols), cc = i % cols;
        const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (score < 0.75) continue;
        const cx = (cc + bb[4 * i]) * stride, cy = (r + bb[4 * i + 1]) * stride;
        const w = Math.exp(bb[4 * i + 2]) * stride, h = Math.exp(bb[4 * i + 3]) * stride;
        const kps = [0, 1, 2, 3, 4].map((n) => [
          ((kp[10 * i + 2 * n] + cc) * stride) / scale,
          ((kp[10 * i + 2 * n + 1] + r) * stride) / scale,
        ]);
        faces.push({ box: [(cx - w / 2) / scale, (cy - h / 2) / scale, w / scale, h / scale], kps, score });
      }
    }
    const kept = nms(faces, 0.3).sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3]);
    if (!kept.length) continue;

    // Align and embed; in multi-person frames pick the face closest to the target person
    const candidates = kept.slice(0, ref ? 5 : 1);
    let bestEmb = null, bestSim = -Infinity;
    for (const face of candidates) {
      const [a, b, tx, ty] = similarityTransform(face.kps, TEMPLATE);
      const ac = document.createElement("canvas");
      ac.width = 112; ac.height = 112;
      const ag = ac.getContext("2d", { willReadFrequently: true });
      ag.imageSmoothingEnabled = true;
      ag.setTransform(a, b, -b, a, tx, ty);
      ag.drawImage(src, 0, 0);
      const d = ag.getImageData(0, 0, 112, 112).data;
      const n = 112 * 112;
      const x = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) { x[i] = d[4 * i]; x[n + i] = d[4 * i + 1]; x[2 * n + i] = d[4 * i + 2]; }
      const rOut = await recSess.run({ data: new ort.Tensor("float32", x, [1, 3, 112, 112]) });
      const emb = unit(Float32Array.from(rOut.fc1.data));
      const sim = ref ? dot(emb, ref) : 1;
      if (sim > bestSim) { bestSim = sim; bestEmb = emb; }
    }
    if (bestEmb) embeddings.push(bestEmb);
  }
  return { status: "ok", embeddings };
}

// ------------------------------------------------------------------ voice embedding (ECAPA-TDNN)
let FB = null, DFT = null, HAMMING = null;
function initFbank() {
  if (FB) return;
  const nb = NFFT / 2 + 1;
  const toMel = (hz) => 2595 * Math.log10(1 + hz / 700);
  const m0 = toMel(0), m1 = toMel(SR / 2);
  const hz = Array.from({ length: NMELS + 2 }, (_, i) => 700 * (10 ** ((m0 + ((m1 - m0) * i) / (NMELS + 1)) / 2595) - 1));
  FB = Array.from({ length: NMELS }, (_, m) => {
    const fc = hz[m + 1], band = hz[m + 1] - hz[m], row = new Float64Array(nb);
    for (let k = 0; k < nb; k++) {
      const f = ((SR / 2) * k) / (nb - 1);
      const slope = (f - fc) / band;
      row[k] = Math.max(0, Math.min(slope + 1, 1 - slope));
    }
    return row;
  });
  HAMMING = Float64Array.from({ length: NFFT }, (_, i) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / NFFT));
  DFT = { cos: new Float64Array(nb * NFFT), sin: new Float64Array(nb * NFFT) };
  for (let k = 0; k < nb; k++) {
    for (let n = 0; n < NFFT; n++) {
      DFT.cos[k * NFFT + n] = Math.cos((2 * Math.PI * k * n) / NFFT);
      DFT.sin[k * NFFT + n] = Math.sin((2 * Math.PI * k * n) / NFFT);
    }
  }
}

function fbank(wave) {
  initFbank();
  const pad = NFFT / 2, x = new Float64Array(wave.length + 2 * pad);
  x.set(wave, pad);
  const T = Math.floor(wave.length / HOP) + 1, nb = NFFT / 2 + 1;
  const out = new Float32Array(T * NMELS), fr = new Float64Array(NFFT), pw = new Float64Array(nb);
  let mx = -Infinity;
  for (let t = 0; t < T; t++) {
    for (let n = 0; n < NFFT; n++) fr[n] = x[t * HOP + n] * HAMMING[n];
    for (let k = 0; k < nb; k++) {
      let re = 0, im = 0;
      const o = k * NFFT;
      for (let n = 0; n < NFFT; n++) { re += fr[n] * DFT.cos[o + n]; im -= fr[n] * DFT.sin[o + n]; }
      pw[k] = re * re + im * im;
    }
    for (let m = 0; m < NMELS; m++) {
      let s = 0;
      const row = FB[m];
      for (let k = 0; k < nb; k++) s += row[k] * pw[k];
      const db = 10 * Math.log10(Math.max(s, 1e-10));
      out[t * NMELS + m] = db;
      if (db > mx) mx = db;
    }
  }
  const floor = mx - 80, mean = new Float64Array(NMELS);
  for (let i = 0; i < out.length; i++) { if (out[i] < floor) out[i] = floor; mean[i % NMELS] += out[i] / T; }
  for (let i = 0; i < out.length; i++) out[i] -= mean[i % NMELS];
  return { data: out, frames: T };
}

function voiceSegments(wave) {
  if (wave.length <= 6 * SR) return [wave];
  const seg = 3 * SR, hop = Math.round(1.5 * SR), list = [];
  for (let s = 0; s + seg <= wave.length && list.length < 8; s += hop) {
    let e = 0;
    for (let i = s; i < s + seg; i++) e += wave[i] * wave[i];
    list.push({ wave: wave.subarray(s, s + seg), level: 10 * Math.log10(e / seg + 1e-12) });
  }
  const top = Math.max(...list.map((x) => x.level));
  return list.filter((x) => x.level > top - 30).map((x) => x.wave);
}

async function embedVoiceWave(engine, wave16k) {
  const sess = await engine.getSession("ecapa").catch(() => null);
  if (!sess) {
    return { status: "missing_models", reason: "Export or load ecapa.onnx to run voice identity shields locally." };
  }
  if (!wave16k || wave16k.length < 0.5 * SR) {
    return { status: "ok", embeddings: [] };
  }
  const segs = voiceSegments(wave16k);
  const embeddings = [];
  for (const seg of segs) {
    const fb = fbank(seg);
    const out = await sess.run({ feats: new globalThis.ort.Tensor("float32", fb.data, [1, fb.frames, NMELS]) });
    embeddings.push(unit(Float32Array.from(out.embedding.data)));
  }
  return { status: "ok", embeddings };
}

// ------------------------------------------------------------------ Unified shield evaluation
export async function evaluatePersonShield(engine, shieldJson, { imageSources = [], wave16k = null }) {
  const kind = shieldJson.kind;
  const person = shieldJson.person;

  if (kind === "face") {
    if (!imageSources.length) {
      return { status: "skipped", person, kind, verdict: "unsure", unsureReason: `Active shield is face-only (${person}), but this item has no visual frames.` };
    }
    const r = await embedFacesOnSources(engine, imageSources, shieldJson.centroid);
    if (r.status !== "ok") return { status: "missing_models", person, kind, verdict: "unsure", unsureReason: r.reason };
    if (!r.embeddings.length) return { status: "no_signal", person, kind, verdict: "unsure", unsureReason: `No face detected to compare against ${person}.` };
    return { status: "ok", ...scoreSingleShield(shieldJson, r.embeddings) };
  }

  if (kind === "voice") {
    if (!wave16k) {
      return { status: "skipped", person, kind, verdict: "unsure", unsureReason: `Active shield is voice-only (${person}), but this item has no audio track.` };
    }
    const r = await embedVoiceWave(engine, wave16k);
    if (r.status !== "ok") return { status: "missing_models", person, kind, verdict: "unsure", unsureReason: r.reason };
    if (!r.embeddings.length) return { status: "no_signal", person, kind, verdict: "unsure", unsureReason: `No usable speech found to compare against ${person}.` };
    return { status: "ok", ...scoreSingleShield(shieldJson, r.embeddings) };
  }

  // Joint audiovisual shield
  const sub = {};
  if (shieldJson.submodels.face && imageSources.length) {
    sub.face = await evaluatePersonShield(engine, shieldJson.submodels.face, { imageSources });
  }
  if (shieldJson.submodels.voice && wave16k) {
    sub.voice = await evaluatePersonShield(engine, shieldJson.submodels.voice, { wave16k });
  }
  const okSubs = Object.entries(sub).filter(([, v]) => v.status === "ok");
  if (!okSubs.length) {
    const why = Object.values(sub).map((v) => v.unsureReason).filter(Boolean).join("; ")
      || `Neither face nor voice could be verified against ${person}.`;
    return { status: "no_signal", person, kind: "audiovisual", verdict: "unsure", unsureReason: why, modalities: sub };
  }
  const verdicts = new Set(okSubs.map(([, v]) => v.verdict));
  const expectedCount = Object.keys(shieldJson.submodels).length;
  let verdict = "real";
  let unsureReason = null;
  if (verdicts.has("fake")) {
    verdict = "fake";
    const failed = okSubs.filter(([, v]) => v.verdict === "fake").map(([k]) => k);
    unsureReason = `Identity mismatch against ${person} on: ${failed.join(", ")}.`;
  } else if (verdicts.has("unsure") || okSubs.length < expectedCount) {
    verdict = "unsure";
    const bits = [];
    for (const [k, v] of Object.entries(sub)) {
      if (v.verdict === "unsure") bits.push(`${k}: ${v.unsureReason}`);
    }
    if (okSubs.length < expectedCount) {
      const missing = Object.keys(shieldJson.submodels).filter((k) => !sub[k] || sub[k].status !== "ok");
      bits.push(`could not verify ${missing.join(", ")}`);
    }
    unsureReason = bits.join("; ");
  }
  return {
    status: "ok",
    person,
    kind: "audiovisual",
    similarity: Number(Math.min(...okSubs.map(([, v]) => v.similarity)).toFixed(4)),
    verdict,
    unsureReason,
    modalities: sub,
  };
}
