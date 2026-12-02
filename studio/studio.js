// ForensiX Studio page controller. All work happens in this tab; see engine.js.
import * as E from "./engine.js";

const $ = (id) => document.getElementById(id);
const state = {
  kind: "face", device: "auto", encoders: {}, encoderDevice: null,
  real: { embeddings: [], groups: [], files: 0, voiceEmbeddings: [], voiceGroups: [], voiceFiles: 0 },
  model: null, tests: [], busy: false,
};

// ------------------------------------------------------------------ small UI helpers
function toast(msg, error = false) {
  const t = document.createElement("div"); t.className = "toast" + (error ? " error" : ""); t.textContent = msg;
  $("toasts").appendChild(t); setTimeout(() => t.remove(), error ? 9000 : 4500);
}
function segmented(id, onChange) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || state.busy) return;
    pressed(id, b.dataset.v); onChange(b.dataset.v);
  });
}
function pressed(id, v) { $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.v === v))); }
function dropZone(zoneId, inputId, folderId, onFiles) {
  const zone = $(zoneId), input = $(inputId);
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { onFiles([...input.files]); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, () => zone.classList.remove("over")));
  zone.addEventListener("drop", async (e) => { e.preventDefault(); onFiles(await filesFromDrop(e.dataTransfer)); });
  $(folderId).addEventListener("click", () => {
    const f = document.createElement("input"); f.type = "file"; f.multiple = true; f.webkitdirectory = true;
    f.onchange = () => onFiles([...f.files]); f.click();
  });
}
async function filesFromDrop(dt) {   // walks dropped folders, keeping each file's relative path
  const out = [], walk = async (entry, path) => {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      Object.defineProperty(f, "relPath", { value: path + f.name }); out.push(f);
    } else if (entry.isDirectory) {
      const r = entry.createReader(); let batch;
      do { batch = await new Promise((res, rej) => r.readEntries(res, rej)); for (const c of batch) await walk(c, path + entry.name + "/"); } while (batch.length);
    }
  };
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!entries.length) return [...dt.files];
  for (const en of entries) await walk(en, "");
  return out;
}
const pathOf = (f) => f.relPath || f.webkitRelativePath || f.name;
function labelOf(f) {
  const parts = pathOf(f).toLowerCase().split(/[/\\]/);
  for (const p of parts.slice(0, -1).reverse()) {
    if (/^(real|genuine|bona.?fide|authentic)$/.test(p)) return "real";
    if (/^(fake|spoof|deepfake|synthetic|generated)$/.test(p)) return "fake";
  }
  const n = parts[parts.length - 1];
  if (/(^|[^a-z])(fake|spoof|deepfake)([^a-z]|$)/.test(n)) return "fake";
  if (/(^|[^a-z])(real|genuine|bonafide)([^a-z]|$)/.test(n)) return "real";
  return null;
}
function usable(files) {
  return files.filter((f) => {
    const k = E.mediaKind(f);
    if (state.kind === "face") return k === "image" || k === "video";
    if (state.kind === "voice") return k === "audio" || k === "video";
    return k === "image" || k === "video" || k === "audio";
  });
}
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(d));
const pct = (v) => (v == null || Number.isNaN(v) ? "–" : `${(100 * v).toFixed(1)}%`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function tiles(el, list) {
  el.innerHTML = list.map(([label, value, note]) => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div>${note ? `<div class="note">${note}</div>` : ""}</div>`).join("");
  el.hidden = false;
}
function readyToTrain() {
  if (state.kind === "audiovisual") return state.real.embeddings.length >= 2 && state.real.voiceEmbeddings.length >= 2;
  return state.real.embeddings.length >= 2;
}
function setBusy(b) {
  state.busy = b;
  $("train").disabled = b || !readyToTrain();
  if ($("record-real")) $("record-real").disabled = b;
  document.querySelectorAll("#kind button, #device button").forEach((x) => { x.disabled = b; });
}

// ------------------------------------------------------------------ encoders
async function getEncoder(kind, statusEl) {
  const device = state.device === "auto" ? await E.bestDevice() : state.device;
  if (state.encoderDevice !== device) { state.encoders = {}; state.encoderDevice = device; }
  if (!state.encoders[kind]) {
    const size = kind === "face" ? "about 39 MB" : "about 83 MB";
    statusEl.textContent = `Downloading the ${kind} models (${size}, once; then cached)…`;
    const progress = (what, p) => { statusEl.textContent = `Downloading the ${what}… ${Math.round(100 * p)}%`; };
    state.encoders[kind] = kind === "face" ? await E.FaceEncoder.create(device, progress) : await E.VoiceEncoder.create(device, progress);
  }
  return state.encoders[kind];
}
async function encoder(statusEl) { return getEncoder(state.kind, statusEl); }
function deviceLabel() { return state.encoderDevice === "webgpu" ? "GPU (WebGPU)" : "CPU (WebAssembly)"; }

function thumb(aligned) {
  const c = document.createElement("canvas"); c.width = 112; c.height = 112; c.getContext("2d").putImageData(aligned, 0, 0); return c;
}

// ------------------------------------------------------------------ step 2: real media & webcam/mic capture
async function recordFromDevice() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("Your browser doesn't expose camera/microphone recording here (requires HTTPS or localhost).", true);
    return;
  }
  const wantVideo = state.kind !== "voice";
  const wantAudio = state.kind !== "face";
  setBusy(true);
  let stream = null;
  try {
    $("real-status").textContent = "Requesting camera / microphone permission…";
    stream = await navigator.mediaDevices.getUserMedia({ video: wantVideo ? { width: 640, height: 480 } : false, audio: wantAudio });
    const mime = wantVideo
      ? (MediaRecorder.isTypeSupported("video/webm;codecs=vp8,opus") ? "video/webm;codecs=vp8,opus" : "video/webm")
      : (MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "audio/webm");
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks = [];
    rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) chunks.push(ev.data); };
    const stopped = new Promise((res) => { rec.onstop = res; });
    rec.start();
    for (let s = 5; s > 0; s--) {
      $("real-status").textContent = `Recording on-device… ${s}s (move head slightly / speak naturally)`;
      await new Promise((r) => setTimeout(r, 1000));
    }
    rec.stop();
    await stopped;
    const ext = wantVideo ? "webm" : "webm";
    const file = new File([new Blob(chunks, { type: mime || (wantVideo ? "video/webm" : "audio/webm") })],
      `recording_${Date.now()}.${ext}`, { type: mime || (wantVideo ? "video/webm" : "audio/webm") });
    setBusy(false);
    await addReal([file]);
  } catch (e) {
    toast(`Recording failed: ${e.message || e}`, true);
    setBusy(false);
  } finally {
    if (stream) stream.getTracks().forEach((t) => t.stop());
  }
}

async function addReal(files) {
  files = usable(files);
  if (!files.length) { toast(state.kind === "face" ? "Add photos or videos." : "Add audio files or videos with sound.", true); return; }
  setBusy(true);
  try {
    const faceEnc = state.kind !== "voice" ? await getEncoder("face", $("real-status")) : null;
    const voiceEnc = state.kind !== "face" ? await getEncoder("voice", $("real-status")) : null;
    let skipped = 0;
    for (const [i, f] of files.entries()) {
      $("real-status").textContent = `Reading ${i + 1}/${files.length}: ${f.name}`;
      const mk = E.mediaKind(f);
      let gotAny = false;
      try {
        if (faceEnc && (mk === "image" || mk === "video")) {
          const r = await faceEnc.embedFile(f);
          if (r.embeddings.length) {
            const g = state.real.files++;
            r.embeddings.forEach((e) => { state.real.embeddings.push(e); state.real.groups.push(g); });
            r.thumbs.slice(0, 8).forEach((t) => { if ($("real-thumbs").childElementCount < 120) $("real-thumbs").appendChild(thumb(t)); });
            gotAny = true;
          }
        }
        if (voiceEnc && (mk === "audio" || mk === "video")) {
          const r = await voiceEnc.embedFile(f);
          if (r.embeddings.length) {
            if (state.kind === "voice") {
              const g = state.real.files++;
              r.embeddings.forEach((e) => { state.real.embeddings.push(e); state.real.groups.push(g); });
            } else {
              const g = state.real.voiceFiles++;
              r.embeddings.forEach((e) => { state.real.voiceEmbeddings.push(e); state.real.voiceGroups.push(g); });
            }
            const d = document.createElement("div"); d.className = "clip"; d.textContent = `${r.seconds.toFixed(1)} s`; d.title = f.name; $("real-thumbs").appendChild(d);
            gotAny = true;
          }
        }
        if (!gotAny) skipped++;
      } catch (e) { skipped++; console.warn(f.name, e); toast(`${f.name}: ${e.message || e}`, true); }
    }
    if (state.kind === "audiovisual") {
      $("real-status").textContent = `${state.real.embeddings.length} face samples + ${state.real.voiceEmbeddings.length} voice segments` + (skipped ? ` · ${skipped} skipped` : "");
    } else {
      const unit = state.kind === "face" ? "face samples" : "speech segments";
      $("real-status").textContent = `${state.real.embeddings.length} ${unit} from ${state.real.files} file${state.real.files === 1 ? "" : "s"}` +
        (skipped ? ` · ${skipped} skipped (no ${state.kind === "face" ? "face" : "usable speech"})` : "");
    }
    $("clear-real").disabled = !(state.real.embeddings.length || state.real.voiceEmbeddings.length);
    $("step-real").classList.toggle("done", readyToTrain());
  } catch (e) { toast(String(e.message || e), true); } finally { setBusy(false); }
}

// ------------------------------------------------------------------ step 3: train
async function train() {
  if (!readyToTrain()) { toast("Add enough real media of the person first (at least 2 samples per modality).", true); return; }
  setBusy(true);
  try {
    const t0 = performance.now();
    const name = $("person").value.trim() || "person";
    const m = state.kind === "audiovisual"
      ? E.PersonModel.fitAudioVisual(name, state.real.embeddings, state.real.groups, state.real.voiceEmbeddings, state.real.voiceGroups)
      : E.PersonModel.fit(state.kind, name, state.real.embeddings, state.real.groups);
    state.model = m;
    const secs = (performance.now() - t0) / 1000;
    $("train-status").textContent = `Done in ${secs < 1 ? "under a second" : secs.toFixed(1) + " s"}.`;
    showModel();
    if (m.nFiles < 3) toast("Tip: real media from at least 3 different files/angles gives a stronger profile.");
    if (state.tests.length) rescoreTests();
  } catch (e) { toast(`Training failed: ${e.message || e}`, true); } finally { setBusy(false); }
}
function showModel() {
  const m = state.model;
  if (m.kind === "audiovisual") {
    const fq = m.submodels.face.calibration.oof_similarity_quantiles;
    const vq = m.submodels.voice.calibration.oof_similarity_quantiles;
    tiles($("train-tiles"), [
      ["Face profile", `${m.submodels.face.nEnroll} samples`, `${m.submodels.face.prototypes?.length || 1} prototypes · OOF ${fmt(fq[1])}–${fmt(fq[19])}`],
      ["Voice profile", `${m.submodels.voice.nEnroll} segments`, `${m.submodels.voice.prototypes?.length || 1} prototypes · OOF ${fmt(vq[1])}–${fmt(vq[19])}`],
      ["Mode", "Audio-Visual", "Checks both face & voice"],
      ["Encoder ran on", state.encoderDevice === "webgpu" ? "GPU" : state.encoderDevice ? "CPU" : "–", state.encoderDevice === "webgpu" ? "WebGPU, on this device" : state.encoderDevice ? "WebAssembly, on this device" : "load media first"],
    ]);
  } else {
    const q = m.calibration.oof_similarity_quantiles;
    const pCount = m.prototypes ? m.prototypes.length : 1;
    tiles($("train-tiles"), [
      ["Samples", m.nEnroll, `${m.nFiles} file${m.nFiles === 1 ? "" : "s"} · ${pCount} prototype${pCount === 1 ? "" : "s"}${m.adapter ? " + adapter" : ""}`],
      ["Their own media", `${fmt(q[1])}–${fmt(q[19])}`, "similarity, 5th–95th percentile (held out)"],
      ["Threshold / Unsure", `${fmt(m.thresholdSimilarity, 3)} / ${fmt(m.unsureUpperSimilarity, 3)}`, "below = fake · band = unsure"],
      ["Encoder ran on", state.encoderDevice === "webgpu" ? "GPU" : state.encoderDevice ? "CPU" : "–", state.encoderDevice === "webgpu" ? "WebGPU, on this device" : state.encoderDevice ? "WebAssembly, on this device" : "load media first"],
    ]);
  }
  $("save").disabled = false; $("step-train").classList.toggle("done", true);
}

function save() {
  const j = state.model.toJSON();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(j)], { type: "application/json" }));
  a.download = `${(j.person || "person").replace(/[^\w.-]+/g, "_")}.${j.kind}.forensix.json`; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function load(file) {
  try {
    const m = E.PersonModel.fromJSON(JSON.parse(await file.text()));
    if (m.kind !== state.kind) { state.kind = m.kind; pressed("kind", m.kind); kindChanged(); }
    state.model = m; $("person").value = m.person || "";
    $("train-status").textContent = `Loaded ${file.name}.`; showModel();
    if (state.tests.length) rescoreTests();
  } catch (e) { toast(`Couldn't load the model: ${e.message || e}`, true); }
}

// ------------------------------------------------------------------ step 4: test
async function addTests(files) {
  if (!state.model) { toast("Train or load a model first.", true); return; }
  files = usable(files);
  if (!files.length) { toast("No files of the right type.", true); return; }
  setBusy(true);
  try {
    const faceEnc = state.kind !== "voice" ? await getEncoder("face", $("test-status")) : null;
    const voiceEnc = state.kind !== "face" ? await getEncoder("voice", $("test-status")) : null;
    const faceRef = state.kind === "audiovisual" ? state.model.submodels.face.centroid : (state.kind === "face" ? state.model.centroid : null);
    for (const [i, f] of files.entries()) {
      $("test-status").textContent = `Scoring ${i + 1}/${files.length}: ${f.name}`;
      try {
        if (state.kind === "audiovisual") {
          const mk = E.mediaKind(f);
          const rf = (mk === "image" || mk === "video") ? await faceEnc.embedFile(f, faceRef) : { embeddings: [], n: 0 };
          let rv = { embeddings: [], seconds: 0 };
          if (mk === "audio" || mk === "video") { try { rv = await voiceEnc.embedFile(f); } catch (e) { /* muted video */ } }
          const note = `${rf.embeddings.length} face, ${rv.embeddings.length} voice`;
          state.tests.push({ name: pathOf(f), label: labelOf(f), embeddings: rf.embeddings, voiceEmbeddings: rv.embeddings, note });
        } else {
          const enc = state.kind === "face" ? faceEnc : voiceEnc;
          const r = state.kind === "face" ? await enc.embedFile(f, faceRef) : await enc.embedFile(f);
          const note = state.kind === "face" ? (r.embeddings.length ? `${r.embeddings.length}/${r.n} frames with a face` : "no face found")
            : (r.embeddings.length ? `${r.seconds.toFixed(1)} s, ${r.embeddings.length} segment${r.embeddings.length > 1 ? "s" : ""}` : "no usable speech");
          state.tests.push({ name: pathOf(f), label: labelOf(f), embeddings: r.embeddings, note });
        }
      } catch (e) { state.tests.push({ name: pathOf(f), label: labelOf(f), embeddings: [], voiceEmbeddings: [], note: `couldn't read: ${e.message || e}` }); }
    }
    rescoreTests();
    $("test-status").textContent = `${state.tests.length} files scored on ${deviceLabel()}.`;
    $("clear-test").disabled = false;
  } finally { setBusy(false); }
}

function rescoreTests() {
  for (const t of state.tests) {
    const s = state.kind === "audiovisual"
      ? state.model.scoreAudioVisual(t.embeddings, t.voiceEmbeddings)
      : (t.embeddings.length ? state.model.score(t.embeddings) : null);
    t.sim = s ? s.similarity : null;
    t.pp = s ? s.personPercentile : null;
    t.verdict = s ? s.verdict : null;
    t.unsureReason = s ? s.unsureReason : null;
  }
  $("thr").value = state.model.thresholdSimilarity;
  const hasFakes = state.kind !== "audiovisual" && state.real.embeddings.length >= 2 && state.tests.some((t) => t.label === "fake" && t.embeddings.length);
  if ($("refine-fakes")) $("refine-fakes").hidden = !hasFakes;
  renderTests();
}

function refineWithFakes() {
  if (!state.model || state.kind === "audiovisual") return;
  const negs = state.tests.filter((t) => t.label === "fake" && t.embeddings.length).flatMap((t) => t.embeddings);
  if (!negs.length) { toast("Drop labelled fake files first to refine.", true); return; }
  state.model.refineWithNegatives(state.real.embeddings, negs);
  showModel();
  rescoreTests();
  toast(`Refined model in-browser with ${negs.length} fake samples.`);
}

function renderTests() {
  const thr = +$("thr").value; $("thr-val").textContent = fmt(thr, 3);
  $("test-results").hidden = false;
  const scored = state.tests.filter((t) => t.sim != null);
  const real = scored.filter((t) => t.label === "real").map((t) => t.sim), fake = scored.filter((t) => t.label === "fake").map((t) => t.sim);
  const list = [["Files", state.tests.length, `${state.tests.length - scored.length} not scored · ${scored.filter((t) => t.verdict === "unsure").length} unsure`]];
  const files = (n, what) => `${n} ${what} file${n === 1 ? "" : "s"}`;
  if (real.length) list.push(["Real flagged (false alarms)", pct(real.filter((v) => v < thr).length / real.length), files(real.length, "real")]);
  if (fake.length) list.push(["Fakes caught", pct(fake.filter((v) => v < thr).length / fake.length), files(fake.length, "fake")]);
  if (real.length && fake.length) {
    list.push(["AUC", fmt(E.auc(real.map((v) => -v), fake.map((v) => -v)), 3), "0.5 = chance, 1 = perfect"]);
    if (real.length >= 20) { const t5 = E.quantile(real, 0.05); list.push(["Fakes caught at 5% false alarms", pct(fake.filter((v) => v < t5).length / fake.length), "threshold set on these real files"]); }
  }
  tiles($("test-tiles"), list);
  histogram($("hist"), scored, thr);
  $("test-table").querySelector("tbody").innerHTML = state.tests.map((t) => {
    const verdict = t.sim == null ? null : (t.sim < thr ? "fake" : (t.verdict === "unsure" ? "unsure" : "real"));
    const v = verdict == null ? "–"
      : verdict === "fake" ? '<span class="verdict-fake">Not like them</span>'
      : verdict === "unsure" ? '<span class="verdict-unsure">Unsure — verify</span>'
      : '<span class="verdict-real">Like them</span>';
    const pp = t.pp == null ? "" : t.pp === 0 ? "less like them than any of their own media" : `more like them than ${Math.round(100 * t.pp)}% of their own media`;
    return `<tr><td>${esc(t.name)}</td><td>${t.label || '<span class="muted">–</span>'}</td><td class="num">${fmt(t.sim, 3)}</td><td>${v}</td><td class="muted">${esc([t.note, t.unsureReason, pp].filter(Boolean).join(" · "))}</td></tr>`;
  }).join("");
  $("step-test").classList.toggle("done", scored.length > 0);
}

function histogram(el, scored, thr) {
  if (!scored.length) { el.innerHTML = ""; return; }
  const W = 760, H = 150, pad = { l: 34, r: 10, t: 22, b: 26 }, lo = -0.2, hi = 1, span = hi - lo, nb = 36;
  const bin = (v) => Math.max(0, Math.min(nb - 1, Math.floor((v - lo) / span * nb)));
  const groups = { real: Array(nb).fill(0), fake: Array(nb).fill(0), other: Array(nb).fill(0) };
  for (const t of scored) groups[t.label || "other"][bin(t.sim)]++;
  const max = Math.max(1, ...Object.values(groups).flat()), bw = (W - pad.l - pad.r) / nb;
  const x = (v) => pad.l + (Math.max(lo, Math.min(hi, v)) - lo) / span * (W - pad.l - pad.r), y = (n) => H - pad.b - n / max * (H - pad.t - pad.b);
  const colors = { real: "var(--series-1)", fake: "var(--series-2)", other: "var(--muted)" };
  let bars = "";
  for (const [k, g] of Object.entries(groups)) g.forEach((n, i) => {
    if (n) bars += `<rect class="mark" x="${pad.l + i * bw + 1}" y="${y(n)}" width="${Math.max(1, bw - 2)}" height="${H - pad.b - y(n)}" fill="${colors[k]}" fill-opacity="0.75"><title>${k === "other" ? "unlabelled" : k}: ${n}</title></rect>`;
  });
  const present = Object.entries(groups).filter(([, g]) => g.some(Boolean)).map(([k]) => k);
  el.innerHTML = `<div class="legend">${present.map((k) => `<span><i class="swatch" style="background:${colors[k]}"></i>${k === "other" ? "unlabelled" : k}</span>`).join("")}<span><i class="line-key" style="border-color:var(--ink)"></i>threshold</span></div>
  <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of similarity to the person">
    <line class="baseline" x1="${pad.l}" x2="${W - pad.r}" y1="${H - pad.b}" y2="${H - pad.b}"/>${bars}
    <line x1="${x(thr)}" x2="${x(thr)}" y1="${pad.t - 6}" y2="${H - pad.b}" stroke="var(--ink)" stroke-width="2"/>
    <text class="axis-label" x="${pad.l}" y="${H - 8}">${lo}</text><text class="axis-label" x="${W - pad.r}" y="${H - 8}" text-anchor="end">${hi} · similarity to the person</text>
    <text class="axis-label" x="${x(thr) + 4}" y="${pad.t - 10}">threshold</text>
  </svg>`;
}

function exportCsv() {
  const thr = +$("thr").value;
  const rows = [["file", "label", "similarity", "flagged", "person_percentile"], ...state.tests.map((t) => [t.name, t.label || "", t.sim ?? "", t.sim == null ? "" : t.sim < thr, t.pp ?? ""])];
  const csv = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "forensix-studio-scores.csv"; a.click();
}

// ------------------------------------------------------------------ wiring
function resetReal() {
  state.real = { embeddings: [], groups: [], files: 0, voiceEmbeddings: [], voiceGroups: [], voiceFiles: 0 };
  $("real-thumbs").innerHTML = ""; $("real-status").textContent = ""; $("clear-real").disabled = true; $("train").disabled = true;
}
function clearTests() { state.tests = []; $("test-results").hidden = true; $("test-status").textContent = ""; $("clear-test").disabled = true; if ($("refine-fakes")) $("refine-fakes").hidden = true; }
function kindChanged() {
  const k = state.kind;
  $("kind-note").textContent = k === "face"
    ? "Learns their face from photos and video frames (multi-prototype SFace; checks all faces in multi-person videos)."
    : k === "voice"
    ? "Learns their voice from recordings or video sound (multi-prototype ECAPA-TDNN with honest unsure band)."
    : "Learns BOTH their face and voice from talking videos into one small model — catches face swaps, voice clones, and full impersonations.";
  $("real-hint").textContent = k === "face"
    ? "Photos (JPG, PNG, WebP) or videos (MP4, WebM, MOV)"
    : k === "voice"
    ? "Audio (WAV, MP3, FLAC, M4A, OGG) or videos with sound"
    : "Talking videos with sound (MP4, WebM, MOV) — or mix photos + audio";
  resetReal(); state.model = null; $("save").disabled = true; $("train-tiles").hidden = true; $("train-status").textContent = ""; clearTests();
}

segmented("kind", (v) => { state.kind = v; kindChanged(); });
segmented("device", (v) => { state.device = v; });
dropZone("drop-real", "files-real", "folder-real", addReal);
dropZone("drop-test", "files-test", "folder-test", addTests);
if ($("record-real")) $("record-real").addEventListener("click", recordFromDevice);
if ($("refine-fakes")) $("refine-fakes").addEventListener("click", refineWithFakes);
$("clear-real").addEventListener("click", resetReal);
$("clear-test").addEventListener("click", clearTests);
$("train").addEventListener("click", train);
$("save").addEventListener("click", save);
$("load-file").addEventListener("change", (e) => { if (e.target.files[0]) load(e.target.files[0]); e.target.value = ""; });
$("thr").addEventListener("input", renderTests);
$("thr-reset").addEventListener("click", () => { $("thr").value = state.model.thresholdSimilarity; renderTests(); });
$("export-csv").addEventListener("click", exportCsv);
if (location.protocol === "file:") toast("Open this page over http(s), for example from the ForensiX server at /ui/studio/ or the docs site.", true);
if (!location.pathname.includes("/ui/")) $("console-link").hidden = true;
kindChanged();

// test hook: lets automated tests drive the page with in-memory files
window.forensixStudio = { state, addReal, addTests, train, setKind: (k) => { pressed("kind", k); state.kind = k; kindChanged(); }, setDevice: (d) => { state.device = d; } };
