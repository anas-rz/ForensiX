// ForensiX Shield UI controller — 100% on-device image, video, and audio inspection.
import { inspectProvenance } from "./forensics/provenance.js";
import { localizeImage, renderHeatmapOverlay } from "./forensics/localize.js";
import { analyzeVoicePhysics } from "./forensics/voice_physics.js";
import {
  LocalOnnxEngine,
  decodeAudioTo16k,
  deleteSavedModel,
  listSavedModels,
  saveLocalModel,
} from "./forensics/onnx_runner.js";
import { resolveVerdict } from "./forensics/verdict.js";
import {
  deleteShield,
  evaluatePersonShield,
  listShields,
  saveShield,
} from "./forensics/person_shield.js";

const engine = new LocalOnnxEngine();
let physicsRef = null;
let activeShield = null;
let lastReport = null;
let lastLoc = null;
let showingHeatmap = false;
let activeTabId = null;

const $ = (id) => document.getElementById(id);

const MODEL_CATALOG = [
  { name: "commfor-224", modality: "Image & Video", desc: "ViT-S/16 trained on 2.7M modern AI images (~83 MB)" },
  { name: "safe", modality: "Image", desc: "Diagonal wavelet ResNet, 1.4M params (~5.5 MB)" },
  { name: "aasist-l", modality: "Audio & Video", desc: "85K-param voice-clone detector, 1.4% EER (~0.6 MB)" },
  { name: "yunet", modality: "Face Shield", desc: "5-point face detector for *.forensix.json shields (~0.2 MB)" },
  { name: "sface", modality: "Face Shield", desc: "128-d face encoder for *.forensix.json shields (~37 MB)" },
  { name: "ecapa", modality: "Voice Shield", desc: "192-d speaker encoder for *.forensix.json shields (~80 MB)" },
];

// ------------------------------------------------------------------ bootstrap
async function init() {
  const ortOk = await engine.initOrt();
  $("engine-chip").textContent = ortOk ? `Local ${engine.backend.toUpperCase()}` : "Local DSP";

  // Load real packaged Stouffer Z voice-physics reference (bundled inside extension)
  try {
    const url = typeof chrome !== "undefined" && chrome.runtime?.getURL
      ? chrome.runtime.getURL("models/physics_reference.json")
      : "models/physics_reference.json";
    const r = await fetch(url);
    if (r.ok) physicsRef = await r.json();
  } catch (_) { /* optional */ }

  await refreshModelsUI();
  await refreshShieldsUI();
  bindEvents();

  // Check if user triggered ForensiX from a right-click context menu
  if (typeof chrome !== "undefined" && chrome.storage?.session) {
    const { pendingTarget } = await chrome.storage.session.get("pendingTarget");
    if (pendingTarget && Date.now() - pendingTarget.ts < 30000) {
      await chrome.storage.session.remove("pendingTarget");
      handlePendingTarget(pendingTarget);
    }
    chrome.runtime.onMessage.addListener((msg) => {
      if (msg?.type === "PENDING_TARGET") handlePendingTarget(msg.payload);
    });
  }
}

function setBusy(text) {
  $("busy").hidden = !text;
  if (text) $("busy-text").textContent = text;
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.tab === name));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("is-active", p.id === `tab-${name}`));
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("btn-scan").addEventListener("click", scanActiveTab);

  // Drop / file input / clipboard paste
  const drop = $("drop-zone");
  const finput = $("file-input");
  finput.addEventListener("change", () => { if (finput.files[0]) analyzeFile(finput.files[0]); });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("is-over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("is-over");
    if (e.dataTransfer.files[0]) analyzeFile(e.dataTransfer.files[0]);
  });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.kind === "file");
    if (item) {
      switchTab("file");
      analyzeFile(item.getAsFile());
    }
  });

  // Upload *.forensix.json personal shields into IndexedDB
  $("shield-upload").addEventListener("change", async (e) => {
    try {
      for (const file of e.target.files) {
        const parsed = JSON.parse(await file.text());
        const saved = await saveShield(parsed);
        setActiveShield(saved);
      }
      await refreshShieldsUI();
    } catch (err) {
      showError(`Invalid personal shield JSON: ${err?.message || err}`);
    }
  });

  $("btn-clear-shield").addEventListener("click", () => {
    setActiveShield(null);
    refreshShieldsUI();
  });

  // Upload local .onnx model files into IndexedDB
  $("onnx-upload").addEventListener("change", async (e) => {
    for (const file of e.target.files) {
      const key = file.name.replace(/\.onnx$/i, "").toLowerCase();
      setBusy(`Saving ${file.name} locally to IndexedDB…`);
      await saveLocalModel(key, await file.arrayBuffer());
      engine.unload(key);
    }
    setBusy(null);
    await refreshModelsUI();
  });

  $("btn-toggle-heatmap").addEventListener("click", () => {
    if (!lastLoc) return;
    showingHeatmap = !showingHeatmap;
    const canvas = $("res-canvas");
    if (showingHeatmap) {
      renderHeatmapOverlay(canvas, lastLoc);
      $("btn-toggle-heatmap").textContent = "Show Original";
    } else {
      canvas.width = lastLoc.width;
      canvas.height = lastLoc.height;
      canvas.getContext("2d").drawImage(lastLoc.baseCanvas, 0, 0);
      $("btn-toggle-heatmap").textContent = "Show Heatmap";
    }
  });

  $("btn-export-json").addEventListener("click", () => {
    if (!lastReport) return;
    const blob = new Blob([JSON.stringify(lastReport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `forensix-shield-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });
}

async function refreshModelsUI() {
  const saved = new Set(await listSavedModels());
  const rows = [];
  for (const m of MODEL_CATALOG) {
    const available = await engine.hasModel(m.name);
    const inDb = saved.has(m.name);
    const badge = available
      ? `<span class="verdict-badge real">${inDb ? "Loaded (Local DB)" : "Bundled"}</span>`
      : `<span class="verdict-badge unsure">Not Loaded</span>`;
    const delBtn = inDb ? `<button type="button" class="mini-btn" data-del="${m.name}">Remove</button>` : "";
    rows.push(`
      <div class="model-row">
        <div>
          <div class="ev-name">${m.name} <span class="muted small">· ${m.modality}</span></div>
          <div class="muted small">${m.desc}</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">${badge}${delBtn}</div>
      </div>`);
  }
  rows.push(`
    <div class="model-row">
      <div>
        <div class="ev-name">phys-voice <span class="muted small">· Audio Physics</span></div>
        <div class="muted small">Covariance-Adjusted Stouffer Z (6,328 real voices, zero fake training data)</div>
      </div>
      <span class="verdict-badge ${physicsRef ? "real" : "unsure"}">${physicsRef ? "Ready (41 KB)" : "Missing"}</span>
    </div>`);
  rows.push(`
    <div class="model-row">
      <div>
        <div class="ev-name">provenance + img-localize <span class="muted small">· Built-In DSP</span></div>
        <div class="muted small">PNG/JPEG/XMP/C2PA binary parser + texture-conditioned SRM/ELA splice heatmaps</div>
      </div>
      <span class="verdict-badge real">Built-In</span>
    </div>`);
  $("model-list").innerHTML = rows.join("");
  $("model-list").querySelectorAll("[data-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await deleteSavedModel(btn.dataset.del);
      engine.unload(btn.dataset.del);
      await refreshModelsUI();
    });
  });
}

function setActiveShield(record) {
  activeShield = record;
  try {
    if (record) localStorage.setItem("fx.activeShieldId", record.id);
    else localStorage.removeItem("fx.activeShieldId");
  } catch (_) { /* ignore */ }
  $("active-shield-bar").hidden = !record;
  if (record) $("active-shield-name").textContent = `${record.person} (${record.kind})`;
}

async function refreshShieldsUI() {
  const shields = await listShields();
  let wantedId = null;
  try { wantedId = localStorage.getItem("fx.activeShieldId"); } catch (_) {}
  if (wantedId && !activeShield) {
    const found = shields.find((s) => s.id === wantedId);
    if (found) setActiveShield(found);
  }
  const el = $("shield-list");
  if (!shields.length) {
    el.innerHTML = `<div class="muted small">No personal shields loaded yet.</div>`;
    return;
  }
  el.innerHTML = shields.map((s) => {
    const isOn = activeShield && activeShield.id === s.id;
    return `
      <div class="model-row">
        <div>
          <div class="ev-name">${escapeHtml(s.person)} <span class="muted small">· ${escapeHtml(s.kind)}</span></div>
          <div class="muted small">Created ${escapeHtml(s.created || "locally")}</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <button type="button" class="mini-btn" data-use-shield="${escapeHtml(s.id)}">${isOn ? "Active ✓" : "Use"}</button>
          <button type="button" class="mini-btn" data-del-shield="${escapeHtml(s.id)}">Remove</button>
        </div>
      </div>`;
  }).join("");
  el.querySelectorAll("[data-use-shield]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = shields.find((x) => x.id === btn.dataset.useShield);
      setActiveShield(activeShield?.id === rec?.id ? null : rec);
      refreshShieldsUI();
    });
  });
  el.querySelectorAll("[data-del-shield]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (activeShield?.id === btn.dataset.delShield) setActiveShield(null);
      await deleteShield(btn.dataset.delShield);
      await refreshShieldsUI();
    });
  });
}

// ------------------------------------------------------------------ Active Tab Scanning
async function getActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function ensureContentScript(tabId) {
  await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
}

async function scanActiveTab() {
  try {
    setBusy("Scanning visible media on this webpage…");
    const tab = await getActiveTab();
    if (!tab?.id || !/^https?:/i.test(tab.url || "")) {
      $("page-status").textContent = "Open any http(s) website (or use the Drop / Paste File tab for local files).";
      setBusy(null);
      return;
    }
    activeTabId = tab.id;
    await ensureContentScript(tab.id);
    const resp = await chrome.tabs.sendMessage(tab.id, { type: "SCAN_PAGE_MEDIA" });
    const items = resp?.items || [];
    $("page-status").textContent = items.length
      ? `Found ${items.length} media item${items.length === 1 ? "" : "s"} on this page.`
      : "No images, videos, or audio found yet — scroll the page or drop a file.";
    renderPageItems(items);
  } catch (err) {
    $("page-status").textContent = `Could not scan this page: ${err?.message || err}`;
  } finally {
    setBusy(null);
  }
}

function renderPageItems(items) {
  const list = $("page-list");
  list.innerHTML = "";
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "media-item";
    const thumbHtml = item.thumb
      ? `<img class="media-thumb" src="${item.thumb}" alt="">`
      : `<div class="media-thumb">${item.kind.toUpperCase()}</div>`;
    const dims = item.width ? `${item.width}×${item.height}` : (item.duration ? `${item.duration}s` : item.kind);
    const btnLabel = item.isBlob && (item.kind === "video" || item.kind === "audio") ? "Capture 4.5s" : "Inspect";
    row.innerHTML = `
      ${thumbHtml}
      <div style="min-width:0;">
        <div class="media-title">${escapeHtml(item.label)}</div>
        <div class="media-sub">${item.kind} · ${dims}${item.isBlob ? " · live stream" : ""}</div>
      </div>
      <button type="button" class="mini-btn">${btnLabel}</button>`;
    row.querySelector("button").addEventListener("click", () => inspectPageItem(item));
    row.addEventListener("mouseenter", () => {
      if (activeTabId != null) chrome.tabs.sendMessage(activeTabId, { type: "HIGHLIGHT_ELEMENT", id: item.id }).catch(() => {});
    });
    list.appendChild(row);
  }
}

async function handlePendingTarget(payload) {
  if (payload.action === "scan-page") {
    switchTab("page");
    await scanActiveTab();
    return;
  }
  if (payload.srcUrl) {
    switchTab("page");
    await inspectUrl(payload.srcUrl, payload.mediaType || "image");
  }
}

async function inspectPageItem(item) {
  if (item.isBlob && activeTabId != null) {
    try {
      setBusy(item.kind === "image" ? "Capturing image locally…" : "Capturing live frame & 4.5s audio locally…");
      const cap = await chrome.tabs.sendMessage(activeTabId, { type: "CAPTURE_LIVE_ELEMENT", id: item.id, seconds: 4.5 });
      if (!cap?.ok) throw new Error(cap?.error || "Live capture blocked by browser/DRM");
      if (cap.audioBase64 && item.kind === "audio") {
        const buf = base64ToBuffer(cap.audioBase64);
        await runAudioPipeline(buf, item.label);
      } else if (cap.frames?.length) {
        const frameBuf = await (await fetch(cap.frames[0])).arrayBuffer();
        const audioBuf = cap.audioBase64 ? base64ToBuffer(cap.audioBase64) : null;
        await runImageOrVideoFramePipeline(frameBuf, item.label, item.kind, audioBuf);
      } else if (cap.src && /^https?:/i.test(cap.src)) {
        await inspectUrl(cap.src, item.kind);
      } else {
        throw new Error("This stream is DRM-protected or cross-origin restricted — save the clip and drop it in the Check File tab.");
      }
    } catch (err) {
      showError(err?.message || String(err));
    } finally {
      setBusy(null);
    }
    return;
  }
  await inspectUrl(item.src, item.kind);
}

async function inspectUrl(url, kind) {
  try {
    setBusy(`Reading ${kind} locally (zero cloud upload)…`);
    const resp = await chrome.runtime.sendMessage({ type: "FETCH_MEDIA_BYTES", url });
    if (!resp?.ok) throw new Error(resp?.error || "Could not fetch media bytes");
    const buf = base64ToBuffer(resp.base64);
    const ct = (resp.contentType || "").toLowerCase();
    const inferredKind = ct.startsWith("audio/") ? "audio" : (ct.startsWith("video/") ? "video" : kind);
    const label = url.split("/").pop().split("?")[0] || inferredKind;
    if (inferredKind === "audio") {
      await runAudioPipeline(buf, label);
    } else if (inferredKind === "video") {
      await runVideoBlobPipeline(new Blob([buf], { type: ct || "video/mp4" }), buf, label);
    } else {
      await runImageOrVideoFramePipeline(buf, label, "image", null);
    }
  } catch (err) {
    showError(err?.message || String(err));
  } finally {
    setBusy(null);
  }
}

// ------------------------------------------------------------------ Local File Analysis
async function analyzeFile(file) {
  try {
    setBusy(`Analyzing ${file.name} locally…`);
    const buf = await file.arrayBuffer();
    const type = (file.type || "").toLowerCase();
    const name = file.name.toLowerCase();
    if (type.startsWith("audio/") || /\.(wav|mp3|flac|ogg|m4a|opus|aac)$/.test(name)) {
      await runAudioPipeline(buf, file.name);
    } else if (type.startsWith("video/") || /\.(mp4|webm|mov|mkv)$/.test(name)) {
      await runVideoBlobPipeline(file, buf, file.name);
    } else {
      await runImageOrVideoFramePipeline(buf, file.name, "image", null);
    }
  } catch (err) {
    showError(err?.message || String(err));
  } finally {
    setBusy(null);
  }
}

// ------------------------------------------------------------------ Core Local Forensic Pipelines
async function runImageOrVideoFramePipeline(arrayBuffer, label, modality, optionalAudioBuf) {
  const t0 = performance.now();
  const provenance = inspectProvenance(arrayBuffer);
  const blob = new Blob([arrayBuffer]);
  // decode like PIL: no colour-profile conversion (detectors were trained on raw pixel values)
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none" });

  const [localize, neural] = await Promise.all([
    localizeImage(bmp),
    engine.scoreImage(bmp),
  ]);

  let physics = null;
  let wave = null;
  if (optionalAudioBuf) {
    try {
      wave = await decodeAudioTo16k(optionalAudioBuf);
      physics = analyzeVoicePhysics(wave, physicsRef);
      const audNeural = await engine.scoreAudio(wave);
      Object.assign(neural, audNeural);
    } catch (_) { /* video may have no audio track */ }
  }

  let identity = null;
  if (activeShield) {
    identity = await evaluatePersonShield(engine, activeShield.data, { imageSources: [bmp], wave16k: wave });
  }
  bmp.close();

  const decision = resolveVerdict({ modality, provenance, neural, physics, localize, identity });
  renderResult({
    label,
    modality,
    decision,
    provenance,
    neural,
    physics,
    localize,
    identity,
    ms: Math.round(performance.now() - t0),
  });
}

async function runVideoBlobPipeline(blob, arrayBuffer, label) {
  const t0 = performance.now();
  const provenance = inspectProvenance(arrayBuffer);

  // Sample up to 4 frames locally via HTMLVideoElement
  const frames = await sampleVideoFrames(blob, 4);
  if (!frames.length) throw new Error("Could not decode video frames in this browser.");

  const perFrame = {};
  for (const frameCanvas of frames) {
    const res = await engine.scoreImage(frameCanvas, ["commfor-224", "safe"]);
    for (const [k, v] of Object.entries(res)) {
      (perFrame[k] ||= []).push(v);
    }
  }
  const neural = {};
  for (const [k, arr] of Object.entries(perFrame)) {
    const meanProb = arr.reduce((s, x) => s + x.fake_prob, 0) / arr.length;
    neural[k] = {
      fake_prob: Number(meanProb.toFixed(4)),
      ms: arr.reduce((s, x) => s + x.ms, 0),
      frames: arr.length,
    };
  }

  // Run pixel splice localization on the middle frame
  const localize = await localizeImage(frames[Math.floor(frames.length / 2)]);

  // Also decode soundtrack locally if present
  let physics = null;
  let wave = null;
  try {
    wave = await decodeAudioTo16k(arrayBuffer);
    if (wave.length >= 16000) {
      physics = analyzeVoicePhysics(wave, physicsRef);
      Object.assign(neural, await engine.scoreAudio(wave));
    }
  } catch (_) { /* silent or unsupported audio codec */ }

  let identity = null;
  if (activeShield) {
    identity = await evaluatePersonShield(engine, activeShield.data, { imageSources: frames, wave16k: wave });
  }

  const decision = resolveVerdict({ modality: "video", provenance, neural, physics, localize, identity });
  renderResult({
    label,
    modality: "video",
    decision,
    provenance,
    neural,
    physics,
    localize,
    identity,
    ms: Math.round(performance.now() - t0),
  });
}

async function runAudioPipeline(arrayBuffer, label) {
  const t0 = performance.now();
  const provenance = inspectProvenance(arrayBuffer);
  const wave = await decodeAudioTo16k(arrayBuffer);
  const physics = analyzeVoicePhysics(wave, physicsRef);
  const neural = await engine.scoreAudio(wave);
  let identity = null;
  if (activeShield) {
    identity = await evaluatePersonShield(engine, activeShield.data, { wave16k: wave });
  }
  const decision = resolveVerdict({ modality: "audio", provenance, neural, physics, localize: null, identity });
  renderResult({
    label,
    modality: "audio",
    decision,
    provenance,
    neural,
    physics,
    localize: null,
    identity,
    ms: Math.round(performance.now() - t0),
  });
}

async function sampleVideoFrames(blob, count = 4) {
  const url = URL.createObjectURL(blob);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.src = url;
  try {
    await new Promise((resolve, reject) => {
      video.onloadedmetadata = resolve;
      video.onerror = () => reject(new Error("Unsupported video codec"));
    });
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
    const frames = [];
    for (let i = 0; i < count; i++) {
      const t = Math.min(dur - 0.05, Math.max(0, (dur * (i + 0.5)) / count));
      video.currentTime = t;
      await new Promise((resolve) => { video.onseeked = resolve; });
      const c = document.createElement("canvas");
      c.width = video.videoWidth;
      c.height = video.videoHeight;
      c.getContext("2d").drawImage(video, 0, 0);
      frames.push(c);
    }
    return frames;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ------------------------------------------------------------------ Rendering
function renderResult({ label, modality, decision, provenance, neural, physics, localize, identity = null, ms }) {
  lastReport = {
    tool: "ForensiX Shield (100% Local Browser Extension)",
    timestamp: new Date().toISOString(),
    file: label,
    modality,
    elapsed_ms: ms,
    decision,
    provenance,
    neural,
    physics,
    identity,
    localize: localize ? { score: localize.score, hotspotFraction: localize.hotspotFraction } : null,
  };

  $("result-box").hidden = false;
  $("res-tier").textContent = `${decision.tier} · ${modality.toUpperCase()}`;
  $("res-headline").textContent = decision.headline;
  const badge = $("res-badge");
  badge.className = `verdict-badge ${decision.verdict}`;
  badge.textContent = decision.verdict === "fake" ? "Likely AI / Tampered"
    : (decision.verdict === "real" ? "No Artifacts" : "Unsure");

  $("res-reasons").innerHTML = decision.reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("");

  // Optional heatmap preview
  lastLoc = localize;
  showingHeatmap = false;
  if (localize) {
    $("res-visual").hidden = false;
    $("btn-toggle-heatmap").textContent = "Show Heatmap";
    const c = $("res-canvas");
    c.width = localize.width;
    c.height = localize.height;
    c.getContext("2d").drawImage(localize.baseCanvas, 0, 0);
  } else {
    $("res-visual").hidden = true;
  }

  // Per-model evidence breakdown
  const rows = [];
  if (identity) {
    const idVal = identity.status === "ok"
      ? `sim ${identity.similarity.toFixed(3)} · ${identity.verdict}`
      : (identity.unsureReason || identity.status);
    rows.push(`<div class="ev-row"><span class="ev-name">person-shield (${escapeHtml(identity.person)})</span><span class="ev-val">${escapeHtml(idVal)}</span></div>`);
  }
  for (const [k, v] of Object.entries(neural)) {
    rows.push(`<div class="ev-row"><span class="ev-name">${k}</span><span class="ev-val">${(v.fake_prob * 100).toFixed(1)}% fake (${v.ms} ms)</span></div>`);
  }
  if (physics) {
    const detail = physics.status === "ok"
      ? `${(physics.score * 100).toFixed(1)}% anomaly · ${physics.verdict}`
      : physics.unsureReason;
    rows.push(`<div class="ev-row"><span class="ev-name">phys-voice (Stouffer Z)</span><span class="ev-val">${escapeHtml(detail)}</span></div>`);
  }
  if (localize) {
    rows.push(`<div class="ev-row"><span class="ev-name">img-localize (SRM+ELA)</span><span class="ev-val">${(localize.score * 100).toFixed(0)}% hotspot anomaly</span></div>`);
  }
  rows.push(`<div class="ev-row"><span class="ev-name">provenance</span><span class="ev-val">${escapeHtml(provenance.verdict)}</span></div>`);
  $("res-evidence").innerHTML = rows.join("");
  $("res-meta").textContent = `${label} · ${ms} ms locally`;
}

function showError(msg) {
  $("result-box").hidden = false;
  $("res-tier").textContent = "Local Notice";
  $("res-headline").textContent = "Could not inspect this media directly";
  const badge = $("res-badge");
  badge.className = "verdict-badge unsure";
  badge.textContent = "Unsure";
  $("res-reasons").innerHTML = `<li>${escapeHtml(msg)}</li>`;
  $("res-visual").hidden = true;
  $("res-evidence").innerHTML = "";
  $("res-meta").textContent = "0 bytes sent to cloud";
}

function base64ToBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

init();
