// 100% local ONNX Runtime Web runner for ForensiX Shield (WebGPU -> WASM fallback).
// Supports:
//   - commfor-224.onnx (image & video frames: short-side 256 -> center crop 224 -> ImageNet norm)
//   - safe.onnx        (image: 256x256 center crop in [0, 1])
//   - aasist-l.onnx    (audio & video soundtrack: 16 kHz mono 64,600-sample repeat-padded windows)
// Models load from bundled extension/models/ OR user-selected local files cached in IndexedDB.
// ZERO network requests to any external server.

const DB_NAME = "forensix-shield-models";
const STORE = "onnx";
const SR = 16000;
const AASIST_WIN = 64600;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveLocalModel(name, arrayBuffer) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(arrayBuffer, name);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadSavedModel(name) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).get(name);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

export async function deleteSavedModel(name) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).delete(name);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listSavedModels() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).getAllKeys();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}


// ------------------------------------------------------------------ exact preprocessing helpers
// Full-resolution RGBA pixels of an image, bitmap, canvas or video frame (no scaling).
function readPixels(source) {
  const w = source.naturalWidth || source.videoWidth || source.width;
  const h = source.naturalHeight || source.videoHeight || source.height;
  const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0);
  return { data: ctx.getImageData(0, 0, w, h).data, w, h };
}

function roundHalfEven(v) {   // Python's round()
  const f = Math.floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// PIL Image.resize(..., BILINEAR) for 8-bit RGB: separable triangle filter whose support grows with the
// downscale factor (antialiasing), horizontal pass then vertical, fixed-point weights (PRECISION_BITS = 22)
// and uint8 rounding after each pass, as Pillow's ImagingResample does.
const PRECISION_BITS = 22;
function pilCoeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = 1 * filterscale;
  const bounds = [], weights = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = new Float64Array(xmax); let ww = 0;
    for (let x = 0; x < xmax; x++) { const t = Math.abs((x + xmin - center + 0.5) * ss); k[x] = t < 1 ? 1 - t : 0; ww += k[x]; }
    const ki = new Int32Array(xmax);
    for (let x = 0; x < xmax; x++) { const v = ww ? k[x] / ww : 0; ki[x] = Math.trunc(v < 0 ? -0.5 + v * (1 << PRECISION_BITS) : 0.5 + v * (1 << PRECISION_BITS)); }
    bounds.push([xmin, xmax]); weights.push(ki);
  }
  return { bounds, weights };
}
const clip8 = (v) => { const r = Math.floor(v / (1 << PRECISION_BITS)); return r < 0 ? 0 : r > 255 ? 255 : r; };
function pilBilinearResize(rgba, w, h, nw, nh) {
  const half = 1 << (PRECISION_BITS - 1);
  let src = new Uint8ClampedArray(w * h * 3);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) { src[i * 3] = rgba[j]; src[i * 3 + 1] = rgba[j + 1]; src[i * 3 + 2] = rgba[j + 2]; }
  let cw = w;
  if (nw !== w) {   // horizontal pass
    const { bounds, weights } = pilCoeffs(w, nw), tmp = new Uint8ClampedArray(nw * h * 3);
    for (let y = 0; y < h; y++) for (let xx = 0; xx < nw; xx++) {
      const [xmin, xn] = bounds[xx], k = weights[xx];
      for (let c = 0; c < 3; c++) {
        let ss = half;
        for (let x = 0; x < xn; x++) ss += src[(y * w + x + xmin) * 3 + c] * k[x];
        tmp[(y * nw + xx) * 3 + c] = clip8(ss);
      }
    }
    src = tmp; cw = nw;
  }
  if (nh !== h) {   // vertical pass
    const { bounds, weights } = pilCoeffs(h, nh), tmp = new Uint8ClampedArray(cw * nh * 3);
    for (let yy = 0; yy < nh; yy++) {
      const [ymin, yn] = bounds[yy], k = weights[yy];
      for (let x = 0; x < cw; x++) for (let c = 0; c < 3; c++) {
        let ss = half;
        for (let y = 0; y < yn; y++) ss += src[((y + ymin) * cw + x) * 3 + c] * k[y];
        tmp[(yy * cw + x) * 3 + c] = clip8(ss);
      }
    }
    src = tmp;
  }
  return src;
}

export class LocalOnnxEngine {
  constructor() {
    this.sessions = new Map();
    this.backend = "unavailable";
    this.ortReady = false;
  }

  async initOrt() {
    if (this.ortReady) return true;
    if (typeof globalThis.ort === "undefined") {
      return false;
    }
    const ort = globalThis.ort;
    try {
      const wasmBase = typeof chrome !== "undefined" && chrome.runtime?.getURL
        ? chrome.runtime.getURL("vendor/ort/")
        : "vendor/ort/";
      ort.env.wasm.wasmPaths = wasmBase;
      ort.env.wasm.numThreads = 1; // avoids SharedArrayBuffer COOP/COEP issues inside extension panels
    } catch (_) { /* ignore */ }
    this.backend = (typeof navigator !== "undefined" && navigator.gpu) ? "webgpu/wasm" : "wasm";
    this.ortReady = true;
    return true;
  }

  async _fetchBundled(name) {
    const url = typeof chrome !== "undefined" && chrome.runtime?.getURL
      ? chrome.runtime.getURL(`models/${name}.onnx`)
      : `models/${name}.onnx`;
    try {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      const buf = await resp.arrayBuffer();
      return buf.byteLength > 1024 ? buf : null;
    } catch (_) {
      return null;
    }
  }

  async hasModel(name) {
    if (this.sessions.has(name)) return true;
    if (await loadSavedModel(name)) return true;
    return Boolean(await this._fetchBundled(name));
  }

  async getSession(name) {
    if (this.sessions.has(name)) return this.sessions.get(name);
    if (!(await this.initOrt())) {
      throw new Error("Local ONNX Runtime Web not found in extension/vendor/ort/. Run: python -m forensix.export --fetch-ort extension/vendor/ort");
    }
    let buf = await loadSavedModel(name);
    if (!buf) buf = await this._fetchBundled(name);
    if (!buf) return null;

    const ort = globalThis.ort;
    const providers = (typeof navigator !== "undefined" && navigator.gpu) ? ["webgpu", "wasm"] : ["wasm"];
    let sess = null;
    for (const ep of providers) {
      try {
        sess = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: [ep] });
        this.backend = ep;
        break;
      } catch (_) { /* fall back to wasm */ }
    }
    if (!sess) throw new Error(`Could not initialize ONNX session for ${name}`);
    this.sessions.set(name, sess);
    return sess;
  }

  unload(name) {
    this.sessions.delete(name);
  }

  // commfor-224, as torchvision does it on a PIL image: Resize(256) (PIL antialiased bilinear on the short
  // side, long side truncated), CenterCrop(224) (offsets rounded half-to-even), ToTensor, ImageNet normalize.
  _preprocessCommfor224(source) {
    const { data, w, h } = readPixels(source);
    const [nw, nh] = w <= h ? [256, Math.trunc(256 * h / w)] : [Math.trunc(256 * w / h), 256];
    const rgb = pilBilinearResize(data, w, h, nw, nh);
    const top = roundHalfEven((nh - 224) / 2), left = roundHalfEven((nw - 224) / 2);
    const out = new Float32Array(3 * 224 * 224), hw = 224 * 224;
    for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
      const i = y * 224 + x, o = ((y + top) * nw + (x + left)) * 3;
      for (let c = 0; c < 3; c++) out[c * hw + i] = (rgb[o + c] / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
    }
    return new globalThis.ort.Tensor("float32", out, [1, 3, 224, 224]);
  }

  // safe, as torchvision CenterCrop(256) + ToTensor: no resize; smaller images are zero-padded.
  _preprocessSafe(source) {
    const { data, w, h } = readPixels(source);
    const out = new Float32Array(3 * 256 * 256), hw = 256 * 256;
    // torchvision pads (crop - size) // 2 before when the image is smaller, else crops at round((size - crop) / 2)
    const offX = w < 256 ? -Math.floor((256 - w) / 2) : roundHalfEven((w - 256) / 2);
    const offY = h < 256 ? -Math.floor((256 - h) / 2) : roundHalfEven((h - 256) / 2);
    for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
      const sx = x + offX, sy = y + offY;
      if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
      const i = y * 256 + x, o = (sy * w + sx) * 4;
      out[i] = data[o] / 255; out[hw + i] = data[o + 1] / 255; out[2 * hw + i] = data[o + 2] / 255;
    }
    return new globalThis.ort.Tensor("float32", out, [1, 3, 256, 256]);
  }

  async scoreImage(source, preferred = ["commfor-224", "safe"]) {
    const results = {};
    for (const name of preferred) {
      const sess = await this.getSession(name).catch(() => null);
      if (!sess) continue;
      const t0 = performance.now();
      const tensor = name === "safe" ? this._preprocessSafe(source) : this._preprocessCommfor224(source);
      const out = await sess.run({ image: tensor });
      const prob = Number(out.fake_prob.data[0]);
      results[name] = {
        fake_prob: Number(prob.toFixed(4)),
        ms: Math.round(performance.now() - t0),
        backend: this.backend,
      };
    }
    return results;
  }

  async scoreAudio(wave16k, preferred = ["aasist-l", "aasist"]) {
    const results = {};
    for (const name of preferred) {
      const sess = await this.getSession(name).catch(() => null);
      if (!sess) continue;
      const t0 = performance.now();
      // Split into 64,600-sample (~4s) windows (repeat-padded if shorter, as forensix.audio.io.split_windows)
      const windows = [];
      if (wave16k.length <= AASIST_WIN) {
        const w = new Float32Array(AASIST_WIN);
        for (let i = 0; i < AASIST_WIN; i++) w[i] = wave16k[i % wave16k.length];
        windows.push(w);
      } else {
        for (let s = 0; s + AASIST_WIN <= wave16k.length && windows.length < 6; s += AASIST_WIN) {
          windows.push(wave16k.subarray(s, s + AASIST_WIN));
        }
        if (wave16k.length % AASIST_WIN > SR && windows.length < 6) {
          windows.push(wave16k.subarray(wave16k.length - AASIST_WIN));
        }
      }
      const probs = [];
      for (const w of windows) {
        const tensor = new globalThis.ort.Tensor("float32", Float32Array.from(w), [1, AASIST_WIN]);
        const out = await sess.run({ waveform: tensor });
        probs.push(Number(out.fake_prob.data[0]));
      }
      const meanProb = probs.reduce((a, b) => a + b, 0) / probs.length;
      results[name] = {
        fake_prob: Number(meanProb.toFixed(4)),
        window_probs: probs.map((p) => Number(p.toFixed(4))),
        ms: Math.round(performance.now() - t0),
        backend: this.backend,
      };
    }
    return results;
  }
}

// Decode any audio/video Blob or ArrayBuffer to 16 kHz mono Float32Array 100% locally via Web Audio API
export async function decodeAudioTo16k(arrayBuffer) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const len = Math.max(1, Math.round(decoded.duration * SR));
    const offline = new OfflineAudioContext(1, len, SR);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  } finally {
    ctx.close().catch(() => {});
  }
}
