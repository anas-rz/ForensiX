# ForensiX Shield — 100% Local Browser Extension

Detect AI-generated images, deepfake videos, and cloned voices on **any website** (X, YouTube, Instagram, WhatsApp Web, news sites, or local files) — **100% locally on your own CPU/GPU with zero cloud uploads and zero chance-based guesses.**

## What Runs Locally Inside Your Browser

| Layer | Engine | Works Without Model Download? | What It Catches |
|---|---|---|---|
| **Tier 1 · Provenance** | Binary PNG/JPEG/XMP/MP4 parser (`provenance.js`) | Yes (built-in) | Automatic1111, ComfyUI, Midjourney, DALL-E, Firefly, Runway, Sora, IPTC AI declarations, C2PA markers |
| **Tier 2 · Neural ONNX** | `commfor-224.onnx`, `safe.onnx`, `aasist-l.onnx` via local ONNX Runtime Web (WebGPU/WASM) | Export in 1 command below | Modern AI images & video frames (2.7M-image ViT-S/16 + wavelet ResNet) and cloned voices (**1.4% EER** in 644 KB!) |
| **Tier 2 · Personal Shields** | `*.forensix.json` (from Browser Studio or Python) + `yunet.onnx`, `sface.onnx`, `ecapa.onnx` | Export with `--with-identity` | Verify whether any face, voice, or video on any website actually matches a specific enrolled person (multi-face + joint audiovisual) |
| **Tier 3 · Physics & Localization** | `phys-voice` (Stouffer Z `physics_reference.json`, 41 KB) + `img-localize` (SRM + ELA heatmaps) | Yes (built-in) | Cloned-voice physical anomalies (0.752 AUC, zero fake training data) & localized pixel-splice heatmaps |

**Honest Abstention Guarantee:** If no local neural ONNX model is loaded yet or scores land inside the uncertain band (`[35%, 65%]`), ForensiX Shield explicitly displays **`Unsure`** with a plain-English reason — never a coin flip disguised as certainty.

---

## Install in 60 Seconds (Chrome / Edge / Brave)

### 1. Export the local ONNX models & offline WebAssembly runtime (one-time)

From the root of the ForensiX repository:

```bash
python -m forensix.export --bundle extension/models --with-identity --fetch-ort extension/vendor/ort
```

This exports and verifies bit-accurate PyTorch parity for:
- `extension/models/aasist-l.onnx` (**0.63 MB**, 1.4% EER audio anti-spoofing)
- `extension/models/safe.onnx` (**5.48 MB**, diagonal wavelet image detector)
- `extension/models/commfor-224.onnx` (**82.8 MB**, Community Forensics ViT-S/16 for images & video)
- `extension/models/yunet.onnx` (**0.22 MB**), `sface.onnx` (**36.9 MB**), `ecapa.onnx` (**79.5 MB**) for local `*.forensix.json` personal face/voice/audiovisual shields
- `extension/models/physics_reference.json` (**41 KB**, Stouffer Z real-speech calibration)
- `extension/vendor/ort/` (local offline `onnxruntime-web` JS + WASM runtime — zero CDN calls)

### 2. Load the extension in your browser

1. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `extension/` folder.
4. Pin **ForensiX Shield** to your toolbar.

### 3. Use it on any website

- **Right-click** any image, video, or audio clip on any site → **Check with ForensiX Shield (100% Local)**.
- Or click the **ForensiX Shield** toolbar icon to open the Side Panel, click **Scan Page Media**, or drop/paste any local file.
- You can also load custom exported `.onnx` models anytime under the **Local Models** tab (saved locally in browser IndexedDB).

---

## Privacy Architecture

- **Zero external servers:** ForensiX Shield has no backend, no analytics, no telemetry, and no CDN script loads (`script-src 'self' 'wasm-unsafe-eval'`).
- **Local media access only:** When you explicitly click *Inspect* on a cross-origin image/media URL already displayed in your active tab, the local service worker reads the bytes in memory strictly to pass them to your own browser's ONNX/DSP engine. Nothing ever leaves your device.
