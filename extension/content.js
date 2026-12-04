// On-demand page media discovery & local frame/audio capture (injected only when user clicks Scan).
// Runs 100% locally in the active tab; never sends data anywhere outside the extension panel.

(() => {
  if (window.__forensixShieldInjected) return;
  window.__forensixShieldInjected = true;

  const elementMap = new Map();
  let nextId = 1;

  function captureElementThumb(el) {
    try {
      const w = el.videoWidth || el.naturalWidth || el.clientWidth;
      const h = el.videoHeight || el.naturalHeight || el.clientHeight;
      if (!w || !h) return null;
      const scale = Math.min(1, 240 / Math.max(w, h));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(w * scale));
      c.height = Math.max(1, Math.round(h * scale));
      c.getContext("2d").drawImage(el, 0, 0, c.width, c.height);
      return c.toDataURL("image/jpeg", 0.78);
    } catch (_) {
      return null; // cross-origin tainted canvas — extension panel fetches via local service worker
    }
  }

  function scanMedia() {
    elementMap.clear();
    const items = [];
    const seen = new Set();

    // 1. Videos (YouTube, X, Instagram, TikTok, HTML5)
    document.querySelectorAll("video").forEach((el) => {
      const rect = el.getBoundingClientRect();
      if (rect.width < 60 && rect.height < 60) return;
      const src = el.currentSrc || el.src || el.querySelector("source")?.src || "";
      const id = `fx-${nextId++}`;
      elementMap.set(id, el);
      items.push({
        id,
        kind: "video",
        src,
        isBlob: src.startsWith("blob:") || !src,
        width: el.videoWidth || Math.round(rect.width),
        height: el.videoHeight || Math.round(rect.height),
        duration: Number.isFinite(el.duration) ? Number(el.duration.toFixed(1)) : null,
        paused: el.paused,
        thumb: captureElementThumb(el),
        label: document.title.slice(0, 48) || "Video element",
      });
    });

    // 2. Audio players (WhatsApp Web, voice notes, podcasts, HTML5)
    document.querySelectorAll("audio").forEach((el) => {
      const src = el.currentSrc || el.src || el.querySelector("source")?.src || "";
      const id = `fx-${nextId++}`;
      elementMap.set(id, el);
      items.push({
        id,
        kind: "audio",
        src,
        isBlob: src.startsWith("blob:") || !src,
        duration: Number.isFinite(el.duration) ? Number(el.duration.toFixed(1)) : null,
        paused: el.paused,
        thumb: null,
        label: (src && !src.startsWith("blob:") ? src.split("/").pop().split("?")[0] : "Audio stream").slice(0, 48),
      });
    });

    // 3. Visible images (>= 80x80 to skip tiny UI icons & avatars)
    document.querySelectorAll("img").forEach((el) => {
      const rect = el.getBoundingClientRect();
      const nw = el.naturalWidth || rect.width;
      const nh = el.naturalHeight || rect.height;
      if (nw < 80 || nh < 80 || rect.width < 48 || rect.height < 48) return;
      const src = el.currentSrc || el.src || "";
      if (!src || seen.has(src)) return;
      seen.add(src);
      const id = `fx-${nextId++}`;
      elementMap.set(id, el);
      items.push({
        id,
        kind: "image",
        src,
        isBlob: src.startsWith("blob:") || src.startsWith("data:"),
        width: Math.round(nw),
        height: Math.round(nh),
        thumb: captureElementThumb(el) || (!src.startsWith("blob:") ? src : null),
        label: (el.alt || src.split("/").pop().split("?")[0] || "Image").slice(0, 48),
      });
    });

    return items.slice(0, 40);
  }

  async function captureLiveElement(id, seconds = 4.5) {
    const el = elementMap.get(id);
    if (!el) throw new Error("Media element is no longer on the page — click Scan Page Media again.");

    // Capture current frame(s) if it's a video or image
    const frames = [];
    if (el.tagName === "IMG" || el.tagName === "VIDEO") {
      try {
        const w = el.videoWidth || el.naturalWidth;
        const h = el.videoHeight || el.naturalHeight;
        if (w && h) {
          const c = document.createElement("canvas");
          const scale = Math.min(1, 640 / Math.max(w, h));
          c.width = Math.round(w * scale);
          c.height = Math.round(h * scale);
          c.getContext("2d").drawImage(el, 0, 0, c.width, c.height);
          frames.push(c.toDataURL("image/png"));
        }
      } catch (_) { /* tainted cross-origin canvas */ }
    }

    // For playing <video> or <audio>, capture 4.5 s of local audio via captureStream()
    let audioBase64 = null;
    let audioMime = null;
    if ((el.tagName === "VIDEO" || el.tagName === "AUDIO") && typeof el.captureStream === "function") {
      try {
        const stream = el.captureStream();
        const audioTracks = stream.getAudioTracks();
        if (audioTracks.length > 0) {
          const audioStream = new MediaStream(audioTracks);
          const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
            ? "audio/webm;codecs=opus"
            : "audio/webm";
          const rec = new MediaRecorder(audioStream, { mimeType: mime });
          const chunks = [];
          rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
          const done = new Promise((resolve) => { rec.onstop = resolve; });
          rec.start();
          await new Promise((r) => setTimeout(r, Math.round(seconds * 1000)));
          if (rec.state !== "inactive") rec.stop();
          await done;
          const blob = new Blob(chunks, { type: mime });
          const buf = await blob.arrayBuffer();
          const bytes = new Uint8Array(buf);
          let bin = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
          }
          audioBase64 = btoa(bin);
          audioMime = mime;
        }
      } catch (_) { /* DRM / cross-origin captureStream restricted */ }
    }

    return { frames, audioBase64, audioMime, src: el.currentSrc || el.src || "" };
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "SCAN_PAGE_MEDIA") {
      sendResponse({ ok: true, items: scanMedia(), pageTitle: document.title, pageUrl: location.href });
      return false;
    }
    if (msg?.type === "HIGHLIGHT_ELEMENT") {
      const el = elementMap.get(msg.id);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
        const prev = el.style.outline;
        el.style.outline = "3px solid #1d4ed8";
        setTimeout(() => { el.style.outline = prev; }, 1600);
      }
      sendResponse({ ok: true });
      return false;
    }
    if (msg?.type === "CAPTURE_LIVE_ELEMENT") {
      captureLiveElement(msg.id, msg.seconds || 4.5)
        .then((data) => sendResponse({ ok: true, ...data }))
        .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));
      return true;
    }
    return false;
  });
})();
