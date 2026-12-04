// ForensiX Shield Manifest V3 service worker.
// Handles right-click context menus, Side Panel activation, and local-only media byte fetching
// (for cross-origin media already open in the user's browser — bytes NEVER leave the device).

const MAX_BYTES = 50 * 1024 * 1024; // 50 MB safety cap

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "forensix-check-image",
      title: "Check image with ForensiX Shield (100% Local)",
      contexts: ["image"],
    });
    chrome.contextMenus.create({
      id: "forensix-check-video",
      title: "Check video with ForensiX Shield (100% Local)",
      contexts: ["video"],
    });
    chrome.contextMenus.create({
      id: "forensix-check-audio",
      title: "Check audio with ForensiX Shield (100% Local)",
      contexts: ["audio"],
    });
    chrome.contextMenus.create({
      id: "forensix-scan-page",
      title: "Scan all media on this page with ForensiX Shield",
      contexts: ["page"],
    });
  });

  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
});

async function openPanelForTab(tab) {
  if (chrome.sidePanel?.open && tab?.id != null) {
    try {
      await chrome.sidePanel.open({ tabId: tab.id });
      return;
    } catch (_) { /* fall through to popup tab */ }
  }
  await chrome.tabs.create({ url: chrome.runtime.getURL("panel.html") });
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  const payload = {
    action: info.menuItemId === "forensix-scan-page" ? "scan-page" : "inspect-url",
    mediaType: info.mediaType || "image",
    srcUrl: info.srcUrl || null,
    pageUrl: info.pageUrl || tab?.url || null,
    tabId: tab?.id ?? null,
    ts: Date.now(),
  };
  await chrome.storage.session.set({ pendingTarget: payload });
  await openPanelForTab(tab);
  chrome.runtime.sendMessage({ type: "PENDING_TARGET", payload }).catch(() => {});
});

// Fallback click handler for browsers without sidePanel.setPanelBehavior
chrome.action.onClicked.addListener(async (tab) => {
  await openPanelForTab(tab);
});

// Local-only byte fetch for cross-origin images/audio/video URLs already displayed in the active tab
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type !== "FETCH_MEDIA_BYTES") return false;
  (async () => {
    try {
      const url = String(msg.url || "");
      if (!/^https?:|^data:|^blob:/i.test(url)) {
        throw new Error("Unsupported URL scheme");
      }
      const resp = await fetch(url, { credentials: "include" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const contentLength = Number(resp.headers.get("content-length") || 0);
      if (contentLength > MAX_BYTES) {
        throw new Error(`Media exceeds ${(MAX_BYTES / (1024 * 1024)).toFixed(0)} MB local memory cap`);
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength > MAX_BYTES) {
        throw new Error(`Media exceeds ${(MAX_BYTES / (1024 * 1024)).toFixed(0)} MB local memory cap`);
      }
      const bytes = new Uint8Array(buf);
      let bin = "";
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
      }
      sendResponse({
        ok: true,
        base64: btoa(bin),
        contentType: resp.headers.get("content-type") || "application/octet-stream",
        size: buf.byteLength,
      });
    } catch (err) {
      sendResponse({ ok: false, error: err?.message || String(err) });
    }
  })();
  return true; // keep channel open for async response
});
