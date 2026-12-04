"""Check that the ForensiX Shield extension scores media like the Python models.

Loads extension/ in headless Google Chrome (branded Chrome ignores --load-extension, so it uses the
DevTools command Extensions.loadUnpacked over --remote-debugging-pipe), scores each file with the
extension's own engine (decoding and preprocessing included), scores it again with forensix.load(),
and prints both. Images are checked with commfor-224 and safe, audio with aasist-l.

    python scripts/check_extension.py photo.jpg ai.png speech.wav

Exit code 1 if any score differs by more than --tolerance (default 0.02 for images, 0.05 for audio,
whose browser resampling differs slightly from ffmpeg's).
"""

import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "extension"
IMAGE = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

JS = """(async () => {
  const { LocalOnnxEngine, decodeAudioTo16k } = await import("./forensics/onnx_runner.js");
  const engine = new LocalOnnxEngine(), out = {};
  for (const [name, kind] of FILES) {
    const buf = await (await fetch(MEDIA + encodeURIComponent(name))).arrayBuffer();
    if (kind === "image") {
      const bmp = await createImageBitmap(new Blob([buf]), { colorSpaceConversion: "none" });   // as panel.js
      out[name] = Object.fromEntries(Object.entries(await engine.scoreImage(bmp)).map(([k, v]) => [k, v.fake_prob]));
    } else {
      const wave = await decodeAudioTo16k(buf);
      out[name] = Object.fromEntries(Object.entries(await engine.scoreAudio(wave)).map(([k, v]) => [k, v.fake_prob]));
    }
  }
  return out;
})()"""


class Chrome:
    """Headless Chrome driven over a DevTools pipe (fd 3 in, fd 4 out)."""

    def __init__(self, profile):
        chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")
        if not chrome:
            raise SystemExit("Google Chrome or Chromium is needed")
        r_parent, w_child = os.pipe()
        r_child, w_parent = os.pipe()

        def preexec():
            os.dup2(r_child, 3); os.dup2(w_child, 4)
        self.p = subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--remote-debugging-pipe",
                                   "--enable-unsafe-extension-debugging", f"--user-data-dir={profile}", "about:blank"],
                                  pass_fds=(3, 4), preexec_fn=preexec, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(r_child); os.close(w_child)
        self.w, self.r, self.buf, self.n = w_parent, r_parent, b"", 0

    def call(self, method, session=None, **params):
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params, **({"sessionId": session} if session else {})}
        os.write(self.w, json.dumps(msg).encode() + b"\0")
        while True:
            while b"\0" not in self.buf:
                chunk = os.read(self.r, 1 << 20)
                if not chunk:
                    raise RuntimeError("Chrome closed the DevTools pipe")
                self.buf += chunk
            raw, self.buf = self.buf.split(b"\0", 1)
            m = json.loads(raw)
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m.get("result", {})

    def close(self):
        self.p.kill()


def browser_scores(files):
    media = tempfile.mkdtemp()
    for f in files:
        shutil.copy(f, Path(media) / f.name)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*"); super().end_headers()

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=media))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp()
    chrome = Chrome(profile)
    try:
        ext_id = chrome.call("Extensions.loadUnpacked", path=str(EXT))["id"]
        target = chrome.call("Target.createTarget", url=f"chrome-extension://{ext_id}/panel.html")["targetId"]
        sid = chrome.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        time.sleep(2)
        kinds = [[f.name, "image" if f.suffix.lower() in IMAGE else "audio"] for f in files]
        expr = f"const FILES = {json.dumps(kinds)}; const MEDIA = 'http://127.0.0.1:{srv.server_address[1]}/';\n" + JS
        r = chrome.call("Runtime.evaluate", session=sid, expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise SystemExit(f"Extension error: {r['exceptionDetails'].get('exception', {}).get('description')}")
        return r["result"]["value"]
    finally:
        chrome.close(); srv.shutdown()
        shutil.rmtree(profile, ignore_errors=True); shutil.rmtree(media, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--tolerance", type=float, help="max allowed |browser - python| (default 0.02 images, 0.05 audio)")
    args = ap.parse_args()
    files = [f for f in args.files if f.suffix.lower() in IMAGE | AUDIO]
    if not files:
        raise SystemExit("Give image or audio files")

    import forensix
    browser = browser_scores(files)
    models, worst, failed = {}, 0.0, False
    for f in files:
        audio = f.suffix.lower() in AUDIO
        tol = args.tolerance if args.tolerance is not None else (0.05 if audio else 0.02)
        for name, b in browser[f.name].items():
            models.setdefault(name, forensix.load(name))
            p = models[name].predict(str(f)).fake_prob
            d = abs(p - b); worst = max(worst, d); failed |= d > tol
            print(f"{f.name}: {name} python {p:.4f} browser {b:.4f} diff {d:.4f}{'  <-- FAIL' if d > tol else ''}")
    print("FAIL" if failed else f"OK (largest difference {worst:.4f})")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
