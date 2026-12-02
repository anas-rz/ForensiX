/* ForensiX Interactive Landing Experience (vanilla JS, zero dependencies) */
(function () {
  function initAll() {
    initSimulator();
    initCalculator();
    initModelExplorer();
    initRolePicker();
    initShowcase();
  }

  function copyText(text, btn) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      var prev = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(function () { btn.textContent = prev; }, 1400);
    });
  }

  /* -------------------------------------------------------------
   * 1. Live 3-Tier Policy & Zero-Chance Verdict Simulator
   * ----------------------------------------------------------- */
  var SCENARIOS = [
    {
      id: "c2pa-tamper",
      title: "Tampered News Photo (C2PA)",
      tag: "Tier 1 · Provenance",
      desc: "Authentic camera photo edited after ES256 signing — pixels modified.",
      signals: [
        { tier: "Tier 1 · c2pa", val: "TAMPERED (dataHash.mismatch)", tone: "fake" },
        { tier: "Tier 2 · commfor", val: "0.31 (clean pixels)", tone: "real" },
        { tier: "Tier 3 · img-localize", val: "Heatmap hotspot 0.94", tone: "fake" }
      ],
      byPolicy: {
        default: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Cryptographic C2PA signature broken after signing (assertion.dataHash.mismatch). Tier 1 proof overrides low neural score." },
        kyc_strict: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Zero tolerance for C2PA post-signing tampering under kyc_strict." },
        newsroom_verify: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Editorial verification halted: signed C2PA asset was altered post-capture; export signed dossier." },
        trust_and_safety: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Tampered credentials blocked immediately under trust_and_safety." },
        contact_center_fraud: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Tampered cryptographic provenance blocked." }
      },
      cmd: 'curl -F file=@news_photo.jpg -F models=c2pa,commfor,img-localize -F policy={POLICY} http://localhost:8000/v1/detect'
    },
    {
      id: "ceo-voice",
      title: "CEO Wire-Transfer Voice Clone",
      tag: "Tier 2 + 3 · Voice + Physics",
      desc: "6-second synthetic voice note asking finance to rush an invoice payment.",
      signals: [
        { tier: "Tier 2 · nes2net-x-itw", val: "0.97 fake_prob (conformal: {fake})", tone: "fake" },
        { tier: "Tier 2 · person-anomaly", val: "sim 0.19 < 0.25 (MISMATCH)", tone: "fake" },
        { tier: "Tier 3 · phys-voice", val: "0.994 Stouffer Z (too clean HNR + breathless)", tone: "fake" }
      ],
      byPolicy: {
        default: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Detector + Identity", reason: "nes2net-x-itw flagged spoof (0.97), corroborated by person-anomaly identity mismatch and phys-voice Stouffer Z anomaly (0.994)." },
        kyc_strict: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Identity", reason: "Strict identity verification failed (sim 0.19) + neural & physics corroboration." },
        newsroom_verify: { action: "FLAG", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Detector", reason: "Editorial policy flags synthetic voice with full acoustic & physical evidence trail." },
        trust_and_safety: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Detector", reason: "High-confidence undeclared voice clone exceeds 0.85 threshold." },
        contact_center_fraud: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Identity", reason: "Voice fraud defense blocked caller immediately & triggered step-up verification." }
      },
      cmd: 'python -m forensix call.wav --models nes2net-x-itw,phys-voice --policy {POLICY}'
    },
    {
      id: "borderline-whatsapp",
      title: "Heavily Compressed WhatsApp Clip",
      tag: "Honest Abstention · 'unsure'",
      desc: "Low-bitrate forwarded video — borderline identity score + uncalibrated lighting physics.",
      signals: [
        { tier: "Tier 2 · person-anomaly", val: "sim 0.44 → verdict='unsure' (uncertain band)", tone: "unsure" },
        { tier: "Tier 2 · gend-pe (conformal)", val: "prediction_set={'real', 'fake'} → uncertain", tone: "unsure" },
        { tier: "Tier 3 · phys-lighting", val: "provisional → verdict='unsure' (never guesses)", tone: "unsure" }
      ],
      byPolicy: {
        default: { action: "ESCALATE_HUMAN", verdict: "unsure", conf: "LOW", tier: "Honest Abstention", reason: "ForensiX refuses to guess: person-anomaly is in the uncertain band [0.363, 0.560], conformal set covers both classes, and uncalibrated physics abstains. Routed to HITL review queue." },
        kyc_strict: { action: "ESCALATE_HUMAN", verdict: "unsure", conf: "LOW", tier: "Honest Abstention", reason: "Uncertain identity & conformal coverage under kyc_strict → require live step-up verification." },
        newsroom_verify: { action: "ESCALATE_HUMAN", verdict: "unsure", conf: "LOW", tier: "Honest Abstention", reason: "Evidence is inconclusive after heavy recompression; routed to journalist verification queue." },
        trust_and_safety: { action: "FLAG", verdict: "unsure", conf: "LOW", tier: "Honest Abstention", reason: "Borderline signal flagged for moderator review instead of risking a false takedown." },
        contact_center_fraud: { action: "ESCALATE_HUMAN", verdict: "unsure", conf: "LOW", tier: "Honest Abstention", reason: "Ambiguous speaker verification escalated to fraud specialist." }
      },
      cmd: 'curl -F file=@forwarded.mp4 -F models=gend-pe,phys-lighting -F policy={POLICY} http://localhost:8000/v1/detect'
    },
    {
      id: "forged-pdf",
      title: "Forged KYC Bank Statement PDF",
      tag: "Document · 0.4 ms CPU",
      desc: "Balance edited in an online PDF editor and saved as an incremental revision.",
      signals: [
        { tier: "Document · doc-pdf", val: "0.95 (2 %%EOF revisions + Helvetica overlay font)", tone: "fake" },
        { tier: "Metadata · Info vs XMP", val: "Producer mismatch: ReportLab vs ILovePDF", tone: "fake" },
        { tier: "Latency", val: "0.4 ms on CPU · zero C dependencies", tone: "real" }
      ],
      byPolicy: {
        default: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Document Forensics", reason: "doc-pdf detected incremental post-save edit, unembedded overlay font injection, and Info/XMP producer contradiction." },
        kyc_strict: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Document Forensics", reason: "KYC statement failed structural integrity checks (3 independent forgery findings)." },
        newsroom_verify: { action: "FLAG", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Document Forensics", reason: "Document shows post-creation structural editing; inspect findings list & export signed dossier." },
        trust_and_safety: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Document Forensics", reason: "High-confidence structural PDF forgery blocked." },
        contact_center_fraud: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 2 — Document Forensics", reason: "Forged supporting document blocked automatically." }
      },
      cmd: 'curl -F file=@statement.pdf -F models=doc-pdf -F policy={POLICY} http://localhost:8000/v1/detect'
    },
    {
      id: "signed-ai",
      title: "Honest C2PA AI-Generated Graphic",
      tag: "EU AI Act Art. 50 · label_ai",
      desc: "Creator responsibly signed the image with a C2PA trainedAlgorithmicMedia declaration.",
      signals: [
        { tier: "Tier 1 · c2pa", val: "ai_generated (valid signed declaration)", tone: "unsure" },
        { tier: "Tier 2 · commfor", val: "0.98 fake_prob", tone: "fake" },
        { tier: "Tier 1 · soft-binding", val: "Perceptual hash registered (survives WhatsApp)", tone: "real" }
      ],
      byPolicy: {
        default: { action: "FLAG", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Valid C2PA signed AI declaration honored under default policy (flagged, not silently deleted)." },
        kyc_strict: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "AI-generated media is never allowed for KYC identity onboarding." },
        newsroom_verify: { action: "FLAG", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Signed AI graphic clearly marked for editorial disclosure." },
        trust_and_safety: { action: "LABEL_AI", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "EU AI Act Art. 50 friendly: applies transparent 'AI-Generated' badge rather than blocking declared creative work." },
        contact_center_fraud: { action: "BLOCK", verdict: "fake", conf: "HIGH", tier: "Tier 1 — Provenance", reason: "Synthetic media blocked in fraud-sensitive workflow." }
      },
      cmd: 'curl -F file=@graphic.png -F models=c2pa,commfor -F policy={POLICY} http://localhost:8000/v1/detect'
    }
  ];

  function initSimulator() {
    var root = document.getElementById("fx-sim");
    if (!root) return;
    var activeScenario = 0;
    var activePolicy = "default";

    var listEl = root.querySelector("#fx-sim-scenarios");
    var polEl = root.querySelector("#fx-sim-policies");
    var outAction = root.querySelector("#fx-sim-action");
    var outMeta = root.querySelector("#fx-sim-meta");
    var outSignals = root.querySelector("#fx-sim-signals");
    var outReason = root.querySelector("#fx-sim-reason");
    var outCmd = root.querySelector("#fx-sim-cmd");
    var copyBtn = root.querySelector("#fx-sim-copy");

    function render() {
      var sc = SCENARIOS[activeScenario];
      var res = sc.byPolicy[activePolicy];
      listEl.querySelectorAll(".fx-scenario-btn").forEach(function (b, idx) {
        b.classList.toggle("is-active", idx === activeScenario);
      });
      polEl.querySelectorAll(".fx-pill").forEach(function (p) {
        p.classList.toggle("is-active", p.dataset.policy === activePolicy);
      });

      var badgeClass = res.verdict === "fake" ? "fx-badge-fake" : (res.verdict === "unsure" ? "fx-badge-unsure" : "fx-badge-real");
      outAction.className = "fx-badge " + badgeClass;
      outAction.textContent = res.action + " · verdict=" + res.verdict;
      outMeta.textContent = res.tier + " · confidence: " + res.conf;

      outSignals.innerHTML = sc.signals.map(function (s) {
        var cls = s.tone === "fake" ? "fx-badge-fake" : (s.tone === "unsure" ? "fx-badge-unsure" : "fx-badge-real");
        return '<div class="fx-sig-row"><span class="fx-sig-tier">' + s.tier + '</span><span class="fx-badge ' + cls + '">' + s.val + "</span></div>";
      }).join("");

      outReason.textContent = res.reason;
      outCmd.textContent = sc.cmd.replace("{POLICY}", activePolicy);
    }

    listEl.innerHTML = SCENARIOS.map(function (sc, i) {
      return '<button type="button" class="fx-scenario-btn" data-idx="' + i + '">' +
        '<div class="fx-scenario-title"><span>' + sc.title + '</span><span class="fx-badge fx-badge-neutral">' + sc.tag + '</span></div>' +
        '<div class="fx-scenario-desc">' + sc.desc + "</div></button>";
    }).join("");

    listEl.addEventListener("click", function (e) {
      var btn = e.target.closest(".fx-scenario-btn");
      if (!btn) return;
      activeScenario = Number(btn.dataset.idx);
      render();
    });

    polEl.addEventListener("click", function (e) {
      var pill = e.target.closest(".fx-pill");
      if (!pill) return;
      activePolicy = pill.dataset.policy;
      render();
    });

    copyBtn.addEventListener("click", function () {
      copyText(outCmd.textContent, copyBtn);
    });

    render();
  }

  /* -------------------------------------------------------------
   * 2. Alex Hormozi Value Equation & SaaS Savings Calculator
   * ----------------------------------------------------------- */
  function initCalculator() {
    var root = document.getElementById("fx-calc");
    if (!root) return;
    var volSlider = root.querySelector("#fx-vol");
    var priceSlider = root.querySelector("#fx-price");
    var volOut = root.querySelector("#fx-vol-out");
    var priceOut = root.querySelector("#fx-price-out");
    var saasOut = root.querySelector("#fx-saas-yr");
    var saveOut = root.querySelector("#fx-save-yr");
    var timeOut = root.querySelector("#fx-time-saved");
    var egressOut = root.querySelector("#fx-egress");

    function fmtMoney(n) {
      return "$" + Math.round(n).toLocaleString("en-US");
    }

    function update() {
      var monthly = Number(volSlider.value) * 1000;
      var perCheck = Number(priceSlider.value) / 1000; // $0.005 .. $0.080
      volOut.textContent = monthly.toLocaleString("en-US") + " checks / mo";
      priceOut.textContent = "$" + perCheck.toFixed(3) + " / check";

      var annualSaas = monthly * 12 * perCheck;
      saasOut.textContent = fmtMoney(annualSaas) + "/yr";
      saveOut.textContent = fmtMoney(annualSaas) + "/yr";
      var monthsSaved = monthly >= 500000 ? "6–9 months" : (monthly >= 100000 ? "4–6 months" : "2–4 months");
      timeOut.textContent = monthsSaved;
      egressOut.textContent = "0 bytes";
    }

    volSlider.addEventListener("input", update);
    priceSlider.addEventListener("input", update);
    update();
  }

  /* -------------------------------------------------------------
   * 3. Live Filterable 41-Model Benchmark Explorer
   * ----------------------------------------------------------- */
  var MODELS = [
    { name: "gend-pe", fam: "video", metric: "0.956 AUC", bar: 96, bench: "SDFVD face swaps", speed: "6.7 s/vid L4", note: "Top video face-swap detector (Meta PE-Core L/14). Calibrate threshold before blocking." },
    { name: "gend", fam: "video", metric: "0.919 AUC", bar: 92, bench: "SDFVD face swaps", speed: "7.2 s/vid L4", note: "LayerNorm-tuned CLIP ViT-L/14; statistically tied with #1 on SDFVD." },
    { name: "dfdet-clip", fam: "video", metric: "0.916 AUC", bar: 92, bench: "SDFVD face swaps", speed: "2.7 s/vid L4", note: "Fast CLIP video detector; lowest uncalibrated false alarms among top-3 video models." },
    { name: "xlsr-aasist-df", fam: "audio", metric: "0.0% EER", bar: 100, bench: "ASVspoof 2019 LA", speed: "29 ms/clip", note: "XLS-R 300M + AASIST with DF-track RawBoost augmentation for real-world codecs." },
    { name: "nes2net-x-itw", fam: "audio", metric: "0.1% EER", bar: 99, bench: "ASVspoof 2019 LA", speed: "42 ms/clip", note: "Nested Res2Net on XLS-R tuned for In-the-Wild cloned voices." },
    { name: "aasist-l", fam: "audio", metric: "1.4% EER", bar: 94, bench: "ASVspoof 2019 LA", speed: "13 ms/clip", note: "Ultra-lightweight 85K-param audio anti-spoofing model for real-time edge/CPU." },
    { name: "commfor", fam: "image", metric: "0.877 AUC", bar: 88, bench: "SDFVD face crops", speed: "18.9/s bf16", note: "ViT-S/16 trained on 2.7M Community Forensics images from modern generators." },
    { name: "rine", fam: "image", metric: "0.844 AUC", bar: 84, bench: "SDFVD face crops", speed: "227 ms/vid", note: "Multi-layer CLIP ViT-L/14 CLS probe; 0.0% uncalibrated FA on SDFVD crops." },
    { name: "univfd", fam: "image", metric: "0.818 AUC", bar: 82, bench: "SDFVD face crops", speed: "16.2/s bf16", note: "Frozen CLIP ViT-L/14 linear probe; ultra-fast generalization baseline." },
    { name: "person-anomaly", fam: "identity", metric: "0.989 / 0.914 AUC", bar: 99, bench: "SDFVD face / ASV voice", speed: "~10 KB JSON", note: "Multi-prototype face, voice, or joint audiovisual shield — trains in Browser Studio from real media only + honest 'unsure'." },
    { name: "id-voice + aasist", fam: "identity", metric: "1.9% SASV-EER", bar: 96, bench: "102,579 ASVspoof trials", speed: "real-time", note: "ECAPA-TDNN (0.8% SV-EER) fused with AASIST stops both human impostors & voice clones." },
    { name: "phys-voice", fam: "physics", metric: "0.752 / 0.790 AUC", bar: 79, bench: "ASVspoof (0 fakes in fit)", speed: "0.3% FAR@99", note: "Covariance-Adjusted Stouffer Z + Bonferroni anatomical guardrails; zero neural weights, honest 'unsure' in [0.85, 0.99)." },
    { name: "physdf", fam: "physics", metric: "0.752 AUC", bar: 75, bench: "ASVspoof + verified report", speed: "100% verified", note: "Unified physics forensic system + self-verifying Markdown/JSON reports; optional PhysicsGNN." },
    { name: "phys-lighting", fam: "physics", metric: "Honest 'unsure'", bar: 55, bench: "SDFVD + boundary ΔE_ab", speed: "CPU", note: "9-coeff SH lighting + face-boundary CIE Lab chromatic continuity; abstains honestly until domain-calibrated." },
    { name: "c2pa", fam: "provenance", metric: "1.000 AUC", bar: 100, bench: "Provenance Suite", speed: "3.1 ms CPU", note: "Cryptographic ES256 Content Credentials: catches post-signing tampering & honors signed AI declarations." },
    { name: "watermark-audio", fam: "provenance", metric: "1.000 AUC", bar: 100, bench: "AudioSeal Suite", speed: "16-bit decode", note: "Meta AudioSeal watermark detection & localized frame timeline — survives noise & telephony." },
    { name: "watermark-image", fam: "provenance", metric: "1.000 AUC", bar: 100, bench: "SD/SDXL/SVD Suite", speed: "11.6 ms CPU", note: "Bit-accurate DwtDctSvd invisible watermark decoder for Stable Diffusion & SVD." },
    { name: "metadata", fam: "provenance", metric: "1.000 AUC", bar: 100, bench: "Provenance Suite", speed: "3.9 ms CPU", note: "Detects A1111, ComfyUI, Midjourney, IPTC AI XMP, and track-length mismatches; never falsely vouches 'real'." },
    { name: "doc-pdf", fam: "document", metric: "1.000 AUC", bar: 100, bench: "80-PDF Forgery Suite", speed: "0.4 ms CPU", note: "Zero-C-dependency structural PDF analyzer catching incremental edits, ByteRange shadow attacks & overlay fonts." },
    { name: "img-localize", fam: "localization", metric: "0.973 Pixel AUC", bar: 97, bench: "Splice Mask Suite", speed: "19.0 ms CPU", note: "Texture-conditioned IRLS SRM + ELA + HF spectral heatmaps (1.000 image AUC) + detector attribution." },
    { name: "stablesyncnet", fam: "audiovisual", metric: "LAV-DF benchmark", bar: 86, bench: "Lip-sync mismatch", speed: "GPU", note: "LatentSync 401M lip-sync verifier (with syncnet & avad; full results in av_benchmark.md)." }
  ];

  function initModelExplorer() {
    var root = document.getElementById("fx-explorer");
    if (!root) return;
    var activeFam = "all";
    var query = "";
    var pills = root.querySelector("#fx-exp-pills");
    var search = root.querySelector("#fx-exp-search");
    var grid = root.querySelector("#fx-exp-grid");

    function render() {
      var q = query.trim().toLowerCase();
      var list = MODELS.filter(function (m) {
        var famOk = activeFam === "all" || m.fam === activeFam ||
          (activeFam === "docloc" && (m.fam === "document" || m.fam === "localization"));
        var qOk = !q || (m.name + " " + m.fam + " " + m.bench + " " + m.note).toLowerCase().indexOf(q) !== -1;
        return famOk && qOk;
      });

      if (!list.length) {
        grid.innerHTML = '<div style="grid-column:1/-1;color:var(--fx-ink-muted);padding:1rem;">No models match that filter. Try clearing the search or checking the full 41-model Leaderboard.</div>';
        return;
      }

      grid.innerHTML = list.map(function (m) {
        var loadName = m.name.split(" ")[0];
        var snippet = 'forensix.load("' + loadName + '").predict(media)';
        return '<div class="fx-model-card">' +
          '<div class="fx-model-top"><span class="fx-model-name">' + m.name + '</span><span class="fx-model-fam">' + m.fam + '</span></div>' +
          '<div class="fx-model-metric">' + m.metric + ' <span style="font-weight:500;font-size:0.75rem;color:var(--fx-ink-muted)">· ' + m.bench + '</span></div>' +
          '<div class="fx-bar-track"><div class="fx-bar-fill" style="width:' + m.bar + '%"></div></div>' +
          '<div class="fx-model-note">' + m.note + '</div>' +
          '<div class="fx-model-foot"><span>' + m.speed + '</span>' +
          '<button type="button" class="fx-mini-copy" data-copy="' + snippet.replace(/"/g, "&quot;") + '">Copy 1-liner</button></div>' +
          "</div>";
      }).join("");
    }

    pills.addEventListener("click", function (e) {
      var p = e.target.closest(".fx-pill");
      if (!p) return;
      activeFam = p.dataset.fam;
      pills.querySelectorAll(".fx-pill").forEach(function (x) { x.classList.toggle("is-active", x === p); });
      render();
    });

    search.addEventListener("input", function () {
      query = search.value;
      render();
    });

    grid.addEventListener("click", function (e) {
      var btn = e.target.closest(".fx-mini-copy");
      if (!btn) return;
      copyText(btn.dataset.copy, btn);
    });

    render();
  }

  /* -------------------------------------------------------------
   * 4. Role Mission Picker (Commitment & Unity)
   * ----------------------------------------------------------- */
  var ROLES = {
    individual: {
      headline: "Build your personal face + voice deepfake shield in 60 seconds",
      badge: "100% Private · Zero Uploads",
      steps: [
        "Open ForensiX Browser Studio (runs completely inside your browser tab on WebGPU or WASM).",
        "Click 'Record 5s (Webcam / Mic)' or drop real photos/clips to train a ~10 KB multi-prototype model.",
        "Drop any suspicious video or voice note to check it instantly — with honest 'unsure' alerts if borderline."
      ],
      stack: "person-anomaly (face + voice audiovisual) · Browser Studio",
      cmd: "python -m forensix.server && open http://localhost:8000/ui/studio/",
      ctaText: "Launch Browser Studio Now →",
      ctaHref: "studio/index.html"
    },
    kyc: {
      headline: "Stop selfie face-swaps & forged KYC bank statements on day one",
      badge: "Policy: kyc_strict",
      steps: [
        "Run gend-pe + multiface tracking on onboarding selfies and doc-pdf (0.4 ms) on uploaded PDF statements.",
        "Enroll customer identity via person-anomaly so replayed or swapped liveness checks fail immediately.",
        "Calibrate false alarms with split-conformal prediction and audit demographic fairness before launch."
      ],
      stack: "gend-pe · person-anomaly · doc-pdf · c2pa · kyc_strict",
      cmd: "python -m forensix.server --preload gend-pe doc-pdf c2pa --default-policy kyc_strict",
      ctaText: "Read Quickstart Guide →",
      ctaHref: "getting-started/"
    },
    fraud: {
      headline: "Catch live voice clones mid-call before a wire transfer clears",
      badge: "Policy: contact_center_fraud",
      steps: [
        "Stream live 16 kHz call audio over WS /v1/stream/audio with nes2net-x-itw + aasist-l.",
        "Fuse id-voice + aasist (1.9% SASV-EER across 102,579 trials) + phys-voice Stouffer Z corroboration.",
        "Trigger step-up authentication automatically on any spoof or 'unsure' escalation via signed webhooks."
      ],
      stack: "nes2net-x-itw · id-voice · aasist · phys-voice · WS /v1/stream/audio",
      cmd: "python -m forensix.server --preload nes2net-x-itw aasist id-voice phys-voice",
      ctaText: "Explore HTTP & WebSocket API →",
      ctaHref: "server/"
    },
    trust: {
      headline: "Automate EU AI Act Art. 50 labeling & stop synthetic abuse at scale",
      badge: "Policy: trust_and_safety",
      steps: [
        "Honor signed C2PA declarations with automatic label_ai actions while blocking undeclared fakes.",
        "Register perceptual soft-bindings (POST /v1/bindings) to recover stripped C2PA after WhatsApp/X re-uploads.",
        "Route ambiguous clips to the built-in SQLite HITL moderator queue (/v1/reviews) and autoscale on K8s/Cloud."
      ],
      stack: "c2pa · commfor · watermark-audio · soft_binding · trust_and_safety",
      cmd: "docker compose up -d --build",
      ctaText: "Deploy to AWS / GCP / Azure →",
      ctaHref: "cloud/"
    },
    newsroom: {
      headline: "Verify breaking media & export court-admissible signed dossiers",
      badge: "Policy: newsroom_verify",
      steps: [
        "Inspect C2PA tamper chains, metadata histories, and AudioSeal/SD watermarks in milliseconds.",
        "Generate pixel-level SRM+ELA splice heatmaps (img-localize) and self-verifying physdf reports.",
        "Export HMAC-SHA256 signed JSON-LD/HTML/Markdown forensic dossiers (POST /v1/dossier) for publication or court."
      ],
      stack: "c2pa · metadata · img-localize · physdf · POST /v1/dossier",
      cmd: "curl -F file=@tip.jpg -F models=c2pa,metadata,img-localize,commfor http://localhost:8000/v1/dossier",
      ctaText: "Explore Provenance & Dossiers →",
      ctaHref: "provenance/"
    }
  };

  function initRolePicker() {
    var root = document.getElementById("fx-roles");
    if (!root) return;
    var pills = root.querySelector("#fx-role-pills");
    var head = root.querySelector("#fx-role-head");
    var badge = root.querySelector("#fx-role-badge");
    var steps = root.querySelector("#fx-role-steps");
    var stack = root.querySelector("#fx-role-stack");
    var cmd = root.querySelector("#fx-role-cmd");
    var copyBtn = root.querySelector("#fx-role-copy");
    var cta = root.querySelector("#fx-role-cta");

    function render(key) {
      var r = ROLES[key];
      pills.querySelectorAll(".fx-pill").forEach(function (p) {
        p.classList.toggle("is-active", p.dataset.role === key);
      });
      head.textContent = r.headline;
      badge.textContent = r.badge;
      steps.innerHTML = r.steps.map(function (s, i) {
        return '<li><span class="fx-step-num">' + (i + 1) + '</span><span>' + s + "</span></li>";
      }).join("");
      stack.textContent = r.stack;
      cmd.textContent = r.cmd;
      cta.textContent = r.ctaText;
      cta.setAttribute("href", r.ctaHref);
    }

    pills.addEventListener("click", function (e) {
      var p = e.target.closest(".fx-pill");
      if (!p) return;
      render(p.dataset.role);
    });

    copyBtn.addEventListener("click", function () {
      copyText(cmd.textContent, copyBtn);
    });

    render("individual");
  }

  /* -------------------------------------------------------------
   * 5. Interactive UI Screenshot Showcase
   * ----------------------------------------------------------- */
  var SCREENS = [
    { key: "overview", img: "images/ui/overview.png", cap: "Live operations dashboard: throughput, verdicts, latency histograms, drift alerts, and active models at a glance." },
    { key: "test", img: "images/ui/test.png", cap: "Interactive forensic tester: drop any image, video, audio, or PDF to see detector scores, C2PA provenance, heatmaps, and policy verdicts." },
    { key: "leaderboard", img: "images/ui/leaderboard.png", cap: "Live 41-model leaderboard: all 12 commercially usable benchmarks with 95% bootstrap/Wilson intervals served straight from results/." },
    { key: "calibration", img: "images/ui/calibration.png", cap: "One-click calibration jobs: lock in your exact false-alarm budget with split-conformal coverage guarantees and before/after plots." },
    { key: "fairness", img: "images/ui/fairness.png", cap: "NIST-style demographic fairness audits: false-alarm rates by skin tone, age, and gender with confidence intervals and significance tests." },
    { key: "models", img: "images/ui/models.png", cap: "Live model registry: inspect licenses, memory footprint, and load/unload any of the 41 models without restarting." }
  ];

  function initShowcase() {
    var root = document.getElementById("fx-showcase");
    if (!root) return;
    var pills = root.querySelector("#fx-ui-pills");
    var img = root.querySelector("#fx-ui-img");
    var cap = root.querySelector("#fx-ui-cap");

    function show(key) {
      var s = SCREENS.find(function (x) { return x.key === key; }) || SCREENS[0];
      pills.querySelectorAll(".fx-pill").forEach(function (p) {
        p.classList.toggle("is-active", p.dataset.ui === s.key);
      });
      img.src = s.img;
      img.alt = s.cap;
      cap.textContent = s.cap;
    }

    pills.addEventListener("click", function (e) {
      var p = e.target.closest(".fx-pill");
      if (!p) return;
      show(p.dataset.ui);
    });

    show("overview");
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(initAll);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
