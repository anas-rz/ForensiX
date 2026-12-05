---
title: ForensiX — Open-Source Multimedia Forensics & Deepfake Defense
hide:
  - navigation
  - toc
---

<div class="fx-landing">

<!-- ==================== 1. EDITORIAL HERO + FORENSIC ARTIFACT ==================== -->
<section class="fx-hero">
  <div class="fx-hero-grid">
    <div>
      <div class="fx-kicker">
        <span class="fx-live-dot" aria-hidden="true"></span>
        41 Models · 10 Families · 12 Benchmarks · MIT Open Source
      </div>
      <h1>Verify truth <span class="fx-serif">before</span> a deepfake costs you everything.</h1>
      <p class="fx-hero-lead">
        From a <strong>5-second browser shield</strong> to an <strong>audit-ready forensic API</strong> on your own cloud.
        Zero per-call SaaS tax. Zero biometric data egress. <strong>Zero chance-based guesses</strong> — when evidence is ambiguous, ForensiX tells you <code>unsure</code> and exactly why.
      </p>
      <div class="fx-cta-row">
        <a class="fx-btn fx-btn-primary" href="studio/index.html">Launch Browser Studio →</a>
        <a class="fx-btn fx-btn-secondary" href="https://colab.research.google.com/github/anas-rz/ForensiX/blob/main/notebooks/ForensiX_Get_Started.ipynb" target="_blank" rel="noopener">Try in Colab</a>
        <a class="fx-btn fx-btn-ghost" href="reference/leaderboard/">Leaderboard</a>
      </div>
    </div>

    <div class="fx-artifact" aria-label="Live 3-tier forensic verification preview">
      <div class="fx-artifact-bar">
        <div class="fx-dots"><span></span><span></span><span></span></div>
        <span>forensix · 3-tier forensic verdict</span>
      </div>
      <div class="fx-artifact-body">
        <div class="fx-art-row">
          <div>
            <div class="fx-art-tier">Tier 1 · Cryptographic Provenance</div>
            <div class="fx-art-name">c2pa · soft-binding · audioseal</div>
          </div>
          <span class="fx-art-pill ok">ES256 Verified</span>
        </div>
        <div class="fx-art-row">
          <div>
            <div class="fx-art-tier">Tier 2 · Calibrated Detection &amp; ID</div>
            <div class="fx-art-name">gend-pe · nes2net-x · person-anomaly</div>
          </div>
          <span class="fx-art-pill bad">Spoof 0.97</span>
        </div>
        <div class="fx-art-row">
          <div>
            <div class="fx-art-tier">Tier 3 · Physics &amp; Abstention</div>
            <div class="fx-art-name">phys-voice Stouffer Z · img-localize</div>
          </div>
          <span class="fx-art-pill warn">Honest 'unsure'</span>
        </div>
        <div class="fx-art-footer">
          <span>HMAC-SHA256 Signed Dossier</span>
          <span style="color:#34d399;">0 bytes uploaded</span>
        </div>
      </div>
    </div>
  </div>

  <div class="fx-ribbon">
    <div class="fx-ribbon-item">
      <div class="fx-ribbon-num">41</div>
      <div class="fx-ribbon-label">Commercially clean models across 10 forensic families</div>
    </div>
    <div class="fx-ribbon-item">
      <div class="fx-ribbon-num">0.0%</div>
      <div class="fx-ribbon-label">Speech EER on an ASVspoof 2019 LA subset</div>
    </div>
    <div class="fx-ribbon-item">
      <div class="fx-ribbon-num">0.989</div>
      <div class="fx-ribbon-label">Per-person face AUC trained on real media alone</div>
    </div>
    <div class="fx-ribbon-item">
      <div class="fx-ribbon-num">0.4 ms</div>
      <div class="fx-ribbon-label">PDF structural forgery check (1.000 AUC on our 80-file suite)</div>
    </div>
    <div class="fx-ribbon-item">
      <div class="fx-ribbon-num">$0</div>
      <div class="fx-ribbon-label">License fee, per-call API tax &amp; data egress</div>
    </div>
  </div>
</section>

<!-- ==================== 2. INTERACTIVE 3-TIER VERDICT INSPECTOR ==================== -->
<section class="fx-section fx-reveal" id="fx-sim">
  <div class="fx-head">
    <div class="fx-kicker">Interactive inspector · Policy simulator</div>
    <h2>Decisions you can <span class="fx-serif">defend</span>, with the evidence attached.</h2>
    <p>Select a real-world attack and toggle policy presets. Watch how ForensiX layers cryptographic proof, calibrated neural detectors, and physics — and explicitly abstains whenever the evidence isn't conclusive.</p>
  </div>

  <div class="fx-window">
    <div class="fx-window-bar">
      <div class="fx-window-dots"><span></span><span></span><span></span></div>
      <span>forensix.policy.evaluate_policy() · live simulator</span>
      <span>5 presets</span>
    </div>
    <div class="fx-window-body">
      <div class="fx-track" id="fx-sim-policies" role="group" aria-label="Policy preset">
        <button type="button" class="fx-pill is-active" data-policy="default">default</button>
        <button type="button" class="fx-pill" data-policy="kyc_strict">kyc_strict</button>
        <button type="button" class="fx-pill" data-policy="contact_center_fraud">contact_center_fraud</button>
        <button type="button" class="fx-pill" data-policy="newsroom_verify">newsroom_verify</button>
        <button type="button" class="fx-pill" data-policy="trust_and_safety">trust_and_safety</button>
      </div>

      <div class="fx-sim-layout">
        <div class="fx-scenario-list" id="fx-sim-scenarios"></div>

        <div class="fx-inspector">
          <div class="fx-verdict-top">
            <span id="fx-sim-action" class="fx-badge fx-badge-fake">BLOCK · verdict=fake</span>
            <span id="fx-sim-meta" style="font-family:var(--fx-mono);font-size:0.72rem;color:var(--fx-ink-3);"></span>
          </div>
          <div class="fx-sim-signals" id="fx-sim-signals"></div>
          <div class="fx-reason-box" id="fx-sim-reason"></div>
          <div class="fx-code-bar">
            <code id="fx-sim-cmd"></code>
            <button type="button" class="fx-copy-btn" id="fx-sim-copy">Copy</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 3. HORMOZI VALUE EQUATION & GRAND SLAM VALUE STACK ==================== -->
<section class="fx-section fx-reveal" id="fx-calc">
  <div class="fx-head">
    <div class="fx-kicker">Own your stack · No per-call fees</div>
    <h2>Own the entire stack for <span class="fx-serif">$0</span> in license fees.</h2>
    <p>Commercial deepfake APIs tax every file you check and hold custody of sensitive biometrics. Estimate your annual savings and see every forensic capability included out of the box.</p>
  </div>

  <div class="fx-card">
    <div class="fx-calc-grid">
      <div>
        <div class="fx-slider-group">
          <div class="fx-slider-label">
            <span>Monthly media checks</span>
            <span id="fx-vol-out" class="fx-slider-val">250,000 / mo</span>
          </div>
          <input id="fx-vol" class="fx-slider" aria-label="Monthly media checks" type="range" min="10" max="2000" step="10" value="250">
        </div>

        <div class="fx-slider-group">
          <div class="fx-slider-label">
            <span>Typical commercial API rate</span>
            <span id="fx-price-out" class="fx-slider-val">$0.025 / check</span>
          </div>
          <input id="fx-price" class="fx-slider" aria-label="Typical commercial API rate" type="range" min="5" max="80" step="5" value="25">
        </div>

        <div class="fx-equation-card">
          <strong>What you get:</strong> images, video, voice, live calls and PDFs covered;
          95% confidence intervals and calibrated thresholds you set yourself;
          running in 30 seconds from the CLI, or one command to your own cloud.
        </div>
      </div>

      <div class="fx-roi-grid">
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Typical SaaS Spend</div>
          <div class="fx-roi-value" id="fx-saas-yr">$75,000/yr</div>
          <div class="fx-roi-sub">Recurring per-call tax + third-party custody</div>
        </div>
        <div class="fx-roi-card is-hero">
          <div class="fx-roi-kicker">License Cost Saved</div>
          <div class="fx-roi-value" id="fx-save-yr">$75,000/yr</div>
          <div class="fx-roi-sub">MIT open-source · pay only your own compute</div>
        </div>
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Build Time Collapsed</div>
          <div class="fx-roi-value" id="fx-time-saved">4–6 mos</div>
          <div class="fx-roi-sub">Skip repo stitching, legal audits &amp; cloud IaC</div>
        </div>
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Biometric Egress</div>
          <div class="fx-roi-value" id="fx-egress">0 bytes</div>
          <div class="fx-roi-sub">Air-gapped K8s, local GPU, or 1 browser tab</div>
        </div>
      </div>
    </div>

    <div class="fx-stack-grid">
      <div class="fx-stack-item">
        <div class="fx-stack-num">01</div>
        <div class="fx-stack-title">41 Models Behind One API</div>
        <p class="fx-stack-body">Image, video, audio, audiovisual, identity, physics, localization, PDF, and provenance behind <code>forensix.load(name).predict(media)</code> with decode-once caching and <code>bf16</code> batching.</p>
        <div class="fx-stack-meta">Included · Commercially vetted</div>
      </div>
      <div class="fx-stack-item">
        <div class="fx-stack-num">02</div>
        <div class="fx-stack-title">Browser Studio (Zero Upload)</div>
        <p class="fx-stack-body">Record 5 seconds on webcam/mic to train a ~10 KB multi-prototype face, voice, or joint audiovisual shield directly in WebGPU/WASM — with optional contrastive refinement.</p>
        <div class="fx-stack-meta">0.989 face AUC · 0.914 voice AUC</div>
      </div>
      <div class="fx-stack-item">
        <div class="fx-stack-num">03</div>
        <div class="fx-stack-title">Zero-Fake Physics Forensics</div>
        <p class="fx-stack-body">Covariance-Adjusted Stouffer Z + Bonferroni anatomical guardrails calibrated on 6,328 real voices, face-boundary CIE Lab continuity, and self-verifying <code>physdf</code> reports.</p>
        <div class="fx-stack-meta">0.752 packaged · 0.790 in-domain AUC</div>
      </div>
      <div class="fx-stack-item">
        <div class="fx-stack-num">04</div>
        <div class="fx-stack-title">Signed Dossiers &amp; Soft-Binding</div>
        <p class="fx-stack-body">Export HMAC-SHA256 signed JSON-LD/HTML/Markdown dossiers and recover stripped C2PA credentials after WhatsApp/social compression via robust perceptual hashing.</p>
        <div class="fx-stack-meta">C2PA · EU AI Act Art. 50 aligned</div>
      </div>
      <div class="fx-stack-item">
        <div class="fx-stack-num">05</div>
        <div class="fx-stack-title">Live Streams, PDFs &amp; Heatmaps</div>
        <p class="fx-stack-body">Screen live calls over <code>WS /v1/stream/*</code>, catch forged bank-statement PDFs in 0.4 ms (<code>doc-pdf</code>), and pinpoint spliced regions in 19 ms (<code>img-localize</code>).</p>
        <div class="fx-stack-meta">1.000 PDF AUC · 0.973 pixel AUC</div>
      </div>
      <div class="fx-stack-item">
        <div class="fx-stack-num">06</div>
        <div class="fx-stack-title">Production Ops &amp; Compliance</div>
        <p class="fx-stack-body">Multi-key RBAC, SSRF-safe URL/S3/GCS ingestion, HMAC webhooks, HITL review queue, split-conformal calibration, NIST-style fairness audits, and 1-command AWS/GCP/Azure deploys.</p>
        <div class="fx-stack-meta">Docker · Kubernetes · Prometheus</div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 4. LIVE 41-MODEL BENCHMARK EXPLORER ==================== -->
<section class="fx-section fx-reveal" id="fx-explorer">
  <a id="status-at-a-glance"></a>
  <div class="fx-head">
    <div class="fx-kicker">Verified Proof · 12 Reproducible Benchmarks</div>
    <h2>Every number recomputed. <span class="fx-serif">Nothing</span> typed by hand.</h2>
    <p>Filter across modalities or search any model. Every metric is generated programmatically from raw scores in <code>results/</code> — inspect full 95% confidence intervals on the <a href="reference/leaderboard/">41-Model Leaderboard</a>.</p>
  </div>

  <div class="fx-card">
    <div class="fx-explorer-bar">
      <div class="fx-track" id="fx-exp-pills" style="margin-bottom:0">
        <button type="button" class="fx-pill is-active" data-fam="all">All</button>
        <button type="button" class="fx-pill" data-fam="video">Video</button>
        <button type="button" class="fx-pill" data-fam="audio">Audio</button>
        <button type="button" class="fx-pill" data-fam="image">Image</button>
        <button type="button" class="fx-pill" data-fam="identity">Identity</button>
        <button type="button" class="fx-pill" data-fam="physics">Physics</button>
        <button type="button" class="fx-pill" data-fam="provenance">Provenance</button>
        <button type="button" class="fx-pill" data-fam="docloc">PDF &amp; Heatmaps</button>
        <button type="button" class="fx-pill" data-fam="audiovisual">Audio-Visual</button>
      </div>
      <input type="search" id="fx-exp-search" class="fx-search" aria-label="Search models" placeholder="Search model, dataset, or metric…">
    </div>

    <div class="fx-model-grid" id="fx-exp-grid"></div>
  </div>
</section>

<!-- ==================== 5. FOUR ARCHITECTURAL GUARANTEES ==================== -->
<section class="fx-section fx-reveal">
  <div class="fx-head">
    <div class="fx-kicker">Honest by design</div>
    <h2>Four guarantees no black-box vendor offers.</h2>
    <p>Real forensic authority comes from publishing limits as loudly as breakthroughs.</p>
  </div>

  <div class="fx-guarantees">
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">01</div>
      <h3>Zero Chance-Based Verdicts</h3>
      <p>Uncalibrated provisional physics checks, borderline identity matches, partial-frame edits, and ambiguous conformal sets explicitly output <code>verdict="unsure"</code> with a plain-English reason and route straight to human review.</p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">02</div>
      <h3>Zero Hand-Typed Claims</h3>
      <p>Every AUC, EER, and false-alarm rate is recomputed by <code>scripts/build_leaderboard.py</code> with 95% confidence intervals — including negative results like <code>gend-pe</code>'s 24.5% pre-calibration FAR and video physics abstaining on face swaps.</p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">03</div>
      <h3>Zero Non-Commercial Weight Traps</h3>
      <p>Research-only checkpoints are excluded so legal review never blocks shipping. Every bundled weight is documented model-by-model in the <a href="guides/licensing/">Licensing &amp; Compliance Guide</a>.</p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">04</div>
      <h3>Zero-Cost Risk Reversal</h3>
      <p>Keep our MIT code, free Colab sandbox, zero-upload Browser Studio, and vendor-neutral <a href="guides/buyers-checklist/">Buyer's Checklist</a> to audit <em>any</em> vendor — even if you never deploy ForensiX.</p>
    </div>
  </div>
</section>

<!-- ==================== 6. INTERACTIVE ROLE PLAYBOOK ==================== -->
<section class="fx-section fx-reveal" id="fx-roles">
  <div class="fx-head">
    <div class="fx-kicker">Tailored Playbooks · Start in 60 Seconds</div>
    <h2>Built for <span class="fx-serif">defenders</span> at every scale.</h2>
    <p>Choose your mission to get your recommended model stack, 3-step launch plan, and copy-ready command.</p>
  </div>

  <div class="fx-card">
    <div class="fx-track" id="fx-role-pills">
      <button type="button" class="fx-pill is-active" data-role="individual">Individual / Creator</button>
      <button type="button" class="fx-pill" data-role="kyc">KYC &amp; Fintech</button>
      <button type="button" class="fx-pill" data-role="fraud">Contact Center</button>
      <button type="button" class="fx-pill" data-role="trust">Trust &amp; Safety</button>
      <button type="button" class="fx-pill" data-role="newsroom">Newsroom &amp; Legal</button>
    </div>

    <div class="fx-role-panel">
      <div>
        <span id="fx-role-badge" class="fx-badge fx-badge-real" style="margin-bottom:10px;"></span>
        <h3 id="fx-role-head" style="margin:0.2rem 0 0.4rem;font-size:1.22rem;font-weight:780;letter-spacing:-0.02em;color:var(--fx-ink);"></h3>
        <ul class="fx-steps-list" id="fx-role-steps"></ul>
      </div>

      <div class="fx-inspector">
        <div class="fx-roi-kicker">Recommended Stack</div>
        <div id="fx-role-stack" style="font-family:var(--fx-mono);font-size:0.79rem;font-weight:650;margin:6px 0 12px;color:var(--fx-ink);"></div>
        <div class="fx-code-bar" style="margin-top:0">
          <code id="fx-role-cmd"></code>
          <button type="button" class="fx-copy-btn" id="fx-role-copy">Copy</button>
        </div>
        <div style="margin-top:1.1rem;">
          <a id="fx-role-cta" class="fx-btn fx-btn-primary" href="studio/index.html" style="width:100%;">Launch Browser Studio →</a>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 6b. FORENSIX SHIELD BROWSER EXTENSION ==================== -->
<section class="fx-section fx-reveal" id="fx-shield">
  <div class="fx-head">
    <div class="fx-kicker">New · ForensiX Shield browser extension</div>
    <h2>A second opinion on <span class="fx-serif">any</span> image or voice note.</h2>
    <p>That viral photo in your feed. The urgent voice note from "your boss". Right-click it in Chrome, Edge or Brave and ForensiX checks it on your own device in about a second. No account, no server, no upload.</p>
  </div>

  <div class="fx-card">
    <div class="fx-shield-grid">
      <div class="fx-shield-copy">
        <ul class="fx-steps-list" style="margin-top:0 !important;">
          <li><span class="fx-step-num">1</span><span><strong>What the file says about itself.</strong> C2PA Content Credentials, IPTC "AI-generated" declarations, and the tags left by Stable Diffusion, Midjourney, DALL-E, Firefly, Sora, Suno, Udio and ElevenLabs.</span></li>
          <li><span class="fx-step-num">2</span><span><strong>What the pixels and the sound say.</strong> <code>commfor-224</code> and <code>safe</code> for images and video frames, the 644 KB <code>aasist-l</code> for voices, all in ONNX Runtime Web (WebGPU or WASM).</span></li>
          <li><span class="fx-step-num">3</span><span><strong>Corroboration.</strong> Voice physics, SRM+ELA pixel heatmaps, and your own personal shield from <a href="guides/studio/">Browser Studio</a>. When detectors disagree, it says <strong>Unsure</strong> and tells you why.</span></li>
        </ul>

        <div class="fx-shield-stats">
          <div class="fx-roi-card">
            <div class="fx-roi-kicker">Real face photos</div>
            <div class="fx-roi-value">0 / 200</div>
            <div class="fx-roi-sub">wrongly flagged (FairFace)</div>
          </div>
          <div class="fx-roi-card">
            <div class="fx-roi-kicker">AI images</div>
            <div class="fx-roi-value">91%</div>
            <div class="fx-roi-sub">flagged, none called real (Stable Diffusion, ELSA)</div>
          </div>
          <div class="fx-roi-card">
            <div class="fx-roi-kicker">Cloned voices</div>
            <div class="fx-roi-value">88%</div>
            <div class="fx-roi-sub">flagged, 1% of real voices wrongly (ASVspoof)</div>
          </div>
          <div class="fx-roi-card">
            <div class="fx-roi-kicker">Speed</div>
            <div class="fx-roi-value">1 s</div>
            <div class="fx-roi-sub">per image on a laptop CPU</div>
          </div>
        </div>

        <p class="fx-shield-note">Measured on about 950 real-world files with the real extension in Chrome; browser scores match the Python models to within 0.01. <strong>Limits:</strong> it does not catch face-swap videos yet (use <code>gend-pe</code> on the server), and its voice model can flag real speech from audiobooks, old recordings or noisy rooms.</p>

        <div class="fx-code-bar">
          <code>python -m forensix.export --bundle extension/models --with-identity --fetch-ort extension/vendor/ort</code>
        </div>
        <div class="fx-cta-row" style="margin-top:1rem;">
          <a class="fx-btn fx-btn-primary" href="https://github.com/anas-rz/ForensiX/tree/main/extension">Install ForensiX Shield →</a>
        </div>
      </div>

      <div class="fx-shield-shots">
        <figure>
          <img src="images/extension/ai-image.webp" width="840" height="1830" alt="ForensiX Shield flags a Stable Diffusion image as likely AI-generated: commfor-224 100% fake, safe 97.8% fake" loading="lazy">
          <figcaption>AI image: flagged</figcaption>
        </figure>
        <figure>
          <img src="images/extension/real-photo.webp" width="840" height="1690" alt="ForensiX Shield finds no synthetic artifacts in NASA's 1969 portrait of Neil Armstrong" loading="lazy">
          <figcaption>Real photo: passes</figcaption>
        </figure>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 7. WEB CONSOLE SHOWCASE (MACOS WINDOW) ==================== -->
<section class="fx-section fx-reveal" id="fx-showcase">
  <div class="fx-head">
    <div class="fx-kicker">Included Interface · Web Manager</div>
    <h2>Every workflow in one <span class="fx-serif">refined</span> console.</h2>
    <p>Test files, compare benchmarks, run conformal calibration jobs, audit demographic fairness, and monitor live traffic without touching YAML.</p>
  </div>

  <div style="text-align:center;">
    <div class="fx-track" id="fx-ui-pills">
      <button type="button" class="fx-pill is-active" data-ui="overview">Overview</button>
      <button type="button" class="fx-pill" data-ui="test">Live Tester</button>
      <button type="button" class="fx-pill" data-ui="leaderboard">Leaderboard</button>
      <button type="button" class="fx-pill" data-ui="calibration">Calibration</button>
      <button type="button" class="fx-pill" data-ui="fairness">Fairness</button>
      <button type="button" class="fx-pill" data-ui="models">Models</button>
    </div>
  </div>

  <div class="fx-window">
    <div class="fx-window-bar">
      <div class="fx-window-dots"><span></span><span></span><span></span></div>
      <span id="fx-ui-url">forensix.local/ui/</span>
      <span>MIT · self-hosted</span>
    </div>
    <img id="fx-ui-img" class="fx-showcase-img" src="images/ui/overview.png" width="1440" height="1340" alt="ForensiX web manager overview dashboard">
    <div id="fx-ui-cap" class="fx-showcase-cap"></div>
  </div>
</section>

<!-- ==================== 8. ARCHITECTURE & LIFECYCLE ==================== -->
<section class="fx-section fx-reveal">
  <div class="fx-head">
    <div class="fx-kicker">System Architecture</div>
    <h2>One unified engine, from laptop to cloud.</h2>
    <p>Python SDK, REST HTTP, WebSocket streaming, Web Manager, and Browser Studio share a single calibrated forensic pipeline.</p>
  </div>

  <div class="fx-card" style="display:flex;flex-direction:column;gap:2rem;">
    <!-- #only-light / #only-dark: Material shows the one matching the site's light/dark toggle -->
    <div>
      <img alt="ForensiX architecture diagram" src="images/diagrams/architecture-light.svg#only-light" width="960" height="640" style="width:100%;height:auto">
      <img alt="ForensiX architecture diagram" src="images/diagrams/architecture-dark.svg#only-dark" width="960" height="640" style="width:100%;height:auto">
    </div>
    <div>
      <img alt="ForensiX data-to-production lifecycle diagram" src="images/diagrams/lifecycle-light.svg#only-light" width="960" height="330" style="width:100%;height:auto">
      <img alt="ForensiX data-to-production lifecycle diagram" src="images/diagrams/lifecycle-dark.svg#only-dark" width="960" height="330" style="width:100%;height:auto">
    </div>
  </div>
</section>

<!-- ==================== 9. CLEAN GUIDE DIRECTORY ==================== -->
<section class="fx-section fx-reveal">
  <a id="guides"></a>
  <div class="fx-head">
    <div class="fx-kicker">Documentation Directory</div>
    <h2>Go deeper wherever you need.</h2>
    <p>Everything from 2-minute installation to air-gapped Kubernetes, LoRA fine-tuning, and compliance due diligence.</p>
  </div>

  <div class="fx-directory">
    <a class="fx-dir-card" href="getting-started/">
      <div class="fx-dir-title">Quickstart &amp; Installation →</div>
      <div class="fx-dir-desc">Install, score your first file, and launch the API &amp; Web Manager in 10 minutes.</div>
    </a>
    <a class="fx-dir-card" href="https://github.com/anas-rz/ForensiX/tree/main/extension">
      <div class="fx-dir-title">ForensiX Shield Browser Extension →</div>
      <div class="fx-dir-desc">Right-click any image, video or voice note on a website and check it on your own device.</div>
    </a>
    <a class="fx-dir-card" href="guides/studio/">
      <div class="fx-dir-title">Browser Studio &amp; Per-Person Models →</div>
      <div class="fx-dir-desc">Enroll a person's face, voice, or both on-device with zero media uploaded.</div>
    </a>
    <a class="fx-dir-card" href="reference/leaderboard/">
      <div class="fx-dir-title">41-Model Leaderboard &amp; Reference →</div>
      <div class="fx-dir-desc">12 commercially usable benchmarks with 95% CIs, timing, and parity checks.</div>
    </a>
    <a class="fx-dir-card" href="calibration/">
      <div class="fx-dir-title">Calibration &amp; LoRA Fine-Tuning →</div>
      <div class="fx-dir-desc">Split-conformal false-alarm budgets and parameter-efficient domain adaptation.</div>
    </a>
    <a class="fx-dir-card" href="provenance/">
      <div class="fx-dir-title">Provenance, Physics &amp; Dossiers →</div>
      <div class="fx-dir-desc">C2PA credentials, soft-binding hashes, watermarks, Stouffer Z physics &amp; signed reports.</div>
    </a>
    <a class="fx-dir-card" href="server/">
      <div class="fx-dir-title">HTTP, WebSockets &amp; Cloud Deploy →</div>
      <div class="fx-dir-desc">Production FastAPI server, streaming endpoints, RBAC, and 1-command AWS/GCP/Azure.</div>
    </a>
    <a class="fx-dir-card" href="fairness/">
      <div class="fx-dir-title">Fairness Audits &amp; Governance →</div>
      <div class="fx-dir-desc">NIST-style demographic false-alarm reporting with confidence intervals and tests.</div>
    </a>
    <a class="fx-dir-card" href="guides/buyers-checklist/">
      <div class="fx-dir-title">Vendor-Neutral Buyer's Checklist →</div>
      <div class="fx-dir-desc">Free procurement scorecard to evaluate any deepfake detection vendor rigorously.</div>
    </a>
    <a class="fx-dir-card" href="guides/licensing/">
      <div class="fx-dir-title">Licensing &amp; Commercial Safety →</div>
      <div class="fx-dir-desc">Model-by-model license table, C2PA, and EU AI Act Art. 50 readiness.</div>
    </a>
  </div>
</section>

<!-- ==================== 9b. HONEST COMPARISON ==================== -->
<section class="fx-section fx-reveal" id="fx-compare">
  <div class="fx-head">
    <div class="fx-kicker">Every detector decays</div>
    <h2>The question isn't which detector is perfect. It's which one <span class="fx-serif">knows</span> when it isn't.</h2>
    <p>On deepfakes that circulated in 2024, open-source detectors lost 45–50% of their benchmark AUC, and the best commercial detector reached about 82% accuracy, short of trained analysts (<a href="https://arxiv.org/abs/2503.02857" target="_blank" rel="noopener">Deepfake-Eval-2024</a>). ForensiX is built for that reality: it tells you how far each input is from its training data, and it retrains every week behind gates.</p>
  </div>

  <div class="fx-guarantees">
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">01</div>
      <h3>Probability-aware voices</h3>
      <p>Train an SNGP or Bayesian head from <a href="https://github.com/anas-rz/keras-proba" target="_blank" rel="noopener">keras-proba</a> on any voice detector. You get a calibrated probability, a conformal prediction set, and a distance p-value that grows away from the training data. <a href="guides/probabilistic/">Guide</a></p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">02</div>
      <h3>Monitored on every call</h3>
      <p>Statistical media features and the detector's own embedding are compared with the model's reference, so each result says whether the input is unlike the training data. No labels needed. <a href="guides/lifecycle/">Guide</a></p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">03</div>
      <h3>Adapts weekly, safely</h3>
      <p>Drift tests, replay fine-tuning, golden-set gates, Hugging Face versions and one-call rollback. The first run needs no labels: it calibrates on replay data and publishes v1.</p>
    </div>
    <div class="fx-guarantee">
      <div class="fx-guarantee-num">04</div>
      <h3>Yours to inspect</h3>
      <p>MIT code, commercially vetted weights, and benchmarks recomputed from raw files with confidence intervals. It runs on your hardware or in the browser, so no media leaves your control.</p>
    </div>
  </div>

  <div class="fx-card fx-compare-card">
    <div class="fx-compare-scroll">
    <table class="fx-compare">
      <caption>How ForensiX compares, based on vendors' public pages and press coverage (December 2026). Check current terms before buying.</caption>
      <thead>
        <tr><th scope="col"></th><th scope="col">ForensiX</th><th scope="col">Hosted APIs<br><small>e.g. Reality Defender, Hive</small></th><th scope="col">Enterprise platforms<br><small>e.g. Sensity, Intel FakeCatcher</small></th><th scope="col">Research code<br><small>incl. TrueMedia.org release</small></th></tr>
      </thead>
      <tbody>
        <tr><th scope="row">Where media goes</th><td>Nowhere: your servers, air-gapped, or the browser</td><td>Uploaded to the vendor</td><td>Sensity: cloud or on-premise</td><td>Your hardware</td></tr>
        <tr><th scope="row">Price</th><td>$0 license (MIT) + your compute</td><td>Usage-based; free tiers are limited (Reality Defender: 50 image scans a month)</td><td>Quoted</td><td>Free</td></tr>
        <tr><th scope="row">Modalities</th><td>Image, video, audio, AV sync, identity, documents, provenance</td><td>Image, video, audio (+ text at Reality Defender)</td><td>Sensity: video, image, audio. FakeCatcher: video</td><td>Usually one per repository</td></tr>
        <tr><th scope="row">Retrain on your data</th><td>Built in, gated, versioned</td><td>Vendor's schedule</td><td>Not publicly documented</td><td>Do it yourself</td></tr>
        <tr><th scope="row">Says when it's out of its depth</th><td>Per prediction: conformal set, distance p-values, <code>unsure</code> + reason</td><td>Not publicly documented</td><td>Sensity: reports beyond yes/no</td><td>Rarely</td></tr>
        <tr><th scope="row">Weights you can use commercially</th><td>Every bundled weight vetted</td><td>Via contract</td><td>Via contract</td><td>Often non-commercial</td></tr>
        <tr><th scope="row">Benchmarks</th><td>Recomputed from raw files, with CIs and negative results</td><td>Mostly vendor-reported</td><td>Vendor-reported</td><td>Academic datasets</td></tr>
      </tbody>
    </table>
    </div>
    <p class="fx-shield-note"><strong>Where they're ahead:</strong> a managed service with support and an SLA, and large proprietary collections of real-world fakes. That is likely why the best commercial detector beat fine-tuned open models on Deepfake-Eval-2024. If you need a contract more than control, buy one. Our free <a href="guides/buyers-checklist/">Buyer's Checklist</a> helps you test any vendor on your own media.</p>
  </div>
</section>

<!-- ==================== 10. FINAL UNITY CTA ==================== -->
<section class="fx-section fx-reveal">
  <div class="fx-unity">
    <div class="fx-kicker">Open Defense · Built Together</div>
    <h2>Defending truth shouldn't require a <span class="fx-serif">$250K</span> contract.</h2>
    <p>Protect your own face and voice in five seconds, or defend millions of users in production — start free today and help keep digital media trustworthy.</p>
    <div class="fx-cta-row">
      <a class="fx-btn fx-btn-primary" href="studio/index.html">Launch Browser Studio →</a>
      <a class="fx-btn fx-btn-secondary" href="getting-started/">Read 10-Minute Quickstart</a>
      <a class="fx-btn fx-btn-ghost" href="https://github.com/anas-rz/ForensiX" target="_blank" rel="noopener">★ Star on GitHub</a>
    </div>
  </div>
</section>

</div>
