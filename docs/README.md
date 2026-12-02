---
title: ForensiX — Open-Source Multimedia Forensics & Deepfake Defense
hide:
  - navigation
  - toc
---

<div class="fx-landing">

<!-- ==================== 1. HERO (Dream Outcome + Reciprocity + Social Proof) ==================== -->
<section class="fx-hero">
  <div class="fx-eyebrow">
    <span class="fx-pulse-dot" aria-hidden="true"></span>
    41 Commercially Clean Models · 10 Families · 12 Reproducible Benchmarks · $0 MIT License
  </div>
  <h1>Stop deepfakes, voice clones &amp; forged documents <span class="fx-gradient-text">before they cost you.</span></h1>
  <p class="fx-hero-sub">
    Go from a <strong>5-second browser check</strong> to a <strong>court-admissible, autoscaled forensic API</strong> on your own hardware or cloud.
    Zero per-call SaaS tax. Zero biometric data leaving your servers. <strong>Zero chance-based guesses</strong> — if ForensiX isn't sure, it tells you <code>unsure</code> and why.
  </p>

  <div class="fx-cta-row">
    <a class="fx-btn fx-btn-primary" href="studio/index.html">Launch Browser Studio Free (Zero Upload) →</a>
    <a class="fx-btn fx-btn-secondary" href="https://colab.research.google.com/github/anas-rz/ForensiX/blob/main/notebooks/ForensiX_Get_Started.ipynb" target="_blank" rel="noopener">Run in Colab (0s Install)</a>
    <a class="fx-btn fx-btn-ghost" href="reference/leaderboard/">See All 41 Models &amp; 95% CIs</a>
  </div>

  <div class="fx-stats-grid">
    <div class="fx-stat">
      <div class="fx-stat-num">41</div>
      <div class="fx-stat-label">Commercially safe models across 10 forensic families</div>
    </div>
    <div class="fx-stat">
      <div class="fx-stat-num">0.0%</div>
      <div class="fx-stat-label">Best speech EER on ASVspoof 2019 LA (<code>xlsr-aasist-df</code>)</div>
    </div>
    <div class="fx-stat">
      <div class="fx-stat-num">0.989</div>
      <div class="fx-stat-label">Per-person face AUC from real media only (53 people)</div>
    </div>
    <div class="fx-stat">
      <div class="fx-stat-num">0.4 ms</div>
      <div class="fx-stat-label">KYC PDF forgery detection (1.000 AUC, 5 attack classes)</div>
    </div>
    <div class="fx-stat">
      <div class="fx-stat-num">$0</div>
      <div class="fx-stat-label">License fee, per-call tax &amp; biometric data egress</div>
    </div>
  </div>
</section>

<!-- ==================== 2. INTERACTIVE POLICY & ZERO-CHANCE SIMULATOR ==================== -->
<section class="fx-section" id="fx-sim">
  <div class="fx-section-head">
    <div class="fx-eyebrow">Interactive Demo · Authority + Risk Reversal</div>
    <h2>See the 3-Tier Policy Engine &amp; Honest <code>unsure</code> Abstention Live</h2>
    <p>Pick a real-world attack scenario and switch policy presets. Watch how ForensiX resolves cryptographic provenance (Tier 1), calibrated neural &amp; identity models (Tier 2), and physics/localization (Tier 3) — and explicitly abstains whenever evidence is ambiguous.</p>
  </div>

  <div class="fx-panel">
    <div class="fx-pills" id="fx-sim-policies" role="group" aria-label="Policy preset">
      <button type="button" class="fx-pill is-active" data-policy="default">default</button>
      <button type="button" class="fx-pill" data-policy="kyc_strict">kyc_strict</button>
      <button type="button" class="fx-pill" data-policy="contact_center_fraud">contact_center_fraud</button>
      <button type="button" class="fx-pill" data-policy="newsroom_verify">newsroom_verify</button>
      <button type="button" class="fx-pill" data-policy="trust_and_safety">trust_and_safety (EU AI Act)</button>
    </div>

    <div class="fx-sim-layout">
      <div class="fx-scenario-list" id="fx-sim-scenarios"></div>

      <div class="fx-verdict-box">
        <div class="fx-verdict-top">
          <span id="fx-sim-action" class="fx-badge fx-badge-fake">BLOCK · verdict=fake</span>
          <span id="fx-sim-meta" style="font-size:0.78rem;color:var(--fx-ink-muted);font-weight:650;"></span>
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
</section>

<!-- ==================== 3. HORMOZI VALUE EQUATION & GRAND SLAM VALUE STACK ==================== -->
<section class="fx-section" id="fx-calc">
  <div class="fx-section-head">
    <div class="fx-eyebrow">The Grand Slam Forensics Offer · Zero SaaS Tax</div>
    <h2>Calculate What Owning Your Forensics Stack Saves You</h2>
    <p>Black-box deepfake APIs charge per media check and take custody of your users' biometric files. Drag the sliders to compare per-call SaaS pricing against running ForensiX MIT-licensed on your own infrastructure.</p>
  </div>

  <div class="fx-panel">
    <div class="fx-calc-grid">
      <div>
        <div class="fx-slider-group">
          <div class="fx-slider-label">
            <span>Monthly media checks (images, clips, calls, PDFs)</span>
            <span id="fx-vol-out" style="color:var(--fx-accent)">250,000 checks / mo</span>
          </div>
          <input id="fx-vol" class="fx-slider" type="range" min="10" max="2000" step="10" value="250">
        </div>

        <div class="fx-slider-group">
          <div class="fx-slider-label">
            <span>Typical commercial deepfake API rate</span>
            <span id="fx-price-out" style="color:var(--fx-accent)">$0.025 / check</span>
          </div>
          <input id="fx-price" class="fx-slider" type="range" min="5" max="80" step="5" value="25">
        </div>

        <div class="fx-equation">
          <strong>Why engineers switch (The Value Equation):</strong><br>
          <strong>Dream Outcome</strong> (stop all 10 fraud/deepfake vectors with court-ready proof) ×
          <strong>Certainty</strong> (41 parity-checked models, 95% CIs, conformal guarantees, zero coin-flips) ÷
          <strong>Time &amp; Effort</strong> (30 s CLI · 5 s Browser Studio · 1-command AWS/GCP/Azure).
        </div>
      </div>

      <div class="fx-roi-cards">
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Typical SaaS API Spend</div>
          <div class="fx-roi-value" id="fx-saas-yr">$75,000/yr</div>
          <div class="fx-roi-sub">Recurring per-call tax + third-party uploads</div>
        </div>
        <div class="fx-roi-card is-highlight">
          <div class="fx-roi-kicker">ForensiX License Savings</div>
          <div class="fx-roi-value" id="fx-save-yr">$75,000/yr</div>
          <div class="fx-roi-sub">$0 MIT framework · pay only your own compute</div>
        </div>
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Engineering Time Collapsed</div>
          <div class="fx-roi-value" id="fx-time-saved">4–6 months</div>
          <div class="fx-roi-sub">Skip repo stitching, license audits &amp; cloud IaC</div>
        </div>
        <div class="fx-roi-card">
          <div class="fx-roi-kicker">Third-Party Data Egress</div>
          <div class="fx-roi-value" id="fx-egress">0 bytes</div>
          <div class="fx-roi-sub">Air-gapped K8s, local GPU, or 100% in-browser</div>
        </div>
      </div>
    </div>

    <div class="fx-stack-grid">
      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">Core Engine · 41 Models Across 10 Families</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Every modality needs a different academic repo, CUDA setup, and wrapper."</div>
        <p class="fx-stack-body">Image, video, audio, audiovisual, identity, physics, localization, PDF documents, and provenance behind one <code>forensix.load(name).predict(media)</code> API with decode-once <code>MediaContext</code> and <code>bf16</code> batching.</p>
      </div>

      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">ForensiX Browser Studio (5s Webcam / Mic Shield)</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Anybody can clone my face or voice — I need a personal detector without a server."</div>
        <p class="fx-stack-body">Train a ~10 KB multi-prototype <strong>face, voice, or joint audiovisual</strong> detector right inside your browser (WebGPU/WASM) with optional contrastive refinement. <strong>0.989 face AUC</strong> on SDFVD, <strong>0.914 voice AUC</strong> on ASVspoof. Zero uploads.</p>
      </div>

      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">Zero-Fake Physics Forensics (Stouffer Z + Optical)</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Neural classifiers overfit to yesterday's generators and act like black boxes."</div>
        <p class="fx-stack-body">Covariance-Adjusted Stouffer Z + Bonferroni anatomical guardrails fitted on 6,328 real voices (<strong>0.752 packaged / 0.790 in-domain AUC</strong>, 0.3–0.7% FAR) plus CIE Lab face-boundary continuity and self-verifying <code>physdf</code> reports.</p>
      </div>

      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">Court-Ready Dossiers + WhatsApp-Resilient C2PA</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Social media strips C2PA, and a raw 0.87 score won't survive legal scrutiny."</div>
        <p class="fx-stack-body">Export <strong>HMAC-SHA256 signed JSON-LD / HTML / Markdown dossiers</strong> (<code>POST /v1/dossier</code>) and recover stripped C2PA credentials after social-media laundering via noise-robust DCT perceptual <strong>soft-bindings</strong>.</p>
      </div>

      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">Live WebSocket Streams + KYC PDFs + Pixel Heatmaps</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Fraud hits live voice calls, tampered PDF bank statements, and localized photo edits."</div>
        <p class="fx-stack-body">Screen live calls via <code>WS /v1/stream/audio</code> &amp; <code>video</code>, catch forged PDFs in <strong>0.4 ms</strong> (<code>doc-pdf</code>, 1.000 AUC), and pinpoint spliced regions in <strong>19 ms</strong> (<code>img-localize</code>, 0.973 pixel AUC).</p>
      </div>

      <div class="fx-stack-card">
        <div class="fx-stack-head">
          <div class="fx-stack-title">Day-One Production Ops, Fairness &amp; Cloud Kit</div>
          <span class="fx-stack-tag">Included · $0</span>
        </div>
        <div class="fx-stack-pain">"Turning a detector into an audited, compliant cloud service takes months."</div>
        <p class="fx-stack-body">Multi-key RBAC, SSRF-safe URL/S3/GCS ingestion, HMAC webhooks, SQLite HITL review queue, split-conformal calibration, NIST-style fairness audits, laundering stress tests, Prometheus + OTel, and 1-command AWS/GCP/Azure deploys.</p>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 4. LIVE 41-MODEL BENCHMARK EXPLORER (Social Proof + Authority) ==================== -->
<section class="fx-section" id="fx-explorer">
  <a id="status-at-a-glance"></a>
  <div class="fx-section-head">
    <div class="fx-eyebrow">Verified Proof · 12 Reproducible Benchmarks</div>
    <h2>Explore Benchmarks Across All 10 Forensic Families</h2>
    <p>Filter by modality or search any model. Every score below is recomputed directly from raw files in <code>results/</code> — click any card to copy its 1-line Python call, or inspect full 95% confidence intervals on the <a href="reference/leaderboard/">41-Model Leaderboard</a>.</p>
  </div>

  <div class="fx-panel">
    <div class="fx-explorer-bar">
      <div class="fx-pills" id="fx-exp-pills" style="margin-bottom:0">
        <button type="button" class="fx-pill is-active" data-fam="all">All Highlights</button>
        <button type="button" class="fx-pill" data-fam="video">Video</button>
        <button type="button" class="fx-pill" data-fam="audio">Audio</button>
        <button type="button" class="fx-pill" data-fam="image">Image</button>
        <button type="button" class="fx-pill" data-fam="identity">Per-Person &amp; ID</button>
        <button type="button" class="fx-pill" data-fam="physics">Physics</button>
        <button type="button" class="fx-pill" data-fam="provenance">Provenance</button>
        <button type="button" class="fx-pill" data-fam="docloc">PDF &amp; Heatmaps</button>
        <button type="button" class="fx-pill" data-fam="audiovisual">Audio-Visual</button>
      </div>
      <input type="search" id="fx-exp-search" class="fx-search" placeholder="Search model, dataset, or feature…">
    </div>

    <div class="fx-model-grid" id="fx-exp-grid"></div>
  </div>
</section>

<!-- ==================== 5. FOUR GUARANTEES (Risk Reversal + Radical Honesty / Liking) ==================== -->
<section class="fx-section">
  <div class="fx-section-head">
    <div class="fx-eyebrow">Risk Reversal · Radical Transparency</div>
    <h2>Our "Zero-BS Forensics" Guarantee</h2>
    <p>Trust isn't built by hiding failure modes. Every design decision in ForensiX is engineered so nobody — from an individual to a federal auditor — has to take our word on faith.</p>
  </div>

  <div class="fx-guarantees">
    <div class="fx-guarantee">
      <h3>1. Zero Chance-Based Verdicts</h3>
      <p>No model in ForensiX may disguise a coin flip as certainty. Uncalibrated provisional physics checks, borderline identity similarities, partial-frame manipulations, and ambiguous conformal sets explicitly emit <code>verdict="unsure"</code> with a plain-English <code>unsure_reason</code> and route straight to human review.</p>
    </div>
    <div class="fx-guarantee">
      <h3>2. Zero Hand-Typed Benchmark Numbers</h3>
      <p>Every AUC, EER, false-alarm rate, and 95% confidence interval is recomputed programmatically by <code>scripts/build_leaderboard.py</code> from raw scores in <code>results/</code>. We publish negative results openly — like <code>gend-pe</code>'s 24.5% pre-calibration FAR and why video physics abstains on face swaps.</p>
    </div>
    <div class="fx-guarantee">
      <h3>3. Zero Non-Commercial Weight Traps</h3>
      <p>Research-only checkpoints that expose products to legal takedowns are left out. Every bundled weight is commercially vetted and documented model-by-model in the <a href="guides/licensing/">Licensing &amp; Compliance Guide</a>, aligned with C2PA, EU AI Act Art. 50, and NIST FRVT fairness reporting.</p>
    </div>
    <div class="fx-guarantee">
      <h3>4. Zero-Cost, Zero-Lock-In Trial</h3>
      <p>Keep our free MIT framework, free Colab sandbox, free Browser Studio, and free vendor-neutral <a href="guides/buyers-checklist/">Buyer's Checklist</a> to audit <em>any</em> deepfake vendor — even if you never deploy ForensiX.</p>
    </div>
  </div>
</section>

<!-- ==================== 6. ROLE MISSION PICKER (Commitment & Consistency + Unity) ==================== -->
<section class="fx-section" id="fx-roles">
  <div class="fx-section-head">
    <div class="fx-eyebrow">Pick Your Mission · Start in 30 Seconds</div>
    <h2>Built for Defenders — Choose Your Playbook</h2>
    <p>Select who you are protecting to get your exact 3-step launch path, recommended model stack, and ready-to-run command.</p>
  </div>

  <div class="fx-panel">
    <div class="fx-pills" id="fx-role-pills">
      <button type="button" class="fx-pill is-active" data-role="individual">Individual / Creator</button>
      <button type="button" class="fx-pill" data-role="kyc">KYC &amp; Fintech</button>
      <button type="button" class="fx-pill" data-role="fraud">Contact Center Fraud</button>
      <button type="button" class="fx-pill" data-role="trust">Trust &amp; Safety</button>
      <button type="button" class="fx-pill" data-role="newsroom">Newsroom &amp; Legal</button>
    </div>

    <div class="fx-role-panel">
      <div>
        <span id="fx-role-badge" class="fx-badge fx-badge-real" style="margin-bottom:8px;"></span>
        <h3 id="fx-role-head" style="margin:0.3rem 0 0.5rem;font-size:1.15rem;font-weight:800;"></h3>
        <ul class="fx-steps-list" id="fx-role-steps"></ul>
      </div>

      <div class="fx-verdict-box">
        <div class="fx-roi-kicker">Recommended ForensiX Stack</div>
        <div id="fx-role-stack" style="font-family:var(--md-code-font-family, monospace);font-size:0.82rem;font-weight:700;margin:6px 0 10px;color:var(--fx-ink);"></div>
        <div class="fx-code-bar" style="margin-top:0">
          <code id="fx-role-cmd"></code>
          <button type="button" class="fx-copy-btn" id="fx-role-copy">Copy</button>
        </div>
        <div style="margin-top:1rem;">
          <a id="fx-role-cta" class="fx-btn fx-btn-primary" href="studio/index.html" style="width:100%;justify-content:center;">Launch Browser Studio Now →</a>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 7. INTERACTIVE CONSOLE SHOWCASE ==================== -->
<section class="fx-section" id="fx-showcase">
  <div class="fx-section-head">
    <div class="fx-eyebrow">See It Running · Full Web Console Included</div>
    <h2>One Console for Detection, Calibration, Fairness &amp; Monitoring</h2>
    <p>Switch views below to preview the built-in ForensiX Web Manager (<code>/ui/</code>) shipped with every server install.</p>
  </div>

  <div class="fx-panel">
    <div class="fx-pills" id="fx-ui-pills">
      <button type="button" class="fx-pill is-active" data-ui="overview">Overview Dashboard</button>
      <button type="button" class="fx-pill" data-ui="test">Live File Tester</button>
      <button type="button" class="fx-pill" data-ui="leaderboard">41-Model Leaderboard</button>
      <button type="button" class="fx-pill" data-ui="calibration">Conformal Calibration</button>
      <button type="button" class="fx-pill" data-ui="fairness">Fairness Audits</button>
      <button type="button" class="fx-pill" data-ui="models">Model Registry</button>
    </div>
    <div class="fx-showcase-frame">
      <img id="fx-ui-img" src="images/ui/overview.png" alt="ForensiX web manager overview dashboard">
      <div id="fx-ui-cap" class="fx-showcase-caption"></div>
    </div>
  </div>
</section>

<!-- ==================== 8. ARCHITECTURE & LIFECYCLE ==================== -->
<section class="fx-section">
  <div class="fx-section-head">
    <div class="fx-eyebrow">Under the Hood</div>
    <h2>One Engine from First File to Global Cloud</h2>
    <p>Every entry point — Python SDK, REST HTTP, WebSocket streams, Web Manager, and Browser Studio — flows through the same 3-tier forensic pipeline.</p>
  </div>

  <div class="fx-panel" style="display:flex;flex-direction:column;gap:1.6rem;">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="images/diagrams/architecture-dark.svg">
      <img alt="ForensiX architecture diagram" src="images/diagrams/architecture-light.svg" width="100%">
    </picture>
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="images/diagrams/lifecycle-dark.svg">
      <img alt="ForensiX data-to-production lifecycle diagram" src="images/diagrams/lifecycle-light.svg" width="100%">
    </picture>
  </div>
</section>

<!-- ==================== 9. FINAL UNITY CTA ==================== -->
<section class="fx-section">
  <div class="fx-unity-banner">
    <div class="fx-eyebrow">Open Defense · Built Together</div>
    <h2>Defending Truth Shouldn't Require a $250K Enterprise Contract.</h2>
    <p>Whether you're protecting your own family's face and voice in 5 seconds or defending millions of users in production, start free today — and join the open community keeping media trustworthy.</p>
    <div class="fx-cta-row">
      <a class="fx-btn fx-btn-primary" href="studio/index.html">Try Browser Studio (Zero Upload) →</a>
      <a class="fx-btn fx-btn-secondary" href="getting-started/">10-Minute Quickstart</a>
      <a class="fx-btn fx-btn-ghost" href="https://github.com/anas-rz/ForensiX" target="_blank" rel="noopener">★ Star ForensiX on GitHub</a>
    </div>
  </div>
</section>

</div>

<a id="guides"></a>

## Jump Straight to Any Guide

| Start with… | Guide |
|---|---|
| Install & score your first file in 2 minutes | [Quickstart](getting-started.md) · [Installation](guides/installation.md) |
| Train a personal face + voice shield in your browser (zero upload) | [ForensiX Studio](guides/studio.md) · [Identity & person models](guides/identity.md) |
| Inspect all **41 models across 12 public benchmarks** (95% CIs) | [Leaderboard](../LEADERBOARD.md) · [Model reference](../README.md) |
| Calibrate false alarms, fine-tune with LoRA, or audit fairness | [Calibration](calibration.md) · [PEFT (LoRA)](guides/peft.md) · [Fairness](fairness.md) |
| Verify C2PA, soft-bindings, watermarks, physics & dossiers | [Provenance](provenance.md) · [Physics forensics](guides/physics.md) · [HTTP & WebSocket API](server.md) |
| Deploy in 1 command to Docker, Kubernetes, AWS, GCP, or Azure | [Cloud overview](cloud.md) · [AWS](aws.md) · [Google Cloud](gcp.md) · [Azure](azure.md) |
| Audit any deepfake vendor with our free scorecard | [Buyer's checklist](guides/buyers-checklist.md) · [Licensing & compliance](guides/licensing.md) |
