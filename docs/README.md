# ForensiX documentation

**Defensible multimedia forensics — from your first 30-second check to a court-admissible, autoscaled production platform on any cloud.**

Most deepfake tools make you choose between expensive, opaque black-box APIs that leak biometric data and research-only codebases you cannot legally ship. ForensiX removes that trade-off with **41 commercially licensed models across 10 families**, **zero chance-based verdicts**, **zero-upload browser training**, and **one-command deployment**.

## What you get out of the box

- **Detect every major attack vector behind one API** — manipulated & AI-generated images, face-swap videos, cloned voices, lip-sync mismatches, pixel-level splices (`img-localize`), structural KYC PDF forgeries (`doc-pdf`), and physical inconsistencies (`phys-*` / `physdf`), all behind `forensix.load(name).predict(media)` and `POST /v1/detect`.
- **Zero-chance-verdict guarantee** — split-conformal prediction sets, real-only Covariance-Adjusted Stouffer Z physics calibration (`phys-voice` 0.752 packaged / 0.790 in-domain AUC at 0.3–0.7% FAR), and a 3-tier **Unified Policy Engine** (5 presets) that explicitly outputs **`unsure`** with a plain-English reason whenever a model is borderline or uncalibrated.
- **Prove authenticity & tampering cryptographically** — C2PA Content Credentials, perceptual-hash soft-binding recovery after WhatsApp/social laundering, Stable Diffusion & Meta AudioSeal watermarks, metadata forensics, and **HMAC-SHA256 signed court-admissible dossiers** (`POST /v1/dossier`).
- **Protect any person in your browser (zero upload)** — **[ForensiX Studio](guides/studio.md)** records 5 seconds of webcam/mic or real clips to train a tiny (~10 KB) multi-prototype **face, voice, or joint face + voice** shield in WebGPU/WASM with zero server upload (0.989 face AUC on SDFVD, 0.914 voice AUC on ASVspoof).
- **Scale & govern on day one** — real-time WebSocket audio/video streaming (`WS /v1/stream/*`), `bf16` + Triton kernels, multi-key RBAC, JSONL audit logs, HITL analyst review queues (`/v1/reviews`), NIST-style demographic fairness audits, and one-command deployment to Docker, Kubernetes, AWS, Google Cloud, and Azure.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/diagrams/architecture-dark.svg">
  <img alt="How ForensiX works: images, video and audio come in through the Python API, HTTP API or web console. The engine prepares the media, runs detectors, optionally fuses their scores and calibrates them, while provenance checks read C2PA credentials, watermarks and metadata. The result is a verdict with a probability, label, confidence and evidence." src="images/diagrams/architecture-light.svg" width="100%">
</picture>

## From data to production

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/diagrams/lifecycle-dark.svg">
  <img alt="From data to production: measure on your data, adapt with fine-tuning or LoRA, calibrate, audit fairness, deploy and monitor. Drift or an accuracy drop leads back to recalibration or retraining." src="images/diagrams/lifecycle-light.svg" width="100%">
</picture>

These pages are for engineers, fraud teams, journalists, and individuals deploying ForensiX. The [top-level README](../README.md) is the model reference: per-model papers, licenses, preprocessing details, and upstream parity checks.

## Start here (pick your speed)

| Goal | Time | Start with |
|---|---|---|
| Try everything free in your browser — zero install | 30 sec | [Colab notebook](https://colab.research.google.com/github/anas-rz/ForensiX/blob/main/notebooks/ForensiX_Get_Started.ipynb) |
| Train a personal face + voice shield in your browser — zero upload | 2 min | [ForensiX Studio guide](guides/studio.md) |
| Go from fresh checkout to running API + Web Manager | 10 min | [Quickstart](getting-started.md) |
| Inspect all **41 models across 12 public benchmarks** (95% CIs) | 2 min | [Leaderboard](../LEADERBOARD.md) |
| Evaluate any deepfake vendor with a free, vendor-neutral scorecard | 5 min | [Buyer's checklist](guides/buyers-checklist.md) |
| Install ForensiX and score your first file | 2 min | [Installation](guides/installation.md) |
| Understand the building blocks (registry, `Prediction`, 3-state verdicts, policies) | 5 min | [Concepts](concepts.md) |
| Look up a function, class, or endpoint field | — | [API reference](api-reference.md) |
| Copy production-ready code for common workflows | — | [Recipes](recipes.md) |
| Call detectors, streaming, dossiers, and reviews over HTTP / WebSocket | — | [HTTP server](server.md) |
| Manage, test, calibrate, and monitor models in the browser | — | [Web manager](ui.md) |
| Calibrate models on your data with split-conformal coverage guarantees | — | [Calibration](calibration.md) |
| Fine-tune any detector on your media (full or LoRA PEFT) | — | [Fine-tuning](guides/finetuning.md) · [PEFT (LoRA)](guides/peft.md) |
| Check C2PA credentials, soft-bindings, watermarks, and metadata | — | [Provenance](provenance.md) |
| Audit false-alarm rates by skin tone, age, and gender | — | [Fairness reports](fairness.md) |
| Deploy on Docker, Kubernetes, AWS, GCP, or Azure in one command | 1 cmd | [Cloud overview](cloud.md) · [AWS](aws.md) · [GCP](gcp.md) · [Azure](azure.md) · [Scale](deployment.md) |

## Guides

| Guide | What it covers |
|---|---|
| [Installation](guides/installation.md) | Python, ffmpeg, GPU, SHA-256 weights cache, air-gapped offline machines |
| [Choosing detectors](guides/choosing-detectors.md) | Which detector catches which manipulation; measured results across modalities |
| [Interpreting scores](guides/interpreting-scores.md) | `fake_prob`, thresholds, honest `unsure` abstention, conformal sets, localization heatmaps |
| [Evaluating on your data](guides/evaluation.md) | Eval scripts, laundering robustness, metrics, building fair test sets |
| [Identity and person models](guides/identity.md) | Multi-prototype per-person profiles, joint audiovisual shields, galleries, SASV |
| [Studio](guides/studio.md) | Train a per-person face/voice/audiovisual detector in your browser from 5 s webcam/mic or files; zero upload |
| [Physics forensics](guides/physics.md) | Covariance-Adjusted Stouffer Z calibration, optical continuity, self-verifying `physdf` reports |
| [Parameter-efficient fine-tuning (PEFT)](guides/peft.md) | LoRA adapters (~1% trainable params), merge for full-speed serving, cloud deployment |
| [Fine-tuning on your data](guides/finetuning.md) | Fine-tune, evaluate, calibrate, package, and deploy to AWS, Google Cloud, or Azure |
| [Training models](guides/training.md) | Training the weightless architectures (`avcons`, `avid`, `id-motion`, `physdf` graph prior) |
| [Working in Google Colab](guides/colab.md) | GPU selection, Drive persistence, end-to-end training & testing (`scripts/colab_train_and_test.py`) |
| [Extending ForensiX](guides/extending.md) | Adding a model or family, automated tests, upstream parity checks |
| [Buyer's checklist](guides/buyers-checklist.md) | Free vendor-neutral due-diligence questions to ask any deepfake detection vendor |
| [Licensing and compliance](guides/licensing.md) | Model-by-model commercial licenses, EU AI Act Art. 50 & C2PA alignment |

## Status at a glance — all 41 models

| Family | Models | State & Measured Benchmarks |
|---|---|---|
| **audio** (7) | `aasist`, `aasist-l`, `rawgat-st`, `xlsr-aasist`, `xlsr-aasist-df`, `nes2net-x`, `nes2net-x-itw` | Pretrained, parity-checked; **0.0–3.1% EER** on ASVspoof 2019 LA ([Leaderboard](../LEADERBOARD.md)) |
| **image** (7) | `univfd`, `rine`, `rine-ldm`, `commfor`, `commfor-224`, `safe`, `clipdet` | Pretrained, parity-checked; up to **0.877 AUC** on SDFVD face crops ([Leaderboard](../LEADERBOARD.md)) |
| **video** (5) | `gend`, `gend-pe`, `dfdet-clip`, `dfdc-selim`, `dfdc-wm` | Pretrained, parity-checked; up to **0.956 AUC** on SDFVD ([Leaderboard](../LEADERBOARD.md)) |
| **audiovisual** (5) | `avad`, `syncnet`, `stablesyncnet` (pretrained); `avcons`, `avid` (user-trained) | Pretrained models benchmarked on LAV-DF ([AV benchmark](../av_benchmark.md)); train `avcons`/`avid` on your data |
| **identity** (4) | `person-anomaly`, `id-face`, `id-voice` (pretrained); `id-motion` (user-trained) | `person-anomaly` **0.989** face / **0.914** voice AUC (real-only, browser-trainable); `id-voice + aasist` **1.9% SASV-EER** |
| **physics** (6) | `phys-voice`, `phys-room`, `phys-lighting`, `phys-motion`, `phys-bloodflow`, `physdf` | `phys-voice` & `physdf` **0.752 packaged / 0.790 in-domain AUC** (Stouffer Z, 0.3% FAR @ 0.99); uncalibrated detectors honestly output `unsure` |
| **localization** (1) | `img-localize` | Zero-weights texture-conditioned SRM + ELA + spectral heatmaps; **1.000 image AUC / 0.973 pixel AUC** (19 ms/img CPU) |
| **document** (1) | `doc-pdf` | Zero-dependency structural KYC PDF forgery detector; **1.000 AUC / 0.0% FAR** across 5 structural tampering vectors (0.4 ms/PDF CPU) |
| **provenance** (4) | `c2pa`, `watermark-image`, `watermark-audio`, `metadata` | Cryptographic C2PA, SD/SDXL & AudioSeal watermarks, metadata (**1.000 AUC / 0.0% FAR** on verification suite) + soft-binding recovery |
| **specialized** (1) | `person-detector` | Tiny ~23K-param PEFT/LoRA per-person model (**0.923 AUC** on SDFVD; superseded by `person-anomaly`) |

`forensix.list_models()` always returns the live registry (currently **41 models**).
