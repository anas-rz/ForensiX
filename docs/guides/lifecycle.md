# Keeping models reliable: monitoring, retraining and versioning

New generators, codecs and capture devices appear every week. A detector that was accurate on last
month's data can quietly lose accuracy, and its calibrated thresholds can stop meaning what they say.
ForensiX gives you three pieces that work together to catch this and respond safely:

| Piece | Module | What it answers |
|---|---|---|
| **Monitoring** | `forensix.monitoring` | Is this input unlike what the model was trained on? Has this week's traffic changed? |
| **Model hub** | `forensix.modelhub` | Which version is serving, what changed in each version, and how do I roll back? |
| **Lifecycle** | `forensix.lifecycle` | Given new labelled data, should we change nothing, recalibrate, or fine-tune, and is the new version safe to serve? |

The weekly loop:

```text
 predictions ──► store ──► drift tests (no labels) ──► labelling queue ──► analysts label
                                                                              │
 new labelled media (HF dataset) ─────────────────────────────────────────────┤
                                                                              ▼
            decide: no change / recalibrate / fine-tune (with replay of old data)
                                                                              │
              gates on golden set + held-out new data (champion vs challenger)
                                                                              │
                     push version to the hub ──► promote only if every gate passed
```

## 1. Monitoring every prediction

### Two kinds of features

- **Statistical media features** don't depend on any model, so they keep their meaning when the model
  is retrained:
    - images: resolution, brightness, sharpness, high-frequency energy, sensor-noise level, JPEG quality;
    - audio: duration, sample rate, loudness, clipping, silence, spectral shape, energy above 4 and 6 kHz;
    - video: frame rate, resolution, duration, and image features of a few frames.

  A new phone camera, a messenger that resamples voice notes to 8 kHz, or a generator that renders
  softer textures moves some of these.
- **Learned features** are the detector's own view of the input: the activations entering its output
  layer, captured with a forward hook while it scores, so they cost nothing extra. Inputs far from the
  training data in this space are where a detector's score is least trustworthy (Lee et al., 2018).

### A reference profile per model version

A *reference* records what the model's training or calibration inputs looked like. Fit it once per
version:

```python
from forensix.monitoring import fit_reference

ref, _ = fit_reference("commfor", dataset="training_sample.zip")   # 200+ inputs, ideally 1,000
ref.save("refs/commfor.npz")
```

The lifecycle fits and stores a reference with every version it builds, including the first one (see
[Starting from nothing](#starting-from-nothing)), so you rarely need to do this by hand.

Until a model has a fitted reference, the [server](#4-in-the-http-server) builds a starting one from
its own first 500 predictions (`monitor_bootstrap_n`) and compares everything after them with that.
In Python, `Monitor(store=..., bootstrap_n=500, bootstrap_dir="refs/")` does the same. A starting
reference describes early traffic, not training data: it shows when inputs change, not whether they
were ever like the training data. A fitted reference replaces it as soon as one exists.

### Per-input novelty

Each input gets two novelty scores:

- **Statistical:** the root-mean-square of the robust z-scores of its media features.
- **Learned:** the class-conditional Mahalanobis distance of its embedding in a PCA subspace, plus how
  much of the embedding lies outside that subspace.

Both are turned into **conformal p-values** against held-out reference inputs and combined
(Bonferroni). For inputs like the reference, `p < 0.05` happens at most about 5% of the time, so
`out_of_distribution` is a calibrated flag, not an arbitrary cut-off.

```python
from forensix.monitoring import Monitor

monitor = Monitor(store="predictions.db", references={"commfor": "refs/commfor.npz"},
                  keep_media_dir="kept_for_labelling")
det = monitor.wrap(forensix.load("commfor"), version="v3")
pred = det.predict("upload.jpg")
pred.details["monitor"]
# {'p_stat': 0.41, 'p_learned': 0.003, 'p_value': 0.006, 'out_of_distribution': True,
#  'unusual_features': {'jpeg_quality': -4.1}, 'record_id': 1832}
```

Treat an out-of-distribution input's score with less trust: route it to review. Its file is kept
(when `keep_media_dir` is set) and goes to the top of the labelling queue.

!!! note "Reference size"
    The smallest conformal p-value is 1 / (held-out inputs + 1), and two p-values are combined, so
    flagging anything at 0.05 needs at least 40 held-out inputs. `fit_reference` holds out half the
    reference (up to 100). Use 200 or more reference inputs.

### Weekly drift tests

`check_drift` compares a window of recent predictions with the reference, using five families of
tests. None of them need labels.

| Family | Test | Catches |
|---|---|---|
| Media features | KS test per feature (Benjamini-Hochberg corrected) and PSI | New devices, codecs, resolutions |
| Scores | KS and PSI on raw scores; flag rate vs reference (Fisher) | The detector reacting differently |
| Embeddings | MMD with a Gaussian kernel, permutation p-value | New content in the model's own feature space |
| Classifier two-sample test | Logistic regression telling reference from window, cross-validated AUC | Any combined change, and which inputs explain it |
| Novelty rate | Share of inputs with p < alpha vs the held-out reference | "A new kind of input is arriving" |

Family p-values are combined with Holm's correction. The result has a `severity` (`stable`, `warning`
or `shift`) and plain-language recommendations.

```bash
python -m forensix.monitoring drift --store predictions.db --model commfor --reference refs/commfor.npz --days 7
python -m forensix.monitoring timeline --store predictions.db --model commfor   # per-week history
python -m forensix.monitoring queue --store predictions.db --model commfor -n 50 # what to label first
python -m forensix.monitoring label --store predictions.db --sha256 <hash> --truth fake
```

`drift` exits with status 3 on `shift` and 2 on `warning`, so a scheduler can act on it.

### The prediction store

`PredictionStore` is one SQLite file. Per prediction it keeps:

- model, version, SHA-256, score, label and novelty p-value;
- the media features;
- optionally the embedding (float16, about 1–2 KB).

It keeps no media, unless you ask it to keep out-of-distribution inputs for labelling. Ground truth
arrives later (`set_truth`) from analysts, chargebacks or takedowns. The store also records every
drift report and lifecycle run, so `timeline` shows when the data changed and what was done about it.

## 2. Versioned models on Hugging Face

A version is everything needed to reproduce a model's decisions:

- the fine-tuned weights (only the tensors that differ from the registered base weights; none for a
  recalibration);
- the calibration table;
- the reference profile;
- the report that justified it.

Versions are immutable. Three movable stages point at them: `candidate`, `production` and `previous`.

```python
from forensix.modelhub import ModelHub

hub = ModelHub("hf://your-org/forensix-models")        # private repo; HF_TOKEN in the environment
det = forensix.load("commfor", hub="hf://your-org/forensix-models")      # production
det = forensix.load("commfor", hub="hf://your-org/forensix-models", version="v7")
hub.rollback("commfor", reason="false alarms on new phone photos")
```

```bash
python -m forensix.modelhub hf://your-org/forensix-models list commfor
python -m forensix.modelhub hf://your-org/forensix-models promote commfor v8
python -m forensix.modelhub hf://your-org/forensix-models rollback commfor
```

Every file is checked against the SHA-256 in its version's manifest when it's downloaded. The repo
gets a model card per model listing its versions, stages and metrics. A local folder
(`ModelHub("/srv/forensix-models")`) behaves the same, for tests and air-gapped sites.

## 3. The weekly lifecycle

```bash
python -m forensix.lifecycle --model commfor --hub hf://your-org/forensix-models \
    --store predictions.db --new-data hf-dataset://your-org/forensix-new-media \
    --golden hf-dataset://your-org/forensix-golden --replay hf-dataset://your-org/forensix-replay \
    --mode norm --device cuda --report reports/commfor
```

All datasets use the [ForensiX dataset format](evaluation.md): a folder, a ZIP, or a Hugging Face
dataset repo. Keep three:

- **New data:** media labelled since the last run, such as fakes from a generator released this week
  and reals from your own traffic. Analyst labels in the store are added automatically when their media
  was kept.
- **Golden set:** a fixed regression set that no version is ever trained on. A new version must not
  get worse on it.
- **Replay:** earlier training data, mixed into fine-tuning so the model learns the new fakes without
  forgetting the old ones.

Each run:

1. **Monitors:** drift tests on the last week of predictions against the production version's
   reference.
2. **Splits the new data** by group into train, calibration and test (60/20/20), so near-duplicates
   never straddle a split.
3. **Decides:**
    - `finetune` if production's AUC on the new data is below `auc_floor` (0.9 by default), because
      recalibration can't fix ranking;
    - `recalibrate` if the ranking holds but the calibration no longer matches;
    - `no_change` otherwise;
    - `needs_labels` if the inputs drifted but too little is labelled (at least 20 per class are
      needed). The report then lists the labelling queue.
4. **Builds a candidate:** fine-tunes production on the new training split plus a replay sample, then
   fits its calibration and reference.
5. **Gates it** against production, on data neither model trained on:

    | Gate | Rule |
    |---|---|
    | Golden AUC | Lower bound of the paired bootstrap 95% interval of (candidate − production) ≥ −0.01 |
    | Golden false alarms | Rate at the candidate's threshold ≤ alpha + 0.02, and not significantly above alpha |
    | New-data AUC (fine-tunes) | Candidate beats production on the held-out new test split |

6. **Versions it:** pushes the candidate to the hub and promotes it to `production` only if every
   gate passed. A failing candidate stays a candidate, for a person to inspect.

Exit status: 0 for nothing to do or promoted, 3 for pushed but not promoted, 4 for needs labels, 5
for fine-tuning needed but not allowed in this run (`--no-finetune`).

With `--probabilistic sngp` (or `bayesian`), each new version of a voice detector also gets a
[probability-aware head](probabilistic.md) fitted on its own weights and stored with it. For image and
video detectors the report says the head was refused, and the version is pushed without one. Servers then
load it with `"hub_probabilistic": true`.

### Starting from nothing

The first run needs no labels. If the hub has no version of the model yet and there are fewer than 20
new labelled items per class, the run uses the replay data instead:

1. It calibrates the registered model on the replay data's calibration split.
2. It fits the model's reference profile.
3. It gates the result on the golden set, or on the replay data's held-out test split if there is no
   golden set.
4. It publishes and promotes v1.

From then on, servers load a calibration and a reference from the hub, and later runs improve on v1 as
labels arrive. If the model's AUC on the replay data is already below `auc_floor`, the report says
fine-tuning is needed. Turn this off with `--no-bootstrap`.

Without a reference, the drift tests compare the last week with the earliest stored predictions, so a
run reports drift from the start.

### Without a GPU

Fine-tuning is the expensive part. With `--no-finetune` (`allow_finetune=False`), a run that needs it
recalibrates instead, which is cheap and gated like any other candidate. It sets `finetune_needed` in
the report and exits with 5. Run that model's cycle on a GPU machine when you can:

```bash
python -m forensix.lifecycle --model commfor --hub hf://your-org/forensix-models \
    --new-data ... --golden ... --replay ... --mode full --device cuda
```

### Scheduling

- **GitHub Actions:** `.github/workflows/adapt.yml`. Set the `HF_TOKEN` secret and the
  `FORENSIX_HUB`, `FORENSIX_NEW_DATA`, `FORENSIX_GOLDEN`, `FORENSIX_REPLAY` and
  `FORENSIX_ADAPT_MODELS` variables. Until `FORENSIX_HUB` is set, the job is skipped. As shipped it is
  run by hand (Actions → adapt → Run workflow) with `--no-finetune`, because hosted runners are
  CPU-only. To run it weekly, uncomment `schedule`. To train, uncomment the `finetune` job, which needs
  a self-hosted GPU runner.
- **Kubernetes:** `deploy/kubernetes/adapt/` is a weekly CronJob on the servers' shared volume. It
  merges the replicas' prediction stores, runs the drift tests and the cycle. It defaults to
  `--no-finetune` on CPU: set `FINETUNE` to `""` and `DEVICE` to `cuda` on a GPU node pool. Apply it
  with `kubectl apply -k deploy/kubernetes/adapt`.

## 4. In the HTTP server

Add the following to the server config:

```json
{
  "model_hub": "hf://your-org/forensix-models",
  "hub_stage": "production",
  "monitor_db": "/data/monitor/{hostname}.db",
  "monitor_keep_media_dir": "/data/monitor/media"
}
```

Each model then loads its production version's weights, calibration and reference from the hub. A
model with no reference anywhere gets a starting one from its first `monitor_bootstrap_n` (500)
predictions. It is saved under `references/` next to the store and replaced by a configured or hub
reference when there is one. Set it to 0 to turn this off. Until then, results carry no `p_value`.
Every detection result gains a `monitor` block (`p_value`, `out_of_distribution`,
`unusual_features`), and these endpoints become available:

| Endpoint | Does |
|---|---|
| `GET /v1/monitor` | Models with recorded predictions and their references |
| `GET /v1/monitor/{model}/timeline` | Weekly volume, flag rate, novelty rate, accuracy, drift |
| `POST /v1/monitor/{model}/drift?days=7` | Run the drift tests now (saved to history) |
| `GET /v1/monitor/{model}/drift` | Past drift reports |
| `GET /v1/monitor/{model}/queue` | What to label first |
| `POST /v1/monitor/labels` | Ground truth for a file (`{"sha256": ..., "truth": "fake"}`) |
| `GET /v1/hub/{model}` | Versions, stages and the version this instance serves |

SQLite wants one writer process per file. With several replicas, use the `{hostname}` placeholder:
the weekly job merges the files (`python -m forensix.monitoring merge`).

## A worked example on real data

The browser-extension test found that `aasist-l` flags a quarter of LibriSpeech audiobook recordings as
fake: real speech it never saw in training. We ran this whole loop on that problem, on CPU.

**Setup:**

- **Reference and replay:** 160 ASVspoof 2019 LA clips.
- **Golden set:** 90 other ASVspoof clips.
- **New labelled data:** 100 LibriSpeech reals plus 50 ASVspoof spoofs.

**Monitoring (no labels):**

- **Week of ASVspoof traffic:** 3.3% of inputs out of distribution; every test stable.
- **Week of LibriSpeech traffic:** 100% out of distribution; all five test families significant
  (`shift`).
- **Recommendations:** label the queue and fine-tune; the changed features were peak level, clipping,
  loudness and silence.

**Lifecycle:**

- **Decision:** production's AUC on the new data was 0.86, so the cycle fine-tuned.
- **`norm` fine-tune:** didn't improve the held-out new data (0.868 against 0.878). It was pushed as a
  candidate and *not promoted*.
- **`full` fine-tune with replay:** raised new-data AUC from 0.878 to 0.995. Golden AUC stayed at
  1.000 with 0% false alarms on golden reals, so it was promoted.

The new-data test split here is small (about 30 clips), so its interval is wide (difference +0.116,
95% interval 0.0 to 0.29). Use hundreds of labelled items per class before trusting a single week's
result.

## Limits

- Drift tests say the data changed, not whether accuracy changed. Only labels can show that, which is
  why the queue puts the most informative inputs first.
- A starting reference built from traffic treats whatever came first as normal. If the first 500
  inputs were already unusual, so is the reference. Replace it with a fitted one.
- Learned-feature novelty is relative to the model version: a fine-tuned model has a new embedding
  space, and its reference is refitted with it.
- Gates protect against regressions on the golden set you maintain. Refresh it as the threat changes
  (adding to it, never training on it).
- Fine-tuning is supported for image and audio detectors and the GenD video detectors. Other families
  can still be recalibrated and monitored.
