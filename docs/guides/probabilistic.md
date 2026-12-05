# Probability-aware voice detectors

A detector gives every input a score, including inputs unlike anything it was trained on, such as an
audiobook clip for a model trained on studio speech. A
*probability-aware* detector also says how far each input is from its training data and how sure it
is.

`forensix.probabilistic` keeps a voice detector and replaces its last decision with a head trained with
[keras-proba](https://github.com/anas-rz/keras-proba) (MIT; Keras 3 on the PyTorch backend ForensiX
already uses). The head reads the detector's own penultimate embedding. It works with audio detectors
only: on image and video detectors it did not beat the detector itself ([why](#why-voice-detectors-only)).

```bash
pip install "forensix[probabilistic]"
```

## What each prediction says

```python
import forensix

det = forensix.load("aasist-l", probabilistic="aasist-l.proba.zip")
pred = det.predict("call.wav")
pred.fake_prob                  # calibrated probability
pred.details["uncertainty"]
# {'method': 'sngp', 'alpha': 0.05, 'prediction_set': ['real'], 'uncertainty': 0.41,
#  'p_distance': 0.62, 'p_stat': 0.33, 'p_learned': 0.71, 'p_reference': 0.66, 'p_value': 1.0,
#  'out_of_distribution': False, 'trust': 'high', 'reason': ''}
```

| Field | Meaning |
|---|---|
| `fake_prob` | Temperature-scaled probability, fitted on a held-out calibration split. |
| `prediction_set` | Split conformal set at level `1 - alpha`. `["fake"]` or `["real"]` contains the truth with probability at least `1 - alpha` for inputs like the calibration data. `["real", "fake"]` means "can't tell". |
| `uncertainty`, `p_distance` | The head's own uncertainty, and its conformal p-value against the calibration inputs. Low means further from the training data than almost all of it. |
| `p_stat`, `p_learned`, `p_reference` | The [monitoring reference](lifecycle.md#1-monitoring-every-prediction): statistical media features and the embedding's Mahalanobis distance. |
| `p_value`, `out_of_distribution` | Both distance tests combined (Bonferroni), and whether the result is below `alpha`. |
| `trust` | `high` when the set has one label and the input is in distribution. Otherwise `low`, with a `reason`. |

`pred.details["base_fake_prob"]` keeps the original detector's score.

## Two kinds of head

| `method` | What it is | Uncertainty |
|---|---|---|
| `sngp` (default) | Spectral-normalised hidden layer and a random-feature Gaussian process ([Liu et al., 2020](https://arxiv.org/abs/2006.10108)) | The GP posterior variance. It grows with the distance from the training embeddings, so the model itself knows when an input is far away. |
| `bayesian` | Bayesian Flipout layers ([Wen et al., 2018](https://arxiv.org/abs/1803.04386)); 32 weight samples per input | Mutual information between the samples (epistemic uncertainty). |

Prefer `sngp` when distance matters. A Bayesian ReLU head is not distance-aware by construction: far
from the data its outputs can saturate, the weight samples agree, and the uncertainty drops. On a
synthetic test, Flipout's mutual information ranked far-away inputs *below* in-distribution ones (AUC
0.04), while SNGP's variance ranked them perfectly. On real audio, both worked (see below). In every case
the combined `p_value` flagged the far-away inputs, because the reference tests cover what the head
misses.

## Training a head

```bash
python -m forensix.probabilistic fit aasist-l --dataset asvspoof_train.zip \
    --ood librispeech_clips/ --method sngp --out aasist-l.proba.zip --report aasist-l.proba.json
```

```python
from forensix import probabilistic

det, report = probabilistic.fit("aasist-l", dataset="asvspoof_train.zip", ood="librispeech_clips/")
det.save("aasist-l.proba.zip")
```

The dataset is any labelled [ForensiX dataset](evaluation.md): a folder, a ZIP or `hf-dataset://`.
It is split by group into train, calibration and test sets (60/20/20), so near-duplicates never
straddle a split. Then:

1. The detector embeds every item. The detector itself is not changed.
2. The head trains on the training embeddings (standardised, class-balanced). SNGP resets the GP
   covariance every epoch, so the posterior reflects the final features.
3. On the calibration split, the fit finds the temperature and the conformal quantile, and records the
   head's uncertainty for `p_distance`.
4. A monitoring reference is fitted on train and calibration.
5. The report compares the head with the detector on the held-out test split: AUC, expected calibration
   error, Brier score, NLL, accuracy, conformal coverage, and how well the uncertainty ranks errors.
   With `ood`, it adds how well the uncertainty separates those inputs from in-distribution ones.
   If the head is worse than the detector on the test split (lower AUC or higher NLL), the report warns
   `head_worse_than_detector`: don't use that head.

Use at least 40 calibration items, about 200 in all. With fewer, no p-value can drop below
`alpha = 0.05`, so nothing could ever be flagged. The report warns when that happens.

A head only fits the embedding space it was trained on. The saved file records a fingerprint of the
detector's output-layer weights, and loading it on other weights (another version) is refused. Fit a
new head when you fine-tune.

## Results on real data

The head was trained on the detector's own embedding, and the detector was not changed. The test split
is small (60 clips), so read these as indications, not benchmarks.

**Voice: `aasist-l`, SNGP head, ASVspoof 2019 LA** (150 real and 150 spoofed clips; out of
distribution: 100 LibriSpeech audiobook clips)

| On the held-out test split | `aasist-l` | Probabilistic head |
|---|---|---|
| Accuracy | 91.7% | **98.3%** |
| Brier score (0 best) | 0.085 | **0.019** |
| NLL | 0.133 | **0.048** |
| Expected calibration error | 0.044 | **0.040** |
| AUC | 0.999 | 1.000 |

- **Conformal sets:** they covered the truth for 100% of test clips (target 95%), and had a single
  label for 98%.
- **Audiobook speech:** the stock model often flags it as fake. Here every LibriSpeech clip (100%) was
  marked out of distribution and low trust, against 1.7% of ASVspoof test clips.
- **Separating the two:** the head's own variance separated LibriSpeech from ASVspoof at AUC 0.93, and
  the combined p-value at 0.99.
- **Bayesian Flipout head on the same data:** 98.3% accuracy, Brier 0.017, coverage 100%. Its mutual
  information separated LibriSpeech at AUC 0.93 (combined: 0.99).

### Why voice detectors only

We also tried heads on an image detector (`commfor` on SDFVD face-swap frames) and a video detector
(`gend` on 106 SDFVD clips). The image head was better calibrated but barely better at ranking. The video
head was worse than `gend` itself. So `fit` and `load` refuse image and video detectors. For those, use
[split-conformal calibration](../calibration.md) and the [monitoring reference](lifecycle.md), which
also say when an input is unlike the training data.

A voice head also needs enough data: a few hundred labelled clips, with 40 or more in calibration.
The fit warns when there are too few, and when the head is worse than the detector on held-out data. The
weekly lifecycle does not store a head that loses to its detector.

## Serving and versioning

- **Server:** `"probabilistic": {"aasist-l": "heads/aasist-l.zip"}` in the server config. Each result
  gains an `uncertainty` block, and monitoring keeps working on the same network. With a model hub,
  `"hub_probabilistic": true` uses the production version's head.
- **Model hub:** `hub.push(model, ..., probabilistic="aasist-l.proba.zip")` stores the head with the
  version. Load it with `forensix.load(model, hub=..., probabilistic=True)`.
- **Weekly lifecycle:** `python -m forensix.lifecycle ... --probabilistic sngp` fits a head on every new
  version's own weights (fine-tuned or not) and stores it with the version. If the head can't be fitted
  (for example, too few items), the report says why and the version is pushed without one.

## Limits

- The guarantees hold for inputs like the calibration data. The conformal coverage is marginal (on
  average over inputs), not per input. `p_distance` says an input is unusual; it does not say the
  prediction is wrong.
- The head sees only the detector's embedding. If the detector's features cannot separate a new
  generator, neither can the head. Fine-tune the detector ([lifecycle](lifecycle.md)) and fit a new
  head.
- Flipout heads are not distance-aware (see above). SNGP is, within the limits of the spectral
  normalisation of one hidden layer.
