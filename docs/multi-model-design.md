# Multi-model voice deepfake detection PDR

Status: draft for review. Proposed design for future work; nothing described below
is implemented.

## Summary

This PDR proposes extending the detector from two branches to a modular multi-model
architecture, and recommends starting with one pretrained encoder rather than seven.

The research question is narrow: does combining pretrained speech representations with
classical and deep classifiers detect unseen synthetic speech better than a 23.7K-parameter
CNN trained directly on log-Mel spectrograms?

**Proposed decision.** Approve phases 1 and 2 only: WavLM Base embedding extraction, and
five classifiers — logistic regression, linear SVM, RBF SVM, XGBoost and MLP — over those
identical embeddings. AASIST, multi-encoder fusion, temporal models and serving changes are
later phases, each behind its own gate.

**Why staged, not broad.** The deployed model scores 11.77% EER on unseen attacks; another
augmented seed of the same configuration scored 7.35% on the same endpoint — 4.42 percentage
points apart. Two runs do not estimate variance, they only prove it is not negligible. The
first milestone's job is therefore to measure seed variability properly and to compare
branches on the same clips, before anyone claims an improvement.

## What exists today

Two branches are implemented in `src/voice_detector/`; one of them is served.

| Branch | Representation | Classifier | Served |
| --- | --- | --- | --- |
| Baseline | 20 MFCC + first-order deltas, mean and std pooling → 80-dim | `StandardScaler` + `LogisticRegression`, `class_weight: balanced` | No |
| CNN | 64-bin log-Mel, 398 frames per 4 s window | `CompactMelCNN`: conv 16/32/64 with BN + ReLU + max-pool, adaptive average pool, `Linear(64, 2)` — 23,650 parameters | Yes |

Both branches share one preprocessing specification (`preprocessing.version: mfcc-v2`):
decode to 16 kHz mono, 4-second windows, `n_fft` 400, `hop_length` 160, 20–8000 Hz.
Training, locked evaluation and serving all call it, so a window scored in the demo is the
same window scored offline.

The served candidate is `cnn_augmented_seed1` at threshold −1.2519543. It scores 11.77% EER
on unseen attacks (95% CI 10.28–13.04) and 3.70% on known algorithms (2.76–4.82). Score
direction is frozen project-wide as `higher_more_spoof`, and each family declares its own
window-to-clip rule — `mean_window_decision_function` for the baseline, `mean_window_logit`
for the CNN.

## Goals and non-goals

The extension succeeds if it answers whether complementary representations generalise
better, without disturbing anything already reported.

**Goals**

- Add a reusable embedding-extraction layer between shared preprocessing and classifiers,
  so one representation can feed several models.
- Measure whether pretrained speech representations beat the current features on unseen
  attacks, with seed variability quantified.
- Keep the existing baseline and the deployed CNN reproducible, byte-for-byte, from the
  same commands.
- Preserve the locked evaluation protocol and the partition discipline in `AGENTS.md`
  without exception.
- Make every new branch independently trainable, evaluable and disableable.

**Non-goals**

- Beating a published ASVspoof leaderboard. Results stay labelled as project evaluation on
  a subset.
- Replacing the deployed model. A swap is a separate, reviewed decision with its own
  evidence.
- Running every candidate encoder in the source proposal, which lists over 20. This
  milestone implements one.
- GPU training. The reference host is Linux x86_64 CPU, so encoder choice is bounded by CPU
  inference cost.
- Changing the public API response shape before a second branch is actually served.

## High-level design

The one structural change is the embedding layer: a representation produced once and
consumed by several heads, instead of each branch owning its own features end to end.
Everything below the branch row is shared, so adding a branch adds a score to fuse, not a
second pipeline.

```text
                     Shared preprocessing
                  16 kHz mono, 4 s windows
                              |
        +---------------------+---------------------+
        |                     |                     |
  Existing path         Embedding path      Anti-spoofing path
  MFCC + deltas,        WavLM Base,         AASIST, RawNet2/3
  log-Mel               frozen              end-to-end detectors
  LR and                LR, SVM,            [proposed, phase 5]
  CompactMelCNN         XGBoost, MLP
  [implemented,         [proposed,
   CNN served]           phases 1-2]
        |                     |                     |
        +---------------------+---------------------+
                              |
                         Clip scores
                 higher means more synthetic
                              |
                        Calibration
                 fitted on development data only
                              |
                 Weighted soft voting, then stacking
                              |
               Flagged spoof-like, or not flagged
```

## Low-level design

The new surface goes in subpackages; nothing existing moves. `src/voice_detector/` is flat
today (`baseline.py`, `cnn_train.py`, `features.py`), and relocating those modules would
break every recorded artifact path for no measurable gain.

```text
src/voice_detector/
  embeddings/
    base.py          EmbeddingExtractor protocol + registry
    wavlm.py         WavLM Base, frozen, layer-selectable
    cache.py         fingerprint, cache key, read/write of .npz shards
  heads/
    base.py          ClassifierHead protocol
    linear.py        LogisticRegression, LinearSVC
    kernel.py        RBF SVM
    boosted.py       XGBoost
    mlp.py           torch MLP
  ensemble/
    calibration.py   dev-fitted score -> probability
    fusion.py        soft voting, weighted soft voting
    stacking.py      speaker-grouped out-of-fold meta-classifier
```

### Interfaces

Five contracts, each a `Protocol` in the style of `scoring.py`, which already keeps the
FastAPI app free of torch.

| Contract | Takes | Returns |
| --- | --- | --- |
| `EmbeddingExtractor` | decoded 4 s window batch, 16 kHz mono | pooled `(B, D)` or frame-level `(B, T, D)`, plus a metadata dict |
| `ClassifierHead` | an embedding array and its metadata | per-window score, oriented `higher_more_spoof` |
| `ClipAggregator` | per-window scores and their clip index | one float64 score per original clip |
| `Calibrator` | raw clip scores, fitted on reserved development data only | calibrated probability, plus the fit's parameters |
| `FusionModel` | named clip-level outputs from each branch | ensemble score and per-branch contribution metadata |

`ClipAggregator` is the one that must not be re-invented. `scoring.py` already declares
`LR_AGGREGATION_RULE` and `CNN_AGGREGATION_RULE`; each new head declares its own constant
there and the scorer asserts it, exactly as `cnn_scoring.py` asserts
`input_policy.eval_aggregation`.

### Configuration

Two new versioned files under `configs/`, never CLI defaults:

- `configs/embeddings.yaml` — `version`, then per extractor: checkpoint id and revision,
  sample rate, layer index or layer-weighting scheme, pooling (`mean`, `mean+std`,
  `attention`), normalisation, and whether frame-level output is retained.
- `configs/ensemble.yaml` — `version`, the branch list with each branch's calibration
  method, the fusion method, fold count and the grouping key for out-of-fold stacking.

Both follow the `preprocessing.version` precedent: bumping any value bumps the version
string, and loading rejects a bundle whose recorded version differs.

### Embedding cache

Extraction is the expensive step on CPU, so it is cached and the cache is content-addressed,
reusing the `preprocessing_fingerprint` and `feature_cache_key` pattern in `features.py`.

- **Fingerprint inputs.** `embedding_fingerprint` hashes, in a fixed order: the preprocessing
  fingerprint; the manifest content digest; the encoder id, checkpoint revision and weights
  checksum; the layer selection; the pooling mode; the output dtype; the normalisation mode
  and the identity of the split its statistics were fitted on; the window and padding policy;
  and the package version. Anything that can change a float in the shard is in the hash, or
  the cache is unsound.
- **Path.** `artifacts/embeddings/<encoder>/<key>/<split>.npz` — the array, the per-window
  clip index, the per-window speaker and partition labels, and a sidecar `meta.json` holding
  every fingerprint input in full, plus the git commit, dependency versions, torch version,
  device and the wall-clock cost of extraction.
- **Loading refuses on mismatch.** A reader recomputes the fingerprint from the config it was
  handed and raises if it differs from `meta.json`, in the style of the
  `expected_bundle_hash` tripwire in `configs/serving.yaml`. A silently stale shard is the
  one failure mode that would corrupt every downstream number without any test going red.
- **Determinism.** Extraction runs under the project's existing seed and thread discipline,
  and the same inputs produce a byte-identical shard. A cross-host check belongs in phase 1's
  exit gate, since CPU kernel differences, not the code, are the likely source of drift.
- **Frame-level shards** are written only when `retain_frames: true`, and are off by default:
  at 398 frames per window they are roughly 400 times larger than the pooled form.
- **Ignored by git**, as `AGENTS.md` requires for feature caches.

### CLI

Three subcommands, named like the existing ones (`extract`, `train-lr`, `train-cnn`,
`eval-freeze`, `eval-score`):

1. `embed-extract --config configs/embeddings.yaml --encoder wavlm_base --split train` —
   writes a cache shard and prints its key.
2. `train-head --config configs/embeddings.yaml --head linear_lr --seed N` — fits one head
   on a cached shard, selects on development data, writes a bundle with the same
   reproducibility record every existing bundle carries.
3. `fuse-fit --config configs/ensemble.yaml` — fits calibration and fusion weights on
   reserved development data, emits a frozen ensemble artifact.

Evaluation reuses `eval-freeze`, `eval-score`, `eval-report` unchanged. A new branch is a new
candidate id in the freeze record, not a new evaluation path.

## Evaluation and leakage controls

The existing protocol carries over unchanged, with one addition the source proposal omits:
every experiment cell runs multiple seeds, and branches are compared pairwise.

**Partition discipline.** Official ASVspoof 2019 LA boundaries stay intact. Training fits
heads, scalers and normalisation statistics. Development does model selection, checkpoint
selection, calibration and threshold selection, through the predeclared speaker-grouped
reservation. Evaluation is touched once, after the freeze. An encoder is a pretrained
artifact, not a fitted one, so loading it is not a partition violation — but any layer
weighting or pooling learned from data is, and must be fitted on training data only.

**Seeds, and how branches are compared.** This is the change from the source proposal, and
it has two halves.

First, seeds. The two recorded CNN runs differ by 4.42 percentage points of EER on the same
unseen-attack endpoint. Two runs bound nothing — they show the spread is not negligible and
no more. Every cell in the experiment grid therefore runs at least three seeds, five where
compute allows, and reports every per-seed value alongside the median and the full spread. A
table that prints one number per cell is not accepted.

Second, comparison. Overlapping or clearing seed ranges is not a decision rule; two branches
can have overlapping ranges and still differ reliably, and non-overlapping ranges from three
runs each prove little. Branches are compared **paired on the same evaluation clips**: for
each bootstrap resample, drawn by speaker group over the 67 evaluation speakers, compute both
branches' metric on that resample and take the difference. Report the median paired
difference with its 95% interval. A branch counts as better when that interval excludes zero,
with the seed spread reported beside it so a reader can see how much of the difference is
configuration and how much is initialisation.

This means seeds and the paired test answer different questions, and both are reported. The
paired interval says whether branch A beats branch B on these clips. The seed spread says
whether the same branch, retrained, would land in the same place.

**Stacking.** The meta-classifier never sees predictions from a base model trained on the
same samples. Split training speakers into folds, train each base model without its held-out
fold, predict that fold, fit the meta-classifier on the pooled out-of-fold predictions, refit
the base models on the full permitted training data, then freeze and evaluate once. Grouping
is by speaker, not by clip, because windows and augmented copies of one clip are not
independent.

**Metrics.** Unchanged from the current protocol: EER, ROC AUC, balanced accuracy, macro F1,
human false-positive rate, synthetic detection rate, class counts and confusion matrices,
with 95% speaker-grouped bootstrap intervals and unseen attacks reported separately from
known algorithms.

**Robustness.** Clean, Opus codec round-trip and additive noise at the existing SNR levels,
applied to both classes and the same underlying clips with frozen parameters and per-clip
seeds derived as `derive_clip_seed` already does. A new branch that is not evaluated under
all three conditions is not comparable to the deployed one.

## Serving design

Serving changes last, and only once a second branch has earned a place. The current contract
already has the right shape to extend.

**What stays.** `configs/serving.yaml` keeps pinning one `candidate_id` with
`expected_bundle_hash` and `expected_threshold` tripwires, and the service still refuses to
start if a bundle differs from either. Multi-model serving turns that single pin into a list
of pins; it does not relax the check.

**Response schema.** `ScoreResponse` currently returns one `score`, `model_id`,
`aggregation_rule` and `bundle_hash`. The extension adds a `branches` object keyed by branch
id, each carrying that branch's own score, threshold, aggregation rule and bundle hash, plus
a `fusion` object naming the method and its version. The top-level `score` becomes the fused
score.

**Score versus probability.** The existing fields stay honest about this and must keep doing
so. A raw score and a calibrated probability are separate fields; `confidence` is not added
until its meaning is defined and validated on reserved development data. The UI keeps
rendering "flagged spoof-like" and "not flagged", never "real" or "fake".

**Loading.** Branches load lazily and independently. A branch whose checkpoint is absent
reports unavailable in `/models` rather than failing the service, so a demo host without a
WavLM checkpoint still serves the CNN.

**Budgets to measure before anything is served.** WavLM Base is roughly 94M parameters
against the CNN's 23.7K, on a CPU-only reference host running `torch_threads: 1`. Per-clip
latency, peak resident memory and throughput under `max_concurrent_scoring: 1` all need
measuring at the end of phase 1, not at the end of phase 6 — if a single encoder forward pass
blows the demo's latency budget, that changes which branches are worth serving at all.

## Delivery plan

Six phases, each with a gate that must pass before the next starts. Only P1 and P2 are being
proposed for approval now.

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| P1 Embedding infrastructure | `EmbeddingExtractor` protocol, WavLM Base, content-addressed cache, CPU latency and memory numbers | A cached shard reproduces bit-identically from a clean checkout, and per-clip encoder cost is measured |
| P2 Classifier comparison | Five heads — LR, linear SVM, RBF SVM, XGBoost, MLP — over identical WavLM embeddings, 3 to 5 seeds each | Per-seed values, median and spread recorded for every cell; best head compared to the CNN by paired speaker-grouped bootstrap, with the interval reported |
| P3 Representation diversity | wav2vec 2.0 and HuBERT under the same protocol; frame-level shards retained | At least one encoder family shows a paired gain whose interval excludes zero, or the direction is abandoned on the record |
| P4 Temporal models | BiLSTM, attention pooling, Transformer encoder over frame-level embeddings | Temporal modelling beats pooled embeddings on the same encoder, or is dropped |
| P5 Dedicated anti-spoofing | AASIST integrated as a comparator; RawNet2/3 and LFCC-LCNN if compute allows | AASIST evaluated under all three robustness conditions against the deployed CNN |
| P6 Fusion and serving | Calibrated soft voting, weighted voting, speaker-grouped out-of-fold stacking; multi-branch API | Ensemble beats every individual branch on the paired test, and latency fits the demo budget |

P3 and P4 both carry an explicit abandonment clause. The source proposal's own closing
section says the objective is not to maximise the number of models, and that only holds if a
phase can end in a recorded negative result rather than in more models.

P5 may run before P3 if the review prefers it. AASIST is the strongest published comparator
in the set, so an early read on how far the compact CNN sits from a purpose-built detector is
arguably worth more than a third self-supervised encoder.

## Risks and open decisions

Eight decisions block implementation. Each has a recommendation; the review's job is to
confirm or overrule them.

| Decision | Recommendation |
| --- | --- |
| Scope of milestone one | WavLM Base only, five heads, three to five seeds each. No AASIST, no second encoder, no fusion inside this approval. |
| Pooled or frame-level storage | Both, but frame-level behind `retain_frames: true` and off by default. Pooled shards are small; frame-level ones are roughly 400x larger per window. |
| Artifact versioning | Reuse the existing bundle record — config, seed, dependency versions, git commit, manifest hash, preprocessing version, runtime, hardware. Add encoder checkpoint id, revision, layer and pooling. |
| Compute budget | CPU-only, so Base-size encoders only. Anything larger than roughly 100M parameters is out until a GPU host is available. |
| Fusion boundary | Calibrated probabilities. Raw scores from different families are not comparable, and learned-representation fusion defers the leakage question rather than answering it. |
| Leakage prevention | Speaker-grouped folds enforced in code, not convention — a test that fails if any fold shares a speaker with another. |
| Branches served | One, until P6. The demo serves the CNN and nothing else while the comparison runs. |
| Baseline compatibility | A regression test that reproduces the deployed candidate's frozen score on a fixed input, run in CI. |

**Risks**

- **Seed noise masquerading as a result.** Highest risk, and the reason for both the seed
  floor and the paired comparison. A single-seed table would likely show a "winner" whichever
  branch ran.
- **Encoder cost makes the branch unservable.** Measure CPU latency in P1, not P6, so the
  finding arrives before five heads are trained on it.
- **Speaker embeddings underperform.** ECAPA-TDNN and the rest are optimised for identity,
  not artifacts. Treat any gain as a hypothesis to test, not an expectation.
- **Scope creep back to 20 models.** The source document lists over 20 candidate encoders and
  13 classifiers. The phase gates, and the abandonment clauses in P3 and P4, exist to hold
  that back.
- **Evaluation set erosion.** Every extra branch is another chance to peek. The locked
  partition is touched once per freeze, and a freeze record names every candidate before
  predictions are inspected.

## Scope of the first implementation pull request

This document is the design record only; no code in this repository implements it. When P1
and P2 are approved, the first implementation PR should cover P1 interfaces and the cache
only — no encoder weights, no training, no dataset — so it stays reviewable in one sitting
and runs in CI without network access, a GPU or a checkpoint.

**New files**

- `src/voice_detector/embeddings/__init__.py`
- `src/voice_detector/embeddings/base.py` — the `EmbeddingExtractor` protocol, an
  `EmbeddingBatch` dataclass carrying array, clip index, labels and metadata, and a
  name-keyed registry.
- `src/voice_detector/embeddings/cache.py` — `embedding_fingerprint`,
  `embedding_cache_key`, shard read and write, mirroring `features.py`.
- `src/voice_detector/heads/__init__.py`
- `src/voice_detector/heads/base.py` — the `ClassifierHead` protocol and its
  aggregation-rule constant.
- `configs/embeddings.yaml` — `version: embeddings-v1`, one `wavlm_base` entry,
  `retain_frames: false`.
- `tests/test_embedding_cache.py` — the key is stable across runs and processes; it changes
  when any single fingerprint input changes, one parameterised case per input; a synthetic
  shard round-trips byte-identically; a reader raises when `meta.json` disagrees with the
  config it was handed.
- `tests/test_embedding_protocols.py` — an in-memory fake extractor and fake head satisfy the
  protocols; scores come back oriented `higher_more_spoof`; the clip aggregator reduces known
  window scores to the expected float64 clip score.

**Changed files**

- `src/voice_detector/scoring.py` — add the new aggregation-rule constant beside
  `LR_AGGREGATION_RULE` and `CNN_AGGREGATION_RULE`. No behaviour change.
- `.gitignore` — ignore `artifacts/embeddings/`.
- `docs/roadmap.md` and `docs/research-backlog.md` — link the phases to the backlog entries
  they close.
- `CHANGELOG.md`.

**Deliberately out of that PR**

- `wavlm.py` itself, and the `transformers` dependency. Adding a 94M-parameter encoder is its
  own reviewed change with its own licence and checksum record.
- Any training, calibration, fusion or stacking code.
- Any change to `configs/serving.yaml`, the API schema or the UI.
- Any new evaluation result or claim.

**Checks that PR must pass**

1. `uv run ruff check .`
2. `uv run pytest` in full. Every new test runs from a synthetic fixture in under a second,
   with no dataset, no network, no GPU, no encoder weights and no trained checkpoint —
   enforced by a fixture that fails the test if an outbound socket is opened.
3. `uv run voice-detector smoke --config configs/default.yaml`
4. The deployed-candidate regression test still reproduces its frozen score on a fixed input.

## Source

Extends the current two-branch system described in [`docs/pipeline.md`](pipeline.md) and
[`docs/model-card.md`](model-card.md), under the evaluation constraints in
[`AGENTS.md`](../AGENTS.md). Measured numbers quoted above come from
[`docs/evaluation-results-g2.md`](evaluation-results-g2.md) and
`configs/deployed_model_summary.yaml`; none are recomputed here.
