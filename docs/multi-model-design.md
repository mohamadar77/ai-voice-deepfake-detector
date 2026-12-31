# Multi-model voice deepfake detection PDR

Status: scope decided by the owner on 24 December 2026, see [Decisions and risks](#decisions-and-risks).
Design for future work; no code in this repository implements it, and nothing here approves building it.

## Summary

This PDR proposes extending the detector from two branches to a modular multi-model architecture, and recommends starting with one pretrained encoder rather than seven.

The research question is narrow: does combining pretrained speech representations with classical and deep classifiers detect unseen synthetic speech better than a 23.7K-parameter CNN trained directly on log-Mel spectrograms?

**Decided (24 December 2026).** The first scope is stage A only: the extractor, head and aggregator contracts, the content-addressed embedding cache, its configuration schema and dataset-free tests. No weights, no dataset, no evaluation access, nothing that can touch a frozen artifact. It is built after the Gate 1 transfer test on ASVspoof 2021 DF is reported, and building it needs a separate go-ahead. WavLM extraction and the five-head comparison follow it.

**Why staged, not broad.** The deployed model scores 11.77% EER on unseen attacks; another augmented seed of the same configuration scored 7.35% on the same endpoint — 4.42 percentage points apart. Two runs do not estimate variance, they only prove it is not negligible. Any comparison worth running therefore needs several seeds, a paired test on the same clips, and correction across the classifier grid, before anyone claims an improvement.

**And it is judged on new evidence.** The 2019 LA evaluation is REPORTED and immutable. Every experiment here is scored under a new Phase 2 freeze record with its own declared protocol. The test set is ASVspoof 2021 DF, which is only partly new: it reuses 2019 LA evaluation recordings, so any claim about new data rests on its Voice Conversion Challenge (VCC) part only. The Phase 1 numbers are a historical reference point, never extended and never recomputed.

## What exists today

Two branches are implemented in `src/voice_detector/`; one of them is served.

| Branch | Representation | Classifier | Served |
| --- | --- | --- | --- |
| Baseline | 20 MFCC + first-order deltas, mean and std pooling → 80-dim | `StandardScaler` + `LogisticRegression`, `class_weight: balanced` | No |
| CNN | 64-bin log-Mel, 401 frames per 4 s window | `CompactMelCNN`: conv 16/32/64 with BN + ReLU + max-pool, adaptive average pool, `Linear(64, 2)` — 23,650 parameters | Yes |

**The two branches share an audio input contract, not a preprocessing specification.** Decode, resample to 16 kHz, mono conversion and clip and window identity are common. Below that they diverge, and the difference matters for anything that proposes a third front-end.

|  | MFCC front-end | Log-Mel front-end |
| --- | --- | --- |
| Version | `mfcc-v2` | `mel-v1` |
| Declared in | `preprocessing.py`, `features.py` | `configs/cnn_study.yaml`, `cnn_dataset.py` |
| Short clips | n/a at the pooled-statistic level | repeat-pad, never zero-pad |
| Normalisation | `StandardScaler` over pooled training windows | per-mel-bin mean and std, fitted on training data |
| Head | Logistic regression | `CompactMelCNN` |

The repeat-padding is a recorded decision, not an implementation detail: `cnn_study.yaml` says zero-padding would reintroduce the silence and duration shortcut that option-D windowing removed. It and the train-fitted Mel normalisation are both part of the CNN’s inference contract.

A third front-end therefore gets its own version string and its own declared padding and normalisation policy. It does not inherit either of these, and nothing in this design assumes three representation families can share one preprocessing spec.

The served candidate is `cnn_augmented_seed1` at threshold −1.2519543. It scores 11.77% EER on unseen attacks (95% CI 10.28–13.04) and 3.70% on known algorithms (2.76–4.82). Score direction is frozen project-wide as `higher_more_spoof`, and each family declares its own window-to-clip rule — `mean_window_decision_function` for the baseline, `mean_window_logit` for the CNN.

**One correction to the source proposal.** It states 399 frames for a 4-second segment. The spectrogram has 401: the transform is centred, so the width is `1 + 64000 // 160`. *Corrected 2026-12-24:* this page said 398, which is the nominal, non-centred count in `cnn_dataset.py`. Everything else the proposal says about the current branches matches the repository.

## Goals and non-goals

The extension succeeds if it answers whether complementary representations generalise better, without disturbing anything already reported.

**Goals**

- Add a reusable embedding-extraction layer between shared preprocessing and classifiers, so one representation can feed several models.
- Measure whether pretrained speech representations beat the current features on unseen attacks, with seed variance quantified.
- Keep the existing baseline and the deployed CNN reproducible, byte-for-byte, from the same commands.
- Preserve the locked evaluation protocol and the partition discipline in `AGENTS.md` without exception.
- Make every new branch independently trainable, evaluable and disableable.

**Non-goals**

- Beating a published ASVspoof leaderboard. Results stay labelled as project evaluation on a subset.
- Replacing the deployed model. A swap is a separate, reviewed decision with its own evidence.
- Running every candidate encoder in the proposal. Section 4 of the source document lists 20-plus models; this milestone implements one.
- GPU training. The reference host is Linux x86\_64 CPU, so encoder choice is bounded by CPU inference cost.
- Changing the public API response shape before a second branch is actually served.
- Reusing or extending the Phase 1 freeze record. It is REPORTED and immutable; new work gets a new declared protocol and a freeze record of its own.

## High-level design

```text
                       Audio input contract
            decode | resample 16 kHz | mono | clip and
                        window identity
                                |
      +-------------------------+-------------------------+
      |                         |                         |
  MFCC front-end         Log-Mel front-end          WavLM front-end
  mfcc-v2                mel-v1                     own version string
  pooled statistics      repeat-pad, no zeros       own padding policy
  StandardScaler         train-fitted mel norm      proposed, stage B
      |                         |                         |
  Logistic regression    CompactMelCNN              Five heads
  baseline               deployed                   LR, SVM, XGBoost, MLP
      |                         |                         |
      +-------------------------+-------------------------+
                                |
                           Clip scores
                   higher means more synthetic
                                |
           Threshold on dev_threshold; calibration in stage G
                                |
                 Weighted soft voting, then stacking
                                |
                 Flagged spoof-like, or not flagged
```

What is shared is the audio input contract at the top and the scoring spine at the bottom. The middle is not shared and must not be drawn as if it were: each front-end owns its own version string, padding policy and normalisation, and WavLM gets its own rather than inheriting either existing one.

The structural change is the embedding layer itself — a representation produced once and consumed by several heads, instead of each branch owning its features end to end. Below the head row everything is common, so adding a branch adds a score to fuse, not a second pipeline.

## Low-level design

The new surface goes in subpackages; nothing existing moves. `src/voice_detector/` is flat today (`baseline.py`, `cnn_train.py`, `features.py`), and relocating those modules would break every recorded artifact path for no measurable gain.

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

Five contracts, each a `Protocol` in the style of `scoring.py`, which already keeps the FastAPI app free of torch.

| Contract | Takes | Returns |
| --- | --- | --- |
| `EmbeddingExtractor` | decoded 4 s window batch, 16 kHz mono | pooled `(B, D)` or frame-level `(B, T, D)`, plus a metadata dict |
| `ClassifierHead` | an embedding array and its metadata | per-window score, oriented `higher_more_spoof` |
| `ClipAggregator` | per-window scores and their clip index | one float64 score per original clip |
| `Calibrator` | raw clip scores, fitted on reserved development data only | calibrated probability, plus the fit’s parameters |
| `FusionModel` | named clip-level outputs from each branch | ensemble score and per-branch contribution metadata |

`ClipAggregator` is the one that must not be re-invented. `scoring.py` already declares `LR_AGGREGATION_RULE` and `CNN_AGGREGATION_RULE`; each new head declares its own constant there and the scorer asserts it, exactly as `cnn_scoring.py` asserts `input_policy.eval_aggregation`.

### Configuration

Two new versioned files under `configs/`, never CLI defaults:

- `configs/embeddings.yaml` — `version`, then per extractor: checkpoint id and revision, sample rate, layer index or layer-weighting scheme, pooling (`mean`, `mean+std`, `attention`), normalisation, and whether frame-level output is retained.
- `configs/ensemble.yaml` — `version`, the branch list with each branch’s calibration method, the fusion method, fold count and the grouping key for out-of-fold stacking.

Both follow the `preprocessing.version` precedent: bumping any value bumps the version string, and loading rejects a bundle whose recorded version differs.

### Embedding cache

Extraction is the expensive step on CPU, so it is cached and the cache is content-addressed, reusing the `preprocessing_fingerprint` and `feature_cache_key` pattern in `features.py`.

- **Fingerprint inputs.** `embedding_fingerprint` hashes, in a fixed order: the preprocessing fingerprint of the front-end in use; the split’s content digest; the encoder id, checkpoint revision and weights checksum; the layer selection; the pooling mode; the output dtype; the normalisation mode and the identity of the split its statistics were fitted on; the padding and window policy; the test condition, with its transform settings, seed and codec version; any training augmentation; a hash of the normalisation statistics; and the package version. Anything that can change a float in the shard is in the hash, or the cache is unsound. *Corrected 2026-12-24:* the first version of this list left out the condition, the augmentation and the statistics hash, so clean and noisy embeddings of one split would have shared a key. The architecture plan’s cache-key rule already required them.
- **The content digest is role-independent**, as `features._CONTENT_FIELDS` already is: clip id, label, official split and audio checksum, and deliberately not `development_role`. Reservation roles do not change a single float, so freezing or revising them must not invalidate every cached shard. The full manifest hash is recorded in the sidecar for provenance, not mixed into the key.
- **Path.** `artifacts/embeddings/<encoder>/<key>/<split>.npz` — the array, the per-window clip index and a sidecar `meta.json` holding every fingerprint input in full, plus the manifest hash, git commit, dependency versions, torch version, device and the wall-clock cost of extraction.
- **Loading refuses on mismatch.** A reader recomputes the fingerprint from the config it was handed and raises if it differs from `meta.json`, in the style of the `expected_bundle_hash` tripwire in `configs/serving.yaml`. A silently stale shard is the one failure mode that would corrupt every downstream number without any test going red.
- **Reproducibility is defined at three levels**, because byte-identity of an `.npz` is not a sound requirement — it is a ZIP container whose bytes depend on container metadata and runtime details. Same runtime: exact array equality. Across runs: a canonical content hash over the normalised array buffer and the metadata, which is what the sidecar records and what tests assert. Across hosts: an explicit numerical tolerance, declared in the config, since CPU kernel differences and not the code are the likely source of drift.
- **Frame-level shards** are written only when `retain_frames: true`, and are off by default. The size ratio is the frame count divided by the pooling expansion. The frame count is the encoder’s, not the log-Mel front-end’s: WavLM Base steps every 320 samples, so a 4-second window gives 199 frames, about 199x for mean pooling and about 100x for `mean+std`, which doubles the pooled dimension.
- **Ignored by git**, as `AGENTS.md` requires for feature caches.

### CLI

Three subcommands, named like the existing ones (`extract-features`, `train-lr`, `train-cnn`, `eval-freeze`, `eval-score`):

1. `embed-extract --config configs/embeddings.yaml --encoder wavlm_base --split train` — writes a cache shard and prints its key.
2. `train-head --config configs/embeddings.yaml --head linear_lr --seed N` — fits one head on a cached shard, selects on development data, writes a bundle whose run record holds what `AGENTS.md` requires (see artifact versioning below).
3. `fuse-fit --config configs/ensemble.yaml` — fits calibration and fusion weights on reserved development data, emits a frozen ensemble artifact.

Evaluation keeps the `eval-freeze`, `eval-score`, `eval-report` workflow, but not unchanged. A new branch needs its own bundle type and scorer: `eval_scoring.py` knows only the MFCC baseline and the CNN. A second dataset needs more, and the Gate 1 transfer test needs it first:

- a loader that writes a manifest for the new dataset; today’s builder reads only 2019 LA;
- slices by source database, codec and vocoder; the prediction store and report filter only by attack, partition and duration;
- a way through the parity gate: an evaluation run needs a development store under the same freeze record, which pins one manifest, and DF has no development clips;
- its own settings folder, because the 2019 LA settings are frozen.

The contracts proposed in [`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md) would also put the dataset into the freeze record and every prediction row. They are not adopted.

## Evaluation and leakage controls

The Phase 1 evaluation is closed, and nothing here reopens it.

**The Phase 1 boundary.** `docs/research-backlog.md` states it without qualification: the locked 2019 LA evaluation stays REPORTED and immutable, no Phase 2 experiment may tune, select, threshold or re-inspect against it, and a new test set is a new declared protocol with its own freeze record, never an extension of the Phase 1 one. `docs/evaluation-protocol.md` §8 adds that inspecting evaluation predictions beyond the report needs separate explicit owner authorisation with a declared specification.

An earlier draft of this PDR proposed adding WavLM candidates as new ids in the existing freeze record. That was wrong and is withdrawn. Every experiment below runs under a **new Phase 2 freeze record**, in the same `DRAFT → FROZEN → SCORED → REPORTED` workflow the harness already implements, against a test set declared in that record. The Phase 1 numbers are read as a historical reference point, never recomputed and never extended.

**Test set (decided 24 December 2026).** The Gate 1 transfer test and stage C both use ASVspoof 2021 DF.

- DF reuses recordings from the 2019 LA evaluation partition, so that part is not independent evidence. Any claim about new data rests on the VCC part only. That part comes from voice conversion systems and has 26 speakers ([overview paper](https://arxiv.org/html/2210.02437v3), read 24 December 2026). Some of those systems still generate speech with text-to-speech: five in VCC 2020, one of them a baseline, chain speech recognition with it ([VCC 2020 overview](https://arxiv.org/abs/2008.12527), Table 2, read 24 December 2026).
- By stage C, DF has been scored once by the transfer test. Stage C is therefore a second look at it, and its protocol must say so.
- What the transfer test scores and reports is declared in its own protocol and is still open.
- Choosing DF does not approve downloading it.

**Partition discipline, by reservation role.** The project splits development data deliberately and this PDR must name which role it uses where. `select` holds 15 development speakers and drives features, model settings and checkpoint selection. `threshold` holds 5 and is opened only after candidate bundles are fixed, to set the operating point. Every clip of a speaker carries one role, so no voice informs both a model choice and its operating point.

The data flow for a new branch is therefore:

1. Fit heads, scalers and any normalisation statistics on the **training** partition only.
2. Use **`dev_select`** for model selection and checkpoint selection only.
3. Freeze the candidate bundles and the calibration artifacts.
4. Open **`dev_threshold`** only then, and only to choose the operating threshold.
5. Score once against the new Phase 2 test set named in its freeze record.

Calibration is not fitted in stage C at all: that stage compares raw scores and EER, which needs none, and fitting a calibrator on the same speakers that selected the head would flatter it. Calibration arrives in stage G, fitted on reserved development data, as `AGENTS.md` requires. No split does double duty: `dev_select` is never used for both selection and calibration, and `dev_threshold` stays reserved for the operating point alone. Those two roles already hold all 20 development speakers (15 and 5), so stage G needs a further speaker-grouped reservation, declared before any fitting. How to make it is open.

An encoder is a pretrained artifact, not a fitted one, so loading it is not a partition violation. Any layer weighting or pooling learned from data is, and is fitted on training data only.

**Seeds, and how branches are compared.** Two sources of uncertainty, reported separately, and neither one decides alone. This is `docs/research-backlog.md` backlog item 13 — paired statistical analysis with multiple-comparison control — pulled forward from Gate 3, because the comparison it governs starts here.

**Seed variability.** The two recorded CNN runs differ by 4.42 percentage points of EER on the same unseen-attack endpoint. Two runs estimate nothing; they show only that the spread is not negligible. Every cell in the experiment grid runs at least three seeds, five where compute allows, and reports every per-seed value with the median, the range and the standard deviation across seeds. A table that prints one number per cell is not accepted.

**Test-sampling uncertainty.** Branches are compared paired on the same clips: for each bootstrap resample, drawn by speaker group, compute both branches’ metric on that resample and take the difference, then report the median paired difference with its 95% interval. This captures which clips and speakers happened to be in the test set. It captures nothing about training-seed variability — a paired interval can exclude zero for two configurations whose seed spreads overlap completely.

**One primary comparison, declared in advance.** Five heads across several conditions is a multiple-comparison problem, and an unadjusted interval that excludes zero will do so by chance somewhere in that grid. The protocol therefore declares, before scoring, a single primary comparison: the head selected on `dev_select` against the deployed CNN, on the new test set’s main endpoint, which for DF is EER on the VCC part. The CNN side is one fixed model, `cnn_augmented_seed1`, so every head seed is paired against that same model; this shows the head’s seed spread, not the CNN’s. “Clean unseen attacks” is 2019 LA’s grouping and does not carry over to a transfer set. Every other cell is secondary and reported descriptively, or carries a Holm correction across the declared family. Which it is goes in the freeze record, not in the write-up afterwards.

**What counts as better.** A branch is promoted when the primary paired interval excludes zero after correction *and* no individual seed contradicts its direction. “Larger than the seed spread” was not a decision rule — standard deviation, range and the gap between medians are not interchangeable — so the rule is stated concretely: the paired difference is computed for each head seed, every one of them is reported, and promotion needs the corrected primary interval to exclude zero with all per-seed differences sharing its sign. Where a hierarchical bootstrap over both seeds and speaker groups is affordable, the protocol declares that instead and promotes on its interval. Where the seeds disagree in sign, the result is inconclusive and nothing is promoted.

No branch is described as statistically superior on the strength of an unadjusted interval. Phase 1 treats between-candidate comparisons as descriptive, and nothing here upgrades those earlier numbers retroactively.

**Stacking.** The meta-classifier never sees predictions from a base model trained on the same samples. Split training speakers into folds, train each base model without its held-out fold, predict that fold, fit the meta-classifier on the pooled out-of-fold predictions, refit the base models on the full permitted training data, then freeze and evaluate once. Grouping is by speaker, not by clip, because windows and augmented copies of one clip are not independent.

**Metrics.** Unchanged from the current protocol: EER, ROC AUC, balanced accuracy, macro F1, human false-positive rate, synthetic detection rate, class counts and confusion matrices, with 95% speaker-grouped bootstrap intervals and unseen attacks reported separately from known algorithms.

**Conditions.** The existing protocol declares five, and the stage C protocol keeps all five with the same meanings: `clean`, `codec_opus_24k`, `noise_20db`, `noise_10db` and `silence_trim`. The first four are robustness conditions. `silence_trim` is a shortcut diagnostic, not a robustness claim, and must stay labelled that way — it is the condition that exposed the deployed model’s sensitivity to silence removal, so it is exactly the one a new front-end has to be measured on.

Transformations are applied to both classes and the same underlying clips, with frozen parameters and per-clip seeds derived as `derive_clip_seed` already does. A branch not evaluated under all five is not comparable to the deployed one. The transfer test declares its own conditions.

## Serving design

Serving changes last, and only once a second branch has earned a place. The current contract already has the right shape to extend.

**What stays.** `configs/serving.yaml` keeps pinning one `candidate_id` with `expected_bundle_hash` and `expected_threshold` tripwires, and the service still refuses to start if a bundle differs from either. Multi-model serving turns that single pin into a list of pins; it does not relax the check.

**Response schema.** `ScoreResponse` currently returns one `score`, `model_id`, `aggregation_rule` and `bundle_hash`. The extension adds a `branches` object keyed by branch id, each carrying that branch’s own score, threshold, aggregation rule and bundle hash, plus a `fusion` object naming the method and its version. The top-level `score` becomes the fused score.

**Score versus probability.** The existing fields stay honest about this and must keep doing so. A raw score and a calibrated probability are separate fields; `confidence` is not added until its meaning is defined and validated on reserved development data. The UI keeps rendering “flagged spoof-like” and “not flagged”, never “real” or “fake”.

**Loading.** Branches load lazily and independently. A branch whose checkpoint is absent reports unavailable in `/models` rather than failing the service, so a demo host without a WavLM checkpoint still serves the CNN.

**Budgets to measure before anything is served.** WavLM Base is roughly 94M parameters against the CNN’s 23.7K, on a CPU-only reference host running `torch_threads: 1`. Per-clip latency, peak resident memory and throughput under `max_concurrent_scoring: 1` all need measuring at the end of stage B, before any head is trained, not at the end of stage G — if a single encoder forward pass blows the demo’s latency budget, that changes which branches are worth serving at all.

## Delivery plan

This work is backlog item 3, SSL front-ends, and it sits inside the Phase 2 gate structure that `docs/research-backlog.md` already defines. It does not introduce a parallel numbering of its own. An earlier draft of this PDR did, and that is withdrawn.

**Sequencing, as decided.** Item 3 belongs to Gate 2, whose prerequisite is Gate 1 reported: the ASVspoof 2021 DF transfer test, so that a transfer baseline exists to compare against. The owner keeps that prerequisite, and has also placed stage A after the transfer test, although as Gate 0 work it could have started earlier. The gates in [`research-backlog.md`](research-backlog.md) are otherwise still proposed.

| Stage | Gate | Deliverable | Exit |
| --- | --- | --- | --- |
| A Interfaces and cache | 0, built after Gate 1 is reported | Extractor, head and aggregator contracts; content-addressed cache; config schema; dataset-free tests. The calibrator and fusion contracts are deferred to stage G, where they are first used | Tests pass with no weights, no dataset and no network; cache key provably sensitive to each fingerprint input |
| B WavLM extractor | 2, after Gate 1 is reported | WavLM Base behind the contract, checkpoint and checksum pinned, extraction validated, CPU latency and memory measured | Extraction reproduces to the declared tolerance; per-clip encoder cost is on the record before any head is trained |
| C Head comparison | 2 | Five heads over identical embeddings, 3 to 5 seeds each, against **both** existing reference points | New Phase 2 freeze record scored once, stated as a second look at DF; primary paired comparison reported with correction and seed spread |
| D Representation diversity | 2 | wav2vec 2.0 and HuBERT under the same protocol; frame-level shards retained | A paired gain survives correction, or the direction is abandoned on the record |
| E Temporal models | 2 | BiLSTM, attention pooling, Transformer encoder over frame-level embeddings | Temporal modelling beats pooled embeddings on the same encoder, or is dropped |
| F Dedicated anti-spoofing | 2 | AASIST as a comparator; RawNet2/3 and LFCC-LCNN if compute allows | AASIST scored under all five conditions against the deployed CNN |
| G Fusion, calibration, serving | 3 | Calibrator and fusion contracts; calibrated soft voting, weighted voting, speaker-grouped out-of-fold stacking; multi-branch API | Ensemble beats every individual branch on the primary paired comparison, and latency fits the demo budget |

**Both reference points are kept, not one.** Stage C compares the heads against the MFCC + logistic regression baseline *and* the deployed `CompactMelCNN`. Comparing only against the CNN would leave it impossible to tell a better representation from a better classifier, which is the question the stage exists to answer.

Stages D and E carry an explicit abandonment clause. The source proposal’s closing section says the objective is not to maximise the number of models, and that only holds if a stage can end in a recorded negative result rather than in more models.

Stage F may run before D if the owner prefers it. AASIST is the strongest published comparator in the set, so an early read on how far the compact CNN sits from a purpose-built detector is arguably worth more than a third self-supervised encoder.

## Decisions and risks

The owner answered all eleven decisions on 24 December 2026. They set the scope and the rules; none of them approves code, a download or a scoring run.

| Decision | Answer |
| --- | --- |
| **Which test set stage C scores against** | ASVspoof 2021 DF, under a new Phase 2 freeze record, stated as a second look; claims about new data rest on its VCC part. The 2019 LA evaluation partition itself is not an option: it has been scored and reported, and a new freeze record does not make it independent again. The protocol must still name the evaluation manifest and its inclusion rules, the primary metric and its exact subset, how codec and vocoder slices are reported, and which frozen Phase 1 bundles supply the reference predictions. The authorisation clause in `evaluation-protocol.md` §8 covers inspecting predictions beyond the report; it is not permission to score new candidates for a promotion decision. |
| **Gate sequencing** | Gate 2 keeps its Gate 1 prerequisite: the DF transfer test runs and is reported first. |
| Scope of the first stage | Stage A only: interfaces, cache, configuration, tests. No WavLM, no heads, no dataset, no weights. Built after the transfer test is reported. |
| Labels inside the embedding batch | Keep the current convention, labels beside features, as `SplitFeatures` has them. One rule for old and new code, and nothing to migrate. |
| Primary comparison | One, declared before scoring: the `dev_select`-chosen head against the deployed CNN, on EER on the VCC part of DF. Every other cell is descriptive, or Holm-corrected across the declared family. |
| Calibration data | Reserved development data, in stage G. `dev_select` is for selection only and `dev_threshold` for the operating point only, so a further reservation is needed; how to make it is open. |
| Pooled or frame-level storage | Both, with frame level behind `retain_frames: true` and off by default. |
| Artifact versioning | Reuse the existing bundle record and add encoder checkpoint id, revision, layer, pooling and padding policy. The record does not yet hold all that `AGENTS.md` requires: at commit `8cf97b0` neither the CNN nor the baseline run record has dependency versions or hardware, and the CNN record also has no manifest hash ([#141](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/141)). |
| Compute budget | CPU only, so Base-size encoders only. Anything beyond roughly 100M parameters is out until a GPU host exists. |
| Fusion boundary | Calibrated probabilities. Raw scores from different families are not comparable, and learned-representation fusion defers the leakage question rather than answering it. |
| Branches served | One, until stage G. The demo serves the CNN and nothing else while the comparison runs. |

**Risks**

- **Seed noise masquerading as a result.** Highest risk, and the reason for both the seed floor and the paired comparison. A single-seed table would likely show a “winner” whichever branch ran.
- **Encoder cost makes the branch unservable.** Measure CPU latency in stage B, not stage G, so the finding arrives before five heads are trained on it.
- **Speaker embeddings underperform.** ECAPA-TDNN and the rest are optimised for identity, not artifacts. Treat any gain as a hypothesis to test, not an expectation.
- **Scope creep back to 20 models.** The source document lists over 20 candidate encoders and 13 classifiers. The phase gates, and the abandonment clauses in stages D and E, exist to hold that back.
- **Evaluation set erosion.** Every extra branch is another chance to peek. The locked partition is touched once per freeze, and a freeze record names every candidate before predictions are inspected.

## Scope of the first implementation pull request

This document is the design record only; no code implements it. When building stage A is approved, the first implementation PR covers that stage and nothing else — contracts, cache, configuration and tests, with no encoder weights, no dataset and no evaluation access — so it stays reviewable in one sitting and runs in CI offline.

**New files**

- `src/voice_detector/embeddings/__init__.py`
- `src/voice_detector/embeddings/base.py` — the `EmbeddingExtractor` protocol, an `EmbeddingSpec` carrying every value that can change a float (encoder id, checkpoint revision, weights checksum, layer, pooling, dtype, normalisation with the split and hash of its statistics, padding and window policy, test condition and augmentation with their settings and seed), the batch type, and a name-keyed registry.
- `src/voice_detector/embeddings/cache.py` — `embedding_fingerprint`, `embedding_cache_key` over a role-independent content digest, canonical content hashing, shard read and write, mirroring `features.py`.
- `src/voice_detector/heads/__init__.py`
- `src/voice_detector/heads/base.py` — the `ClassifierHead` and `ClipAggregator` protocols and their aggregation-rule constant.
- `configs/embeddings.yaml` — `version: embeddings-v1`, one `wavlm_base` entry, `retain_frames: false`, an explicit padding policy of its own, and the cross-host numerical tolerance.
- `tests/test_embedding_cache.py` — the key is stable across runs and processes; it changes when any single fingerprint input changes, one parameterised case per input, including the test condition; it does **not** change when `development_role` does; a synthetic shard round-trips to the same canonical content hash; a reader raises when `meta.json` disagrees with the config it was handed.
- `tests/test_embedding_protocols.py` — an in-memory fake extractor and fake head satisfy the protocols; scores come back oriented `higher_more_spoof`; the clip aggregator reduces known window scores to the expected float64 clip score.

**Changed files**

- `src/voice_detector/scoring.py` — add the new aggregation-rule constant beside `LR_AGGREGATION_RULE` and `CNN_AGGREGATION_RULE`. No behaviour change.
- `docs/research-backlog.md` — link stage A to backlog item 3 and to the Gate 0 foundation work, so the gate structure stays the single source of sequencing.
- `CHANGELOG.md`.

**Deliberately out of that PR**

- `wavlm.py` itself, and the `transformers` dependency. Adding a 94M-parameter encoder is its own reviewed change with its own licence and checksum record.
- Any training, calibration, fusion or stacking code.
- Any change to `configs/serving.yaml`, the API schema or the UI.
- Any new evaluation result or claim.

**Checks that PR must pass**

1. `uv run ruff check .`
2. `uv run pytest` in full. Every new test runs from a synthetic fixture in under a second, with no dataset, no network, no GPU, no encoder weights and no trained checkpoint — enforced by a fixture that fails the test if an outbound socket is opened.
3. `uv run voice-detector smoke --config configs/default.yaml`
4. The deployed-candidate regression test still reproduces its frozen score on a fixed input

This design was reviewed in [pull request #138](https://github.com/mohamadar77/ai-voice-deepfake-detector/pull/138), which adds the document, its index row and a changelog entry. The implementation pull request described above needs its own go-ahead.

## Source

Extends the current two-branch system described in [`pipeline.md`](pipeline.md) and
[`model-card.md`](model-card.md), under the evaluation constraints in
[`../AGENTS.md`](../AGENTS.md) and [`evaluation-protocol.md`](evaluation-protocol.md).
Gate structure and Phase 2 sequencing follow [`research-backlog.md`](research-backlog.md);
the development reservation follows [`data.md`](data.md). Measured numbers quoted above
come from [`evaluation-results-g2.md`](evaluation-results-g2.md) and
`configs/deployed_model_summary.yaml`; none are recomputed here.
