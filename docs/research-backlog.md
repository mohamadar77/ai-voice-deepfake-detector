# Post-graduation research backlog (Phase 2)

Owner: Mohamad Abo-Ras. Created 13 October 2026.

Phase 1 is the graduation release. It was **presented on 5 November 2026** and
delivers a complete, scientifically credible AI application with a demonstration. It
was released as `v0.1.0` on 16 December 2026, with three waivers: see
[`../TODO-Plan.md`](../TODO-Plan.md) for the sign-off record and
[`roadmap.md`](roadmap.md) for what stays open. The Phase 1 evidence stays frozen.

Phase 2 extends that validated foundation into a stronger, more generalizable
detection system, with experiments suitable for potential publication. This file is
the **separate backlog** for Phase 2. Nothing here is a Phase 1 task unless it is
pulled through the gate below.

**Phase 1 / Phase 2 decision table** (owner, 13 October 2026):

| Area | Decision |
| --- | --- |
| MFCC + Logistic Regression | Keep (Phase 1) |
| CNN | Keep (Phase 1) |
| Development/test separation | **Mandatory** |
| Unseen-attack evaluation | **Mandatory** |
| Silence-shortcut investigation | Keep (Phase 1) |
| REST API + simple UI | Keep (Phase 1) |
| Containerization | Keep (Phase 1) |
| Advanced pretrained models (wav2vec 2.0 and others) | Defer to Phase 2 |
| Additional research datasets | Defer, unless already committed by the proposal *and* feasible (see the pull gate) |
| RAG evidence assistant | Defer (no-go for this release, #37) |
| Extensive hyperparameter optimization | Defer. Phase 1 keeps the small declared tuning budget (three LR settings; one CNN architecture) |

**Defer the research features, not the architecture's ability to support them.**
Phase 1 keeps datasets, model interfaces, preprocessing and experiment tracking
modular (next section).

GitHub milestone: *Phase 2: post-graduation research (backlog)*. Issues are minted
there only when an item is picked up; #38 and #39 already live there.

## What Phase 1 must preserve for Phase 2

These are Phase 1 obligations, cheap now and expensive to recreate later. They are
small design rules, not extra features:

- **Modular datasets.** A dataset enters the system only as a manifest with the
  canonical schema (`docs/data.md`): clip, speaker, source, attack, label, split and
  provenance. Dataset-specific parsing (today the LA protocol and audio layout) stays
  inside its own builder. Features, training, evaluation and serving consume the
  manifest, never raw dataset layouts. Adding 2021 DF or In-the-Wild later should
  mean writing a new builder, not touching the pipeline.
- **Experiment tracking.** Every run writes a JSON run record: config, seed, commit,
  manifest hash, preprocessing version, runtime, hardware and the paths/hashes of
  predictions and metrics. The planned SQLite `runs` table that Phase 2 comparisons
  would query is not implemented (#54), so Phase 2 starts from the JSON records and
  the retained archive.
- **Versioned preprocessing.** `PREPROCESSING_VERSION` / config versions per feature
  type (`mfcc-v2`, the log-Mel spec in #33). New front-ends get new versions; the
  existing ones are never mutated.

- **Model-agnostic interfaces.** The `Scorer` protocol, the versioned bundle format
  and `PREPROCESSING_VERSION` let a new front-end or classifier plug into the same
  locked evaluation harness without forking it.
- **Archived evidence.** Keep the frozen bundles, freeze records, per-clip
  predictions (clip × condition × model), run records and the manifest, with
  SHA-256 checksums in a retained location outside Git (TODO §10). Phase 2
  comparisons need the exact Phase 1 numbers, not re-runs.
- **The evaluation harness (#35) as a reusable component.** New test sets
  (2021 DF, In-the-Wild) are new *conditions/datasets* in the same
  `DRAFT → FROZEN → SCORED → REPORTED` workflow, with their own freeze records.
- **Negative results and deviations** stay recorded in Phase 1 documents. Phase 2
  never silently replaces them.

## Pulling backlog items into Phase 1 (progress gate): CLOSED

> **Closed 2026-11-06.** This gate can no longer admit anything. Both of its hard
> deadlines are spent (declaration before the 22 October G2 freeze; completion
> before the 26 October feature freeze), and the presentation it was protecting was
> delivered on 5 November 2026. Nothing may now be pulled into Phase 1: the locked
> evaluation is REPORTED and the remaining Phase 1 work is release closure, not new
> evidence. The conditions and candidate ranking below are kept unchanged as the
> historical record of how the gate was meant to work, and as the starting priority
> order for Phase 2 — items 1, 3 and 4 of the ranking are now Phase 2 Gate 1 and
> Gate 2 work. Links to this section from [`../TODO-Plan.md`](../TODO-Plan.md) and
> [`roadmap.md`](roadmap.md) should be read as pointing at a closed mechanism.

The owner may pull a backlog item into Phase 1 if progress is good. A pull is
allowed only when **all** of the following hold, and it is recorded in the
architecture plan decision log before work starts:

1. **The critical path is ahead.** Every P0–P2 item in the [roadmap](roadmap.md) is
   done, P3 is on its forecast, and the pull does not consume the G4/G5 reserve.
2. **It fits the freeze rules.**
   - Anything that adds a *candidate model, metric or test condition* to the locked
     evaluation must be declared before the G2 freeze (forecast 22 Oct).
   - A *scoring-only* addition on already-frozen bundles, such as a new external
     test set, may come after the freeze, under its own freeze record, and is
     reported separately.
3. **It finishes before the 26 October feature freeze.** After that, there are no
   new models, datasets or extensions; that is a proposal commitment.
4. **It never changes Phase 1 results.** Frozen bundles, thresholds and locked
   results stay as reported. A pulled item adds evidence; it does not replace
   evidence.
5. **It has a bounded estimate and a stop rule.** If it is not done by its
   timebox, it returns to the backlog and is disclosed as incomplete.

**Pull candidates, in order:**

| Order | Item | Why first | Freeze constraint |
| --- | --- | --- | --- |
| 1 | Second CNN seed pair (variance) | Already in the Phase 1 plan as conditional; Kaggle/Colab makes it cheap | Declared seeds are frozen at G2 |
| 2 | #38 min t-DCF | 2–3 h; literature comparability | Declare the metric before the G2 freeze |
| 3 | 2021 DF scoring-only transfer (backlog item 1) | Committed by the proposal (RQ2); "already committed and feasible" | Its own freeze record after G2; done by 26 Oct; scored on the host only |
| 4 | #39 matched-input control | Strengthens the feature-versus-architecture claim | Must be a declared candidate by the G2 freeze |

Advanced pretrained models, new non-proposal datasets and calibration are **not**
pull candidates for Phase 1.

## Phase 2 research gates (proposed, 6 November 2026 — not yet approved)

Gates, not dates. Each one states what must be true before it starts and what it has
to produce to be finished; none of them promises a schedule. **Status: proposed.**
They were drafted from the Phase 2 readiness work order and need the owner's
approval before they govern anything; until then the prioritized backlog below is
still the operative scope and these gates are a structuring proposal over it.

The gates do not change the Phase 1 boundary: the locked 2019 LA evaluation stays
REPORTED and immutable, and no Phase 2 experiment may tune, select, threshold or
re-inspect against it. A new test set is a new declared protocol with its own freeze
record, never an extension of the Phase 1 one.

### Gate 0 — Foundation

**Prerequisites:** Phase 1 evidence preserved and locatable (frozen bundles, freeze
records, per-clip predictions, run records, manifest, with checksums, per "What
Phase 1 must preserve for Phase 2" above).
**Work:** dataset-agnostic ingestion and provenance contracts; run identity and
artifact integrity; the evaluation safeguards carried over as reusable components
rather than LA-specific code. The proposed foundation contracts are recorded in
[`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md) under
"Proposed Phase 2 foundation contracts".
**Exit:** a clean Phase 2 workspace can reproduce and inspect the Phase 1 evidence,
and can ingest a new dataset, without any risk to a Phase 1 artifact. No training
and no dataset download is needed to pass this gate.

### Gate 1 — Cross-domain generalization

**Prerequisites:** Gate 0 passed; the transfer protocol declared before scoring.
**Work:** backlog item 1 (ASVspoof 2021 DF transfer, scoring-only on the frozen
Phase 1 bundles) with the 2019/2021 source-overlap audit; optionally item 2
(In-the-Wild / WaveFake) if the owner approves the data and terms separately.
**Exit:** a protocol-compliant, traceable account of transfer performance **and its
limitations**, with overlapping and no-overlap subsets reported separately where the
organizers' source maps allow, and described as a transfer test rather than an
independent one wherever sources overlap. A collapse is a valid result.

### Gate 2 — Model and robustness research

**Prerequisites:** Gate 1 reported, so a transfer baseline exists to compare against.
**Work:** backlog items 4 (shortcut-robust training), 6 (matched-input controls,
#39), 12 (stronger baselines and ablations), 3 (SSL front-ends) and 9 (additional
seeds), each under its own declared protocol and freeze.
**Exit:** fair, repeatable comparisons under the new protocols, with equal budgets
per model family, uncertainty reported, and compute and inference cost stated
alongside accuracy. Any comparison that cannot state its budget is not finished.

### Gate 3 — Reliability and publication readiness

**Prerequisites:** Gates 1 and 2 reported.
**Work:** backlog items 5 (calibration and abstention, only if a probability output
is an explicit objective), 13 (paired statistical analysis with multiple-comparison
control), 11 (modern generators), 7 (min t-DCF, #38), and a literature and novelty
review at that time.
**Exit:** a defensible research package and an evidence-based decision about
publication. **Publication is not guaranteed and novelty is not assumed**; the
"Publication framing" section below stays a draft until this gate says otherwise.

## Backlog, in priority order

| # | Research item | Question it answers | Preconditions and rules |
| --- | --- | --- | --- |
| 1 | **Cross-domain transfer: ASVspoof 2021 DF** (scoring-only on frozen Phase 1 bundles) | Proposal RQ2, second domain: does a 2019-LA-trained detector survive new vocoders and codecs? | The proposal already names it. Predeclare the subset before scoring. Audit 2019/2021 source overlap with the organizers' metadata; correlated sources are not independent evidence. Report the official DF EER per codec/vocoder slice. Report the full set and, when the organizers' source maps allow, an overlapping and a no-overlap subset as separate results; keep the complete protocol rather than dropping or balancing examples, and describe the result as a transfer test, not an independent one, wherever sources overlap. If access or time fails, record it as not run (as RQ2 already is). Phase 1 bundles stay frozen. References, checked 2026-10-27: [challenge repository and scoring scripts](https://github.com/asvspoof-challenge/2021) and [DF dataset card](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF) (both reachable); the [official 2021 release page](https://www.asvspoof.org/index2021.html) returned HTTP 503 on that date and should be rechecked. |
| 2 | **Real-world generalization: In-the-Wild** (Müller et al., 2022) and/or **WaveFake** | Does benchmark performance predict performance on real public-figure deepfakes? | A new dataset needs owner approval and a terms check. Label it an external test, not population-wide. WaveFake has limited speaker diversity (noted in the proposal). |
| 3 | **SSL front-ends** (frozen wav2vec 2.0 / XLS-R / WavLM embeddings + linear or MLP head) | Proposal RQ3: the accuracy versus inference-cost tradeoff against MFCC+LR and the CNN | External pretraining puts the results in a separate setting from the challenge rules; label them accordingly. Cache embeddings. GPU via Kaggle/Colab under the external-compute protocol. |
| 4 | **Shortcut-robust training** (silence-trimmed or VAD-cropped training, duration-balanced sampling) | Can the Phase 1 silence/duration shortcut be removed without collapsing detection? | Builds directly on the #6/#34 findings. A new candidate needs its own freeze. |
| 5 | **Calibration and abstention** (fitted on reserved development data; reliability plot, Brier score, coverage-versus-error for an "inconclusive" band) | Can the score become a usable probability, and does abstention catch unfamiliar audio? | The proposal gives the rules: fit on the reserved development portion only, and report coverage with errors among decided clips. |
| 6 | **Matched-input controls** (#39: LR on pooled log-Mel; MFCC + MLP) | How much of any CNN gain is representation versus architecture? | Same development budget and frozen protocol. |
| 7 | **Additional metrics for literature comparison** (#38: min t-DCF with organizer ASV scores) | Direct comparability with published ASVspoof 2019 baselines | Amend the `docs/data.md` ASV-score exclusion: tandem metric only. |
| 8 | **Extensive hyperparameter optimization** (bounded search with a predeclared budget, on `dev_select` only) | Is the Phase 1 ranking robust to tuning effort? | Equal budgets per model family, or the comparison is not fair. Never on evaluation data. |
| 9 | **Second and third seeds / variance study**, if Phase 1 ran a single seed | How large is training variability relative to the differences between models? | Paired by seed. Report the spread, not the best seed. |
| 10 | **Cross-language generalization** | Does a detector trained on English VCTK-derived speech transfer to other languages? | Needs multilingual bona fide and spoof data with known provenance and terms. The proposal excluded multilingual claims for Phase 1. |
| 11 | **Modern generators** (current open TTS/voice-clone systems; a curated, consented or licensed set) | Do 2019-era detectors survive current generators? The Phase 1 demo gives only an illustrative hint. | Generation provenance (tool, version, terms) is recorded. It is test-only and never mixed into training without its own protocol. |
| 12 | **Stronger baselines and controlled ablations** (LFCC/CQCC front-ends, LCNN/RawNet-style, AASIST-class; one-factor-at-a-time ablations) | Where do gains come from, under one locked protocol? | Same harness and freeze workflow. Ablations are predeclared. |
| 13 | **Statistical significance and extensive benchmarking** (paired, grouped bootstrap or permutation tests across models/conditions; multiple-comparison control) | Are the differences real? | Uses the archived Phase 1 predictions plus new runs. Report effect sizes with intervals. |
| 14 | **Hosted deployment** (one small cloud instance) | Does the same versioned pipeline run hosted, with health and latency checks? | The proposal's condition: only after the local demo is reliable and access and cost are known. Engineering, not research. |

## Explicitly not research-track

- **RAG evidence assistant / MCP interface.** These are course-coverage concepts. They
  were a no-go for Phase 1 (#37) and are not part of the publication track. Revisit
  only as an engineering demo.
- **Live call monitoring, speaker identification, generator attribution, video and
  multilingual claims.** These are outside the proposal's release scope and need
  separate ethics, data and terms review.

## Publication framing (draft)

Phase 2 ends in research paper preparation. The working thesis, carried over from Phase 1: *Can we build a reliable
AI-generated voice detector, and scientifically demonstrate where it succeeds, where
it fails, and why?*

A publishable contribution most likely combines:
- the Phase 1 shortcut analysis;
- items 1–2 (transfer collapse or survival across domains);
- item 4 (whether shortcut-robust training fixes it).

All of it would run under the locked, all-candidate evaluation protocol, with
grouped uncertainty. Target venues and novelty must be checked against the
literature at the time; this is not a claim of novelty.

---

## Future Research and Product Capability Backlog

**Document status:** Proposed roadmap — pending owner approval  
**Prepared:** 30 December 2026  
**Scope:** Candidate future work for the AI Voice Deepfake Detector  
**Baseline policy:** Preserve the approved Phase 1 artifacts, evaluation protocols, thresholds, and reported results. No item in this document authorizes implementation or changes to an approved gate.

---

### 1. Purpose and operating principles

This document consolidates the existing candidate backlog items **#15–#21** and proposes additional future capabilities **#22–#35**. It is intended to guide future research and engineering planning without silently expanding the currently approved project scope.

The backlog deliberately distinguishes:

- **Research work:** experiments that produce evidence about model performance, generalization, robustness, uncertainty, or explainability.
- **Engineering work:** capabilities that improve reproducibility, usability, integration, privacy, or deployment without changing the scientific scoring path.
- **Exploratory work:** potentially valuable directions that require a separate feasibility or experiment-design review before they can be scheduled.

All items are **candidates only** until explicitly approved by the project owner.

#### 1.1 Non-negotiable project rules

1. **Protect the frozen baseline.** Do not modify Phase 1 model bundles, preprocessing, thresholds, prediction artifacts, evaluation protocols, or reported results as an incidental part of future work.
2. **Separate development from evaluation.** Use development data for exploration. Any evaluation-set extension requires a declared protocol, a documented freeze, and an explicit approval before evaluation.
3. **No data leakage.** Document speaker, source, generator, recording, and dataset overlap risks where relevant. Do not tune on an evaluation set.
4. **Make experiments reproducible.** Record configuration, code revision, random seeds, dataset identity/version, split/protocol, model artifact hashes, environment, and outputs.
5. **Do not pool incompatible protocols.** Report dataset- and condition-specific metrics. A pooled metric is permitted only when its meaning and weighting are explicitly justified and predeclared.
6. **Distinguish model output from evidence.** Scores, confidence estimates, saliency maps, and OOD indicators are not proof of authenticity or fraud.
7. **Review before implementation.** New modules, interfaces, data flows, training objectives, scoring behavior, and evaluation protocols require the project's architecture/design review process and owner approval.
8. **Keep engineering changes out of the scoring path.** Demo, API, reporting, privacy, and deployment features must not change model predictions unless a separate research item explicitly authorizes that change.

#### 1.2 Priority definitions

| Priority | Meaning | Scheduling guidance |
|---|---|---|
| **P1 — High leverage** | Load-bearing foundation, important reliability work, or a low-cost capability that supports an approved gate. | Consider early, subject to dependencies and current milestones. P1 does not mean automatic approval. |
| **P2 — Valuable follow-on** | Meaningful research contribution or product capability with a clear question and bounded scope. | Schedule after prerequisites and core milestones are stable. |
| **P3 — Exploratory / deferred** | High uncertainty, substantial scope, or value that depends on future evidence or user need. | Keep visible, but do not schedule without a dedicated proposal and owner decision. |

Priority is not the same as gate order. Dependencies, data approval, experiment readiness, and project delivery commitments determine actual sequencing.

#### 1.3 Gate and workstream definitions

The gate labels below are proposed placements and must be checked against the current approved architecture and delivery plan before adoption.

- **Gate 0 — Research infrastructure:** dataset adapters, protocol identity, manifests, scoring interfaces, provenance, and reproducibility foundations.
- **Gate 1 — Transfer evaluation:** evaluation of frozen models on an independently sourced external dataset under a predeclared protocol.
- **Gate 2 — Research expansion:** robustness, calibration, generalization, OOD, explainability, and security experiments.
- **Engineering — Product and deployment:** API, demo, privacy, reporting, streaming, and operational capabilities that do not alter the research scoring protocol.
- **Future research:** directions that require new labels, datasets, training objectives, or a separate research proposal.

---

### 2. Executive prioritization

The table is a planning aid, not an approval record.

| # | Priority | Candidate | Workstream / proposed gate | Status |
|---:|---|---|---|---|
| 15 | P2 | ASVspoof 5 / Speech-DF-Arena as a second transfer benchmark | Gate 1 follow-on / Gate 2 | Candidate — pending approval |
| 16 | P2 | Adversarial and neural-codec robustness probe | Gate 2 | Candidate — pending approval |
| 17 | **P1** | Multi-dataset benchmarking harness (scoring-only) | Gate 0 | Candidate — pending approval |
| 18 | P2 | Saliency / attention visualization for the demo | Gate 2 reporting / Engineering | Candidate — pending approval |
| 19 | P3 | Segment-level localization | Future research | Candidate — parked |
| 20 | P3 | “Test yourself” interactive demo mode | Engineering | Candidate — pending approval |
| 21 | P3 | Watermark-awareness check | Gate 2 exploratory | Candidate — pending approval |
| 22 | **P1** | Confidence calibration and uncertainty estimation | Gate 2 | Candidate — pending approval |
| 23 | P2 | Cross-language and multilingual generalization | Gate 2 / Future research | Candidate — pending approval |
| 24 | **P1** | Open-set and unseen-generator generalization | Gate 2 | Candidate — pending approval |
| 25 | P2 | Recording-environment robustness | Gate 2 | Candidate — pending approval |
| 26 | P3 | Continual learning and new-generator adaptation | Future research | Candidate — deferred |
| 27 | P2 | Counterfactual explanation and feature sensitivity | Gate 2 | Candidate — pending approval |
| 28 | **P1** | Detector security and anti-evasion testing | Gate 2 | Candidate — pending approval |
| 29 | P2 | Audio quality and out-of-distribution detection | Gate 2 | Candidate — pending approval |
| 30 | P2 | Real-time audio deepfake detection | Engineering | Candidate — pending approval |
| 31 | **P1** | REST API and SDK | Engineering | Candidate — pending approval |
| 32 | **P1** | Detection reports and forensic evidence export | Engineering | Candidate — pending approval |
| 33 | **P1** | Privacy-preserving inference and data lifecycle | Engineering | Candidate — pending approval |
| 34 | P2 | Model performance and resource profiling | Engineering | Candidate — pending approval |
| 35 | P2 | Model registry and reproducible model lifecycle | Gate 0 / Engineering | Candidate — pending approval |

#### 2.1 Recommended order of consideration

1. **#17 Multi-dataset benchmarking harness:** implement the already-planned dataset-agnostic foundation in a reusable, protocol-aware way.
2. **#24 Unseen-generator generalization:** establish whether performance transfers to generator families not represented in development/training.
3. **#22 Confidence calibration:** determine whether scores and confidence estimates are reliable enough to communicate responsibly.
4. **#28 Security and anti-evasion testing:** define and test a broader threat model, extending but not duplicating #16.
5. **#31–#33 API, reporting, and privacy:** strengthen the product boundary while keeping it independent of research scoring.
6. **#15–#16 and other P2 research items:** schedule after the required data, evaluation, and lifecycle foundations are reliable.
7. **P3 items:** retain as future directions; do not allow them to displace core delivery without explicit approval.

---

### 3. Candidate research and evaluation items

#### 15 — ASVspoof 5 / Speech-DF-Arena as a second transfer benchmark

**Priority:** P2  
**Proposed placement:** Gate 1 follow-on or Gate 2  
**Type:** Research / external transfer evaluation  
**Status:** Candidate — pending owner approval

**Research question**

Does a detector developed using ASVspoof 2019 LA and evaluated on ASVspoof 2021 DF generalize to a newer, independently collected and more diverse spoofing benchmark, or are the results specific to the generation methods represented in the 2021 DF data?

**Motivation**

A second independent benchmark can provide stronger evidence of cross-dataset transfer. ASVspoof 5 is of interest because its challenge design and reported findings raise questions about robustness to newer attack methods and signal transformations. Speech-DF-Arena may provide another relevant source, subject to availability, protocol suitability, licensing, and data-quality review.

The original research note referenced the ASVspoof 5 journal paper and preprint [arXiv:2601.03944](https://arxiv.org/abs/2601.03944v1). Those bibliographic details and the dataset's current access/terms must be re-verified before implementation.

**Scope and proposed method**

- Select one benchmark and a precisely defined subset before scoring.
- Complete an independent dataset approval, licensing, and terms review.
- Audit speaker, source, generator, and recording overlap where metadata permits.
- Score frozen Phase 1 bundles only.
- Do not retrain, fine-tune, recalibrate, or change thresholds for this transfer test.
- Predeclare the comparison with the item 1 ASVspoof 2021 DF transfer result, once it exists.
- Report per-condition results and protocol details rather than relying on one pooled number.

**Acceptance criteria**

- A protocol-compliant transfer report with dataset provenance and version identity.
- Documented overlap and independence audit, including limitations where metadata is unavailable.
- Per-condition metrics and a clearly defined comparison with the item 1 transfer benchmark, once it has run.
- Reproducible scoring using frozen model bundles and unchanged thresholds.

**Dependencies**

- Gate 0 dataset adapter and dataset-aware freeze support.
- Existing transfer evaluation completed or sufficiently specified.
- Dataset access, licensing, and terms approved.

**Effort:** Moderate. Dataset acquisition, protocol mapping, and terms review are likely to dominate; the scoring path should be reusable.

**Open decision**

Should a second transfer benchmark be run before Gate 2 model research, or should it wait until the item 1 2021 DF result exists and has been reviewed for its limitations?

---

#### 16 — Adversarial and neural-codec robustness probe

**Priority:** P2  
**Proposed placement:** Gate 2  
**Type:** Research / robustness  
**Status:** Candidate — pending owner approval

**Research question**

Does the detector remain reliable under modern neural audio codecs and bounded adversarial perturbations, beyond the classical codec, noise, and silence-trimming conditions already represented in the robustness specification?

**Motivation**

Codec artifacts and small perturbations can change acoustic cues used by a detector. This item extends the existing robustness work; it must not silently alter or replace already frozen conditions.

**Scope and proposed method**

Treat the following as separate experimental families:

1. **Neural-codec degradation:** encode/decode round trips using selected, documented codec configurations.
2. **Adversarial perturbations:** bounded, reproducible perturbations under a clearly stated threat model.

For every condition:

- Use fixed, versioned transformation parameters and seeds.
- Apply transformations consistently to bona fide and spoofed samples.
- Preserve source-to-transformed sample identity.
- Record codec/model version, bitrate or operating point, sample-rate behavior, and all transformation parameters.
- Evaluate bona fide false-positive changes as well as spoof detection performance.
- Add new named conditions to the robustness specification; never redefine existing frozen conditions in place.

**Acceptance criteria**

- Separate development-set results for each condition.
- EER and relevant class-specific error-rate deltas against the unmodified condition.
- Reproducible transformation manifests and logs.
- A documented threat model for adversarial tests.
- No evaluation-set claim until the evaluation machinery and freeze record explicitly support the new conditions.

**Dependencies**

- Evaluation-lifecycle ledger and freeze-record gaps (including the work tracked by issues #163 and #172) resolved or explicitly accounted for.
- Robustness specification extension reviewed and approved.
- Suitable transformation implementations and licensing checked.

**Effort:** Moderate. The scoring and reporting path is reusable, but codec integration and adversarial-test design require new work.

**Boundary with #28**

#16 studies specific signal-level stressors. #28 covers the broader security of the detector and its interfaces, including abuse and evasion scenarios. The two may share test infrastructure but must retain distinct hypotheses and reports.

---

#### 17 — Multi-dataset benchmarking harness (scoring-only)

**Priority:** **P1**  
**Proposed placement:** Gate 0  
**Type:** Research infrastructure / engineering  
**Status:** Candidate — pending owner approval

**Research question**

Can frozen Phase 1 bundles be scored against multiple public anti-spoofing datasets through one reusable, protocol-aware harness, without a bespoke scoring integration for every dataset?

**Motivation**

This is a concrete implementation of the dataset-agnostic ingestion and protocol-aware identity direction already described in the project's architecture and delivery plan. It is primarily foundation work rather than a new model research contribution.

**Scope and proposed method**

- Define a stable dataset-adapter contract.
- Keep dataset ingestion separate from model scoring.
- Represent each dataset's protocol, labels, metadata, and permitted subset explicitly.
- Record dataset name, version, source, license/terms reference, content identity, and manifest fingerprint.
- Bind every scoring run to a specific dataset/protocol identity and frozen model identity.
- Support scoring-only use of frozen bundles.
- Keep per-dataset metrics separate by default.
- Reject manifests that mix incompatible dataset versions or protocol identities.
- Provide reusable validation for sample identity, labels, paths, duplicates, missing files, and unsupported formats.

**Acceptance criteria**

- At least two external datasets can be scored through the same harness, each through its own adapter.
- No dataset-specific scoring code is required outside the adapter and its declared protocol mapping.
- A regression test proves that two dataset versions cannot be silently mixed in one manifest.
- Every run produces a reproducible manifest and protocol-specific report.
- No training, threshold tuning, or baseline mutation is introduced.

**Dependencies**

- Approved dataset/protocol identity contract.
- Freeze-record and prediction-identity contracts.
- Dataset licensing and terms review for each dataset.

**Effort:** Low to moderate incremental cost if implemented as part of Gate 0 as planned.

**Why P1**

This item enables several later items, reduces repeated integration work, and makes external evaluation more systematic without requiring new model training.

---

#### 18 — Saliency / attention visualization for the demo

**Priority:** P2  
**Proposed placement:** Gate 2 reporting / Engineering  
**Type:** Explainability / demo  
**Status:** Candidate — pending owner approval

**Research question**

Can the demo show which portions or features of an input influenced a model output, while communicating the limitations of the visualization accurately?

**Motivation**

The project has already investigated shortcut behavior, including the silence-edge reliance documented in issue #84. A visualization may help demonstrate such findings and make model behavior easier to inspect.

**Scope and proposed method**

- Start with one frozen CNN bundle.
- Evaluate a suitable method such as input gradients, integrated gradients, or occlusion.
- Display a time-frequency overlay on the log-Mel representation where appropriate.
- Keep visualization computation separate from the prediction and decision path.
- Label the output as an illustrative attribution, not a causal explanation.
- Include examples where the visualization is ambiguous or misleading.

**Acceptance criteria**

- The demo can display an attribution overlay for at least one frozen CNN bundle.
- Enabling visualization does not change the returned score, threshold, or decision.
- The method and its limitations are documented.
- At least basic sanity/faithfulness checks are reported before making explanatory claims.

**Dependencies**

- Stable inference access to the relevant model inputs/activations.
- Demo interface capable of displaying aligned time-frequency information.

**Effort:** Low to moderate.

**Important limitation**

A heatmap is not proof that the highlighted region caused the prediction. The existing controlled probes remain stronger evidence for specific shortcut claims.

---

#### 19 — Segment-level localization, not just clip-level score

**Priority:** P3  
**Proposed placement:** Future research  
**Type:** New research direction  
**Status:** Parked — separate experiment-design proposal required

**Research question**

For a recording containing only a partially synthesized, converted, or spliced segment, can a system identify where the suspicious region occurs rather than returning only a clip-level score?

**Motivation**

A localization capability could answer a useful follow-up question: “Which part of this recording contributed to the alert?” It would be a meaningful extension beyond clip-level classification.

**Scope and proposed method**

- Define the target precisely: frame, segment, region, or time interval.
- Identify a dataset with reliable temporal ground-truth labels.
- Review licensing, annotation quality, and coverage of attack types.
- Investigate whether a new model head, temporal model, or training objective is needed.
- Define localization metrics separately from clip-level EER.
- Establish how uncertain or partially annotated regions are handled.

**Acceptance criteria**

Not defined yet. A separate experiment-design review must establish a suitable dataset, task definition, baseline, metrics, and acceptance thresholds before implementation.

**Dependencies**

- New localization-labeled data.
- New protocol and likely new training/evaluation objectives.
- Separate model and artifact lifecycle.

**Effort:** High.

**Recommendation**

Keep parked. Existing clip-level datasets and frozen Phase 1 models do not provide the temporal labels required to validate localization responsibly.

---

#### 20 — “Test yourself” interactive demo mode

**Priority:** P3  
**Proposed placement:** Engineering  
**Type:** Demo / education  
**Status:** Candidate — pending owner approval

**Research question**

None. This is an educational demo feature, not a research experiment.

**Motivation**

Let a user listen to a clip and guess whether it is bona fide or spoofed before revealing the model output. This can make the limitations of human judgment and machine detection more tangible.

**Scope and proposed method**

- Offer an optional “guess first” mode.
- Record the user's guess locally for the current session only.
- Reveal the model output after the guess.
- Clearly distinguish the user's guess from the model's result.
- Avoid collecting or retaining uploaded audio or user responses unless separately approved.
- If a human-performance statistic is displayed, cite the original study and explain its population, task, and limitations.

The original proposal referenced a 2025 survey reporting human performance of approximately 73% in one study. Verify the exact study and context before displaying this figure.

**Acceptance criteria**

- Optional interactive mode works in the demo.
- The guess is stored locally and is not persisted by default.
- The model score and user guess are displayed as separate results.
- No changes occur to model scoring or frozen artifacts.

**Dependencies**

- Existing demo upload and inference flow.
- Privacy and retention policy.

**Effort:** Low.

---

#### 21 — Watermark-awareness check

**Priority:** P3  
**Proposed placement:** Gate 2 exploratory  
**Type:** Exploratory research  
**Status:** Candidate — pending owner approval

**Research question**

If an audio sample carries a proactive watermark, does the passive detector's score change, and if so, under which conditions and by how much?

**Motivation**

Proactive watermarking and passive deepfake detection are complementary approaches. Their interaction may affect the acoustic features used by a passive detector. The original proposal referenced AudioSeal and PerTh as examples and a 2025 study reporting possible countermeasure-accuracy degradation as watermark signal share increases. Re-verify the study and current tool capabilities before designing the experiment.

**Scope and proposed method**

- Generate a small, controlled set of watermarked bona fide clips using an approved open watermarking implementation.
- Keep original and watermarked versions paired.
- Record watermark implementation, version, configuration, and signal-strength settings.
- Measure score shifts and class-specific error changes.
- Consider watermark detection and watermark degradation/removal only as separately defined experiments.
- Do not make the detector rely on watermark presence unless a new research objective explicitly authorizes it.

**Acceptance criteria**

- A short, reproducible report describing whether known-clean clips show measurable score shifts.
- Effect sizes and uncertainty, not only a yes/no conclusion.
- Clear limitations regarding the watermark implementation and tested conditions.

**Dependencies**

- Approved watermarking implementation and terms.
- Controlled paired audio samples.
- Stable scoring and provenance records.

**Effort:** Low to moderate.

---

#### 22 — Confidence calibration and uncertainty estimation

**Priority:** **P1**  
**Proposed placement:** Gate 2  
**Type:** Research / reliability  
**Status:** Candidate — pending owner approval

**Research question**

Do the detector's scores or probability outputs correspond to observed correctness, and can the system identify cases where it should avoid making a confident decision?

**Motivation**

A high model score is not automatically a well-calibrated probability. A detector may be accurate on average but overconfident on unfamiliar generators, noisy recordings, or out-of-distribution inputs. Calibration and uncertainty analysis are important for responsible interpretation.

**Scope and proposed method**

- Establish the meaning of the raw model score before calling it a probability.
- Evaluate calibration on an approved development/calibration split.
- Consider Platt scaling or isotonic regression only where methodologically justified.
- Report Expected Calibration Error (ECE), Brier score, reliability diagrams, and suitable complementary metrics.
- Evaluate calibration by class and relevant condition where sample size permits.
- Define an abstention/review policy for uncertain cases.
- Keep any calibration mapping separate from frozen Phase 1 thresholds and bundles unless a separately approved model/version is created.

**Acceptance criteria**

- Calibration protocol and split are documented before fitting.
- Calibration metrics and reliability diagrams are reproducible.
- The report distinguishes ranking performance from calibration quality.
- Any abstention policy has predeclared coverage and error metrics.
- No evaluation-set fitting or threshold leakage occurs.

**Dependencies**

- Reliable split and evaluation identity.
- Sufficient development/calibration data.
- Clear score semantics and lifecycle records.

**Effort:** Moderate.

**Important boundary**

Calibration is not evidence that the model generalizes to unseen attacks. Report it alongside, not as a substitute for, transfer and OOD evaluation.

---

#### 23 — Cross-language and multilingual generalization

**Priority:** P2  
**Proposed placement:** Gate 2 or Future research  
**Type:** Research / generalization  
**Status:** Candidate — pending owner approval

**Research question**

Does a detector developed primarily on one language or speech population generalize across languages, accents, dialects, and multilingual speech?

**Motivation**

A detector can inadvertently learn language- or speaker-population-specific cues. Evaluating multilingual performance can reveal whether apparent spoof detection performance depends on linguistic or demographic properties unrelated to synthesis.

**Scope and proposed method**

- Identify licensed datasets with bona fide and spoofed speech across multiple languages.
- Record language, accent/dialect metadata only where reliably available and ethically appropriate.
- Audit speaker, generator, and source overlap.
- Report per-language and per-condition metrics.
- Separate language effects from recording-channel and dataset effects where the data permits.
- Avoid claims about languages or populations not represented by the evaluation data.

**Acceptance criteria**

- A documented multilingual evaluation protocol.
- Per-language EER and class-specific error rates where sample sizes support them.
- Dataset and subgroup limitations clearly reported.
- No cross-split speaker or generator leakage.

**Dependencies**

- Suitable multilingual data and terms approval.
- Dataset adapters and protocol-aware reporting.
- Adequate sample sizes for meaningful comparisons.

**Effort:** Moderate to high, depending on data availability.

---

#### 24 — Open-set and unseen-generator generalization

**Priority:** **P1**  
**Proposed placement:** Gate 2  
**Type:** Core research / generalization  
**Status:** Candidate — pending owner approval

**Research question**

Can the detector identify synthetic speech from generator families that were not represented in training or development, and how much does performance degrade on these unseen attacks?

**Motivation**

A detector intended for use beyond a fixed benchmark must be tested against generator families it has not learned directly. Random sample splits can overstate generalization if the same generator family appears in both development and evaluation.

**Scope and proposed method**

- Define generator-family identity and the evidence used to assign it.
- Create generator-disjoint development experiments where metadata supports them.
- Hold out entire generator families rather than only random samples.
- Evaluate unseen TTS and voice-conversion systems.
- Report per-generator-family results and aggregate summaries with explicit weighting.
- Track unknown or uncertain generator identity rather than forcing unsupported labels.
- Keep the existing frozen Phase 1 evaluation separate from any newly trained or adapted model.

**Acceptance criteria**

- A predeclared generator-disjoint protocol.
- Evidence supporting the disjointness of held-out generator families.
- Per-family EER and class-specific error reporting.
- Comparison with an appropriate in-distribution baseline.
- Reproducible manifests and no threshold tuning on held-out evaluation data.

**Dependencies**

- Dataset metadata or controlled generation that supports generator-family identity.
- Protocol-aware multi-dataset infrastructure.
- Sufficient attack-family coverage.

**Effort:** Moderate to high.

**Why P1**

This addresses a central scientific question: whether the detector has learned transferable indicators of synthetic speech rather than signatures of a limited set of generators.

---

#### 25 — Recording-environment robustness

**Priority:** P2  
**Proposed placement:** Gate 2  
**Type:** Research / robustness  
**Status:** Candidate — pending owner approval

**Research question**

How sensitive is detection performance to microphones, rooms, background sound, telephony, VoIP, sample-rate conversion, and other recording-pipeline differences?

**Motivation**

Real recordings can differ substantially from benchmark audio. A detector may confuse channel or environment artifacts with synthesis artifacts, leading to false positives or missed detections.

**Scope and proposed method**

- Define controlled recording/channel conditions.
- Include microphone and device variation where feasible.
- Include room acoustics and background noise.
- Include telephone/VoIP-style bandwidth and processing conditions.
- Record sample-rate and resampling pipelines.
- Apply transformations consistently to bona fide and spoofed samples.
- Keep each condition separately named and versioned.
- Report false-positive changes on bona fide speech as a first-class outcome.

**Acceptance criteria**

- Reproducible condition-specific results.
- EER and class-specific error deltas relative to the clean reference condition.
- Transformation provenance and parameters recorded.
- Limitations of simulated versus real-world channel conditions documented.

**Dependencies**

- Robustness specification and transformation-manifest support.
- Suitable paired samples or a controlled recording protocol.

**Effort:** Moderate.

---

#### 26 — Continual learning and new-generator adaptation

**Priority:** P3  
**Proposed placement:** Future research  
**Type:** Advanced research  
**Status:** Deferred — separate proposal required

**Research question**

Can the detector adapt to newly observed synthesis technologies without forgetting previously learned generator families or degrading performance on earlier benchmarks?

**Motivation**

Synthesis systems evolve. A future detector may need a controlled update process, but incremental learning can introduce catastrophic forgetting, data contamination, and evaluation leakage.

**Scope and proposed method**

- Investigate incremental or continual-learning strategies.
- Consider replay-based learning and carefully controlled update sets.
- Define how new generator data is admitted and verified.
- Measure performance on new attacks and retained performance on prior attacks.
- Version every adapted model and its training data.
- Preserve historical benchmark results and compare each new version against them.
- Define rollback criteria.

**Acceptance criteria**

To be defined by a separate research proposal. At minimum, it must measure improvement on new generator families and quantify regression on historical benchmarks.

**Dependencies**

- Stable dataset/model registry and provenance.
- Approved update-data governance.
- Multiple generator families and historical evaluation sets.
- A separate training and evaluation lifecycle.

**Effort:** High.

**Recommendation**

Do not include in the current core delivery plan. This is a substantial research direction, not a small extension to the existing training pipeline.

---

#### 27 — Counterfactual explanation and feature sensitivity

**Priority:** P2  
**Proposed placement:** Gate 2  
**Type:** Research / explainability  
**Status:** Candidate — pending owner approval

**Research question**

Which input characteristics influence the prediction, how sensitive is the output to controlled changes, and are explanations stable across similar recordings?

**Motivation**

Saliency maps (#18) show one view of model attribution but can be visually persuasive without being faithful. Counterfactual and sensitivity experiments can provide a more controlled investigation of model behavior.

**Scope and proposed method**

- Define valid audio transformations that preserve the intended semantic content.
- Measure score changes under controlled transformations.
- Compare explanations across similar clips and repeated runs.
- Investigate whether small, realistic changes produce disproportionate score shifts.
- Include sanity checks and negative controls.
- Distinguish feature sensitivity from causal explanation.
- Avoid interpreting a transformation-induced score change as proof of the model's internal reasoning.

**Acceptance criteria**

- Reproducible sensitivity experiments with named transformations.
- Documented stability and faithfulness checks.
- Examples of stable and unstable explanations.
- Clear limitations and no unsupported causal claims.

**Dependencies**

- Stable inference interface.
- Approved explanation methodology.
- Reproducible transformation pipeline.

**Effort:** Moderate.

**Boundary with #18**

#18 is a demo-oriented visualization capability. #27 is a research investigation into explanation quality and model sensitivity. They may share methods, but should have separate acceptance criteria.

---

#### 28 — Detector security and anti-evasion testing

**Priority:** **P1**  
**Proposed placement:** Gate 2  
**Type:** Research / security  
**Status:** Candidate — pending owner approval

**Research question**

Can an attacker intentionally manipulate an audio sample or the detector's input pipeline to evade detection, trigger false alerts, or cause unsafe or unreliable behavior?

**Motivation**

Robustness to a few signal transformations is not the same as security under an explicit adversarial threat model. This item examines the detector as a complete system, including preprocessing and input handling.

**Scope and proposed method**

- Define attacker capabilities, access assumptions, and goals.
- Evaluate bounded input manipulation and evasion scenarios in a controlled environment.
- Test replay and transformation scenarios where relevant.
- Test malformed, truncated, oversized, and pathological audio inputs.
- Examine parser, decoder, preprocessing, and resource-exhaustion behavior.
- Verify that failures are explicit and do not silently produce misleading predictions.
- Keep security tests separate from ordinary accuracy claims.
- Coordinate signal-level adversarial experiments with #16 without duplicating their protocols.

**Acceptance criteria**

- Written threat model and test plan.
- Reproducible test cases and named conditions.
- Detection-performance and system-behavior results.
- Documented failure modes, mitigations, and residual risks.
- No claim of general adversarial robustness beyond the tested threat model.

**Dependencies**

- Stable input/preprocessing contracts.
- Test harness and reproducible environment.
- Security review of the API and deployment boundary where available.

**Effort:** Moderate to high.

---

#### 29 — Audio quality and out-of-distribution detection

**Priority:** P2  
**Proposed placement:** Gate 2  
**Type:** Research / reliability  
**Status:** Candidate — pending owner approval

**Research question**

Can the system recognize when an input is too short, degraded, corrupted, or otherwise outside the distribution on which its detector was validated?

**Motivation**

A binary real/fake result may be inappropriate for audio that is too short, clipped, corrupted, heavily processed, or unlike the training and evaluation data. OOD and quality checks can help identify cases where the system has insufficient evidence.

**Scope and proposed method**

- Define measurable audio-quality conditions.
- Evaluate very short clips, clipping, corruption, low signal level, and unsupported formats.
- Investigate OOD indicators separately from the deepfake classifier.
- Define an explicit insufficient-evidence or unsupported-input outcome.
- Measure false rejection and acceptance behavior of the quality/OOD layer.
- Evaluate interactions with #22 calibration and abstention.
- Avoid treating OOD detection as proof that speech is synthetic.

**Acceptance criteria**

- Defined quality and OOD test conditions.
- Reproducible detection results and error analysis.
- Documented abstention/unsupported-input behavior.
- Clear separation between audio-quality status, OOD status, and spoof prediction.

**Dependencies**

- Input validation contract.
- Suitable development data and controlled corruptions.
- Calibration and uncertainty methodology where applicable.

**Effort:** Moderate.

---

### 4. Candidate product and deployment items

These items should remain outside the scientific scoring path unless an explicitly approved research change says otherwise.

#### 30 — Real-time audio deepfake detection

**Priority:** P2  
**Proposed placement:** Engineering  
**Type:** Product / inference  
**Status:** Candidate — pending owner approval

**Product question**

Can the system provide useful rolling detection results while audio is being recorded or streamed, rather than requiring a complete file upload?

**Motivation**

Streaming inference could broaden the demo and enable future integrations. It introduces latency, chunk-boundary, buffering, and aggregation questions that are not present in offline file scoring.

**Scope and proposed method**

- Add microphone or streaming input as a separate inference mode.
- Define chunk size, overlap, buffering, and minimum evidence requirements.
- Provide rolling scores without presenting each partial score as a final verdict.
- Define how chunk-level scores become a clip/session-level result.
- Measure end-to-end latency, throughput, and memory use.
- Handle interruptions, dropped chunks, and unsupported sample rates.
- Keep offline inference unchanged and independently testable.

**Acceptance criteria**

- Functional streaming prototype.
- Documented chunking and aggregation behavior.
- Measured latency, throughput, and resource consumption.
- Explicit indication when insufficient audio is available.
- Regression tests confirming offline predictions are unchanged.

**Dependencies**

- Stable inference interface.
- Defined score semantics and uncertainty behavior.
- Performance profiling (#34).

**Effort:** High relative to ordinary demo work.

---

#### 31 — REST API and SDK

**Priority:** **P1**  
**Proposed placement:** Engineering  
**Type:** Product / integration  
**Status:** Candidate — pending owner approval

**Product question**

Can external applications use the detector through a stable, documented interface without depending on the Streamlit demo or internal Python modules?

**Motivation**

A clear API boundary makes the system easier to test, integrate, deploy, and evolve. It also separates the user interface from the model-serving implementation.

**Scope and proposed method**

- Define an API contract before implementation.
- Provide audio submission and prediction endpoints.
- Return prediction, score semantics, model/bundle identity, and limitations.
- Add health and readiness endpoints.
- Define payload-size, duration, format, and rate limits.
- Return structured errors for invalid or unsupported inputs.
- Provide OpenAPI documentation.
- Consider a small Python client SDK after the API stabilizes.
- Keep the API's inference path consistent with the existing approved scoring implementation.

**Acceptance criteria**

- Documented and versioned API contract.
- Integration tests for valid, invalid, and boundary inputs.
- Reproducible Docker deployment.
- Health/readiness behavior tested.
- API responses identify the model version and do not overstate confidence.
- No unintended changes to frozen model outputs.

**Dependencies**

- Stable inference interface.
- Input-validation contract.
- Privacy and retention policy (#33).
- Resource limits and performance characterization.

**Effort:** Moderate.

---

#### 32 — Detection reports and forensic evidence export

**Priority:** **P1**  
**Proposed placement:** Engineering  
**Type:** Product / auditability  
**Status:** Candidate — pending owner approval

**Product question**

Can every analysis produce a structured, reproducible record that explains what was analyzed, which model was used, and what the system returned?

**Motivation**

A report makes results easier to inspect and reproduce. It can also preserve provenance when an analysis is shared. The report must not imply that a model prediction alone establishes forensic authenticity or fraud.

**Scope and proposed method**

A report may include:

- Input file SHA-256 fingerprint.
- File metadata relevant to analysis.
- Analysis timestamp and software version.
- Model/bundle identifier and artifact hash.
- Preprocessing and inference configuration identity.
- Raw score and clearly defined score semantics.
- Decision and threshold identity, where applicable.
- Optional explanation visualization, clearly labelled as illustrative.
- Dataset/evaluation provenance for research reports.
- Limitations, unsupported-input warnings, and uncertainty information.

Support JSON first. PDF export can follow once the report schema is stable.

**Acceptance criteria**

- Versioned report schema.
- JSON export with deterministic, testable fields.
- Optional PDF generated from the same structured report data.
- Model and artifact provenance included.
- Hashing and timestamp behavior tested.
- No unsupported forensic or legal certainty claims.

**Dependencies**

- Model registry/provenance foundation (#35).
- Stable inference metadata.
- Privacy policy (#33).

**Effort:** Moderate.

---

#### 33 — Privacy-preserving inference and data lifecycle

**Priority:** **P1**  
**Proposed placement:** Engineering  
**Type:** Privacy / security / operations  
**Status:** Candidate — pending owner approval

**Product question**

Can uploaded audio be processed with clear, testable data-handling guarantees and minimal retention?

**Motivation**

Voice recordings can contain highly personal information. Privacy should be an explicit system property, not an undocumented implementation detail.

**Scope and proposed method**

- Define no-retention-by-default behavior for uploaded audio.
- Use temporary storage only where required.
- Clean temporary files on success, failure, timeout, and cancellation.
- Avoid audio content and sensitive metadata in application logs.
- Define configurable retention only if a future use case requires it.
- Document where processing occurs and whether any external service is involved.
- Consider local-only inference mode.
- Define access controls and secure handling for exported reports.
- Make user-facing privacy statements match actual system behavior.

**Acceptance criteria**

- Written data lifecycle and threat model.
- Automated tests for temporary-file cleanup across normal and failure paths.
- Tests confirming logs do not contain audio content.
- Documented retention defaults and configuration.
- Verified behavior for local-only mode if implemented.

**Dependencies**

- API and upload lifecycle.
- Logging and storage design.
- Deployment architecture.

**Effort:** Moderate.

---

#### 34 — Model performance and resource profiling

**Priority:** P2  
**Proposed placement:** Engineering  
**Type:** Performance / deployment evaluation  
**Status:** Candidate — pending owner approval

**Product question**

What are the computational and operational costs of running each frozen model, and which models are practical for the intended deployment environment?

**Motivation**

Accuracy alone does not determine deployment suitability. Latency, memory, throughput, model size, and concurrency behavior should be measured reproducibly.

**Scope and proposed method**

Measure, where relevant:

- CPU and GPU inference latency.
- Cold-start and warm-start latency.
- Peak RAM and VRAM.
- Throughput by batch size.
- Model artifact size.
- Concurrent request behavior.
- Runtime and dependency versions.
- Hardware and operating-system details.

Use fixed benchmark inputs and report warm-up, repetitions, and summary statistics. Do not compare numbers collected under materially different conditions without explaining the difference.

**Acceptance criteria**

- Reproducible benchmark script and configuration.
- Hardware/software environment recorded.
- Per-model latency, memory, and throughput results.
- Clear methodology and variability reporting.
- No changes to model weights or thresholds as part of profiling.

**Dependencies**

- Stable inference interface.
- Defined benchmark corpus.
- Deployment target assumptions.

**Effort:** Low to moderate.

---

#### 35 — Model registry and reproducible model lifecycle

**Priority:** P2  
**Proposed placement:** Gate 0 / Engineering  
**Type:** MLOps / provenance  
**Status:** Candidate — pending owner approval

**Product question**

Can every model artifact be identified, retrieved, evaluated, promoted, and rolled back using recorded provenance rather than undocumented local state?

**Motivation**

As the project grows beyond a single frozen baseline, a model registry can reduce ambiguity between model versions and make experiments easier to reproduce and audit.

**Scope and proposed method**

- Record model artifact hashes and immutable identifiers.
- Record training configuration, code revision, dependencies, and random seeds.
- Record dataset provenance, version, and split identity.
- Link model artifacts to evaluation reports and model cards.
- Distinguish candidate, evaluated, approved, and retired states.
- Define promotion and rollback rules.
- Preserve Phase 1 artifacts as immutable historical baselines.
- Avoid automatically promoting a model because one metric improves.

**Acceptance criteria**

- A model can be uniquely identified from its metadata and artifact hash.
- Provenance links to data, code, configuration, and evaluation are available.
- Historical model versions remain retrievable.
- Promotion and rollback are documented and tested.
- Phase 1 artifacts remain unchanged.

**Dependencies**

- Existing artifact and experiment-manifest conventions.
- Stable dataset identity and evaluation records.
- Report schema (#32).

**Effort:** Moderate.

---

### 5. Dependencies and overlap management

The following relationships should be considered when planning work. They do not authorize merging or deleting items.

| Relationship | Planning implication |
|---|---|
| #17 → #15, #23, #24, #25 | Dataset adapters and protocol-aware manifests support later transfer and subgroup evaluations. |
| #17 → #16, #28, #29 | Reusable scoring and condition identity help keep robustness/security/OOD experiments reproducible. |
| #22 ↔ #29 | Calibration, uncertainty, and OOD handling should be evaluated together where useful, but their claims and metrics remain distinct. |
| #16 ↔ #28 | Share test infrastructure where practical; retain separate threat models and acceptance criteria. |
| #18 ↔ #27 | Visualization can be a demo surface for explainability research, but a heatmap is not a substitute for faithfulness evaluation. |
| #24 ↔ #15 | Both examine generalization, but #15 is a dataset-transfer benchmark while #24 requires generator-disjoint evaluation. |
| #25 ↔ #16 | Both study robustness; #25 emphasizes recording environments and channels, while #16 emphasizes neural codecs and adversarial perturbations. |
| #30 → #34 | Streaming feasibility depends on latency and resource measurements. |
| #31 → #33 | API upload and storage behavior must implement the privacy lifecycle. |
| #32 ↔ #35 | Reports should reference immutable model and artifact identities from the registry/provenance system. |
| #19 → separate data and model proposal | Localization needs temporal labels and a separate task definition. |
| #26 → #35 and approved update governance | Continual learning requires strong versioning, provenance, and regression controls. |

#### 5.1 Items that must remain distinct

- **#16 versus #28:** specific robustness conditions versus broader detector security.
- **#18 versus #27:** demo visualization versus research-grade explanation/sensitivity evaluation.
- **#15 versus #24:** independent dataset transfer versus generator-family-disjoint generalization.
- **#22 versus #29:** calibration of predictions versus recognition of unsupported/out-of-distribution inputs.
- **#30 versus #31:** streaming product capability versus general API integration.

These items may share implementation components, but their hypotheses, evidence, and acceptance criteria must not be collapsed.

---

### 6. Proposed roadmap sequence

This sequence is a suggested order for consideration. It does not replace the approved project plan.

#### Stage A — Complete and stabilize research foundations

**Primary candidate:** #17

- Complete protocol-aware dataset adapter and scoring foundations.
- Ensure dataset and prediction identities are represented in manifests.
- Resolve or explicitly account for evaluation-lifecycle and freeze-record gaps.
- Preserve the frozen Phase 1 baseline.

**Exit condition:** external datasets can be scored reproducibly without mixing incompatible dataset versions or changing frozen model behavior.

#### Stage B — Establish transfer and generalization evidence

**Primary candidates:** #15 and #24

- Run the already planned transfer benchmark.
- Review its findings before deciding whether #15's second benchmark is warranted.
- Design generator-disjoint experiments for #24.
- Audit overlap and metadata quality before reporting generalization.

**Exit condition:** transfer and unseen-generator claims are supported by declared protocols and appropriately qualified evidence.

#### Stage C — Establish reliability and robustness evidence

**Primary candidates:** #16, #22, #25, #28, and #29

- Extend robustness conditions explicitly.
- Measure calibration and uncertainty.
- Investigate recording-environment effects.
- Define and test the broader security threat model.
- Define OOD and insufficient-evidence behavior.

**Exit condition:** documented limitations and condition-specific results, without unsupported claims of universal robustness or confidence.

#### Stage D — Improve explainability

**Primary candidates:** #18 and #27

- Add carefully labelled demo visualization.
- Validate explanation faithfulness and sensitivity separately.
- Keep all explanation features read-only with respect to scoring.

**Exit condition:** visualizations are useful, reproducible, and presented with appropriate limitations.

#### Stage E — Improve product and deployment maturity

**Primary candidates:** #31, #32, #33, #34, #35, then #30

- Stabilize API and inference boundaries.
- Establish privacy and data lifecycle behavior.
- Create structured, provenance-aware reports.
- Profile model resources.
- Add model registry/lifecycle support.
- Consider streaming after latency and resource constraints are understood.

**Exit condition:** the system can be integrated and operated with documented contracts, provenance, privacy behavior, and measured resource requirements.

#### Stage F — Exploratory directions

**Primary candidates:** #19, #20, #21, #23, and #26

- Keep high-cost research directions parked until their data and evaluation requirements are clear.
- Treat small demo improvements as optional engineering work.
- Require separate approval for new labels, training objectives, datasets, or evaluation protocols.

---

### 7. Approval and execution checklist

Before any candidate is moved into implementation:

- [ ] Owner explicitly approves the item and its priority.
- [ ] Current architecture and delivery plan are checked for compatibility.
- [ ] Research versus engineering scope is stated.
- [ ] Dependencies and data approvals are confirmed.
- [ ] The frozen-baseline impact is assessed.
- [ ] A design/architecture review is completed where required.
- [ ] Hypothesis and acceptance criteria are measurable.
- [ ] Dataset, split, protocol, and leakage risks are documented.
- [ ] Reproducibility and artifact-provenance requirements are defined.
- [ ] Evaluation-set use and freeze requirements are approved.
- [ ] Implementation scope and out-of-scope items are explicit.

#### Candidate status vocabulary

Use these statuses consistently:

- **Candidate — pending owner approval:** proposed but not approved.
- **Approved — not scheduled:** owner-approved, but no implementation commitment.
- **Scheduled:** assigned to a milestone with dependencies and acceptance criteria.
- **In progress:** implementation or experiment is active.
- **Blocked:** cannot proceed until a named dependency is resolved.
- **Completed:** acceptance criteria met and evidence recorded.
- **Parked:** intentionally deferred; reconsider only when its stated trigger occurs.
- **Rejected:** owner explicitly declined the item. Keep the historical record; do not silently delete it.

---

### 8. Open owner decisions

The following decisions should be resolved before the relevant items are scheduled:

1. **Second transfer benchmark (#15):** Is ASVspoof 5 or Speech-DF-Arena the preferred next independent benchmark, and what evidence would justify the acquisition cost?
2. **Robustness scope (#16):** Which neural codec(s) and adversarial threat model are in scope for the first probe?
3. **Calibration (#22):** Which score semantics and calibration protocol are appropriate for the current model families?
4. **Unseen generators (#24):** What constitutes a generator family, and is there sufficient metadata to establish disjointness?
5. **Multilingual evaluation (#23):** Which languages and datasets are both relevant and sufficiently supported by licensed, balanced data?
6. **Security (#28):** What attacker capabilities are in scope, and which tests belong at model level versus API/deployment level?
7. **OOD (#29):** Which unsupported-input cases should trigger rejection, abstention, or a warning?
8. **Streaming (#30):** Is real-time inference a genuine project requirement, or a post-project product direction?
9. **API and privacy (#31–#33):** Is the intended deployment local, self-hosted, or remotely hosted, and what retention guarantees are required?
10. **Model registry (#35):** Is a lightweight repository-native registry sufficient, or is an external registry justified?
11. **Localization and continual learning (#19, #26):** Should either become a separate research proposal after the current project milestones?
12. **Watermarking (#21):** Is there a concrete user or research need that justifies investigating watermark interaction?

---

### 9. Final recommendation

The strongest near-term direction is to build on the project's existing research foundation rather than immediately adding more model complexity.

The recommended order is:

1. Make multi-dataset scoring and evaluation identity dependable (**#17**).
2. Establish credible transfer and unseen-generator evidence (**#15 and #24**, with #24 treated as a distinct generator-disjoint experiment).
3. Improve the reliability and interpretation of outputs (**#22 and #29**).
4. Evaluate robustness and security under explicit threat models (**#16 and #28**).
5. Improve integration, privacy, provenance, and reporting (**#31–#35**).
6. Keep high-cost exploratory directions visible but deferred (**#19 and #26**, with #21 and #23 subject to data and relevance).

The long-term objective is a **reproducible, research-grade audio deepfake detection platform** whose claims are supported by independent evaluation, whose limitations are explicit, and whose engineering interface is safe and auditable.

**This document is a proposed backlog and roadmap only. It does not approve new scope, alter existing project gates, or authorize implementation.**
