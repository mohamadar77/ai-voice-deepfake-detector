# Roadmap

Sequence and milestones only. Whether an individual task is done is recorded in
[`../TODO-Plan.md`](../TODO-Plan.md), the single status authority; this file
deliberately keeps no checklist of its own. Scope, contracts and dated deviations:
[`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md). The
[frozen proposal](AI_Voice_Deepfake_Detector_Final_Project_Proposal.docx) is the
source of truth for commitments. Dates below are schedule targets, not guarantees.

**The question Phase 1 answers:** *Can we build a reliable AI-generated voice
detector, and scientifically demonstrate where it succeeds, where it fails, and why?*

## Two phases

- **Phase 1, graduation release (presented 5 November 2026).** A working
  end-to-end system, correct methodology, experiments with recorded seeds and
  configurations, measured results and failure analysis, a demo and a presentation.
  Correctness is never traded for the deadline. Released as
  [`v0.1.0`](https://github.com/mohamadar77/ai-voice-deepfake-detector/releases/tag/v0.1.0)
  on 16 December 2026.
- **Phase 2, post-graduation research.** Everything in
  [`research-backlog.md`](research-backlog.md). Not started in Phase 1.

## Where the project stands (16 December 2026)

**Presented, and released as `v0.1.0`.** The presentation was delivered
on **5 November 2026** (owner, recorded 2026-11-06; no repository artifact records the
event). On 16 December the owner approved three dated waivers (W1-W3), four deviations
(D1-D4) and the release choices, and `v0.1.0` was published the same day. The feature
freeze (26 October) has passed: no new models, datasets or extensions. Milestones G0 to
G3 are complete in substance. G4 is partly delivered and G5 is waived:

| Milestone | Outcome | Evidence |
| --- | --- | --- |
| G0 feasibility and data contract | Passed 11 Oct | [`data.md`](data.md), [`environment.md`](environment.md) |
| G1 data and baseline | Manifest, development reservation, metrics, MFCC cache, LR baseline, CNN timing pilot | [`data.md`](data.md), [`pre-tuning-protocol.md`](pre-tuning-protocol.md) |
| G2 CNN and protocol freeze | Four CNN runs (clean and augmented, two seeds), robustness spec with silence-trim diagnostic, all-candidate FROZEN record | `reports/evaluation_freeze_g2.json` |
| G3 locked evaluation and demo | Locked scoring and report REPORTED 18 Oct; deployed model recorded 20 Oct; serving API, Streamlit UI, Docker image, latency benchmark and container parity; model card draft | [`evaluation-results-g2.md`](evaluation-results-g2.md), [`deployed-model-decision.md`](deployed-model-decision.md), [`model-card.md`](model-card.md) |
| G4 release and verification | **Partly delivered, after the date.** Demo record 6 Nov; fresh-checkout run of data preparation and the baseline 16 Dec. CNN retraining and the locked re-score are waived (W2) | [`reproduction.md`](reproduction.md), [`data.md`](data.md); [#107](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/107), [#108](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/108), [#109](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/109), [#110](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/110), [#112](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/112) stay open |
| G5 rehearsal and backup | **Waived 16 Dec (W3).** No rehearsal, backup recording or fallback check is recorded | Decisions table in [`../TODO-Plan.md`](../TODO-Plan.md); [#111](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/111) closed with the release |
| Presentation | **Delivered 5 Nov 2026** | Owner statement, recorded 2026-11-06; not corroborated by a repository artifact |

Two items planned for G2 were not delivered: the EDA / exclusion report with the
shortcut-only baseline (#6, waiver W1) and the training-fitted PCA / K-means diagnostics
(#36, deviation D1). Locked results are final; nothing in the remaining work may change a
threshold, checkpoint or locked number
([`evaluation-protocol.md`](evaluation-protocol.md) section 8).

## Open after the release

Phase 1 is closed. None of these blocks it, and the `v0.1.0` tag is not moved or reused:
a correction goes into a new version.

1. **Finish the serving follow-ups** ([#89](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/89)). The
   code review is done and its fixes are merged
   ([PR #139](https://github.com/mohamadar77/ai-voice-deepfake-detector/pull/139), 23 December).
   The provisional hint thresholds and three design decisions are left.
2. **Complete the record where it is still possible (owner).** The demo clip counts, the
   own-voice clip's score on the day and the prompt author
   ([#109](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/109)); the presenting laptop's architecture, whose container was never
   parity-checked against the `linux/amd64` evaluation build
   ([#108](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/108)); and the dataset mirror URL
   ([#112](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/112)) in [`data.md`](data.md).
3. **The rest of the fresh-checkout reproduction:** CNN training, the locked evaluation and
   the report ([#107](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/107), waiver W2).
4. **The model card's open items;** it was released marked DRAFT
   ([#110](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/110)).

## Optional, and never required for sign-off

Documentation or analysis of existing results only, never new model work. None of
these is a release blocker; each is either disclosed as undelivered or left open:

- EDA figures, exclusion report and the shortcut-only baseline (#6), which would
  strengthen the silence-shortcut finding (#84) with a development-only control.
- PCA / K-means diagnostics (#36). The frozen proposal commits to training-fitted
  PCA and clustering views. They were not run in this release (deviation D1).
- CI hardening (#15 to #29), parked until the core work finishes.

## Deferred beyond Phase 1

ASVspoof 2021 DF transfer, In-the-Wild / WaveFake, frozen transformer embeddings,
LSTM and extra model families, matched-input controls (#39), min t-DCF (#38),
calibration and abstention, cloud deployment, extensive hyperparameter search, and
the RAG evidence assistant (no-go, #37) and MCP. See
[`research-backlog.md`](research-backlog.md) and the deviation register.

## Stop/go rules

- No new models, datasets or extensions after the feature freeze. Allowed: analysis
  text, honest-framing updates, presentation material, bug fixes in existing code.
- The locked evaluation is REPORTED: no retuning, threshold change, checkpoint swap,
  re-run or additional look at evaluation predictions without the owner's explicit
  authorization and a declared specification.
- A baseline win, a weak unseen-attack result, a below-chance condition or a
  silence-shortcut collapse is a valid finding. Report it.
- Evaluation audio and features never leave the host.
- The presentation has happened, so the old cut rule (drop optional work before
  the rehearsal, the fallback demo or the model-card honesty items) no longer has
  anything to protect. What replaces it: nothing still owed may be closed by
  assertion. An item is either evidenced, or disclosed as a dated waiver.

## Definition of done

Phase 1 is done when the acceptance checklist at the end of
[`../TODO-Plan.md`](../TODO-Plan.md) is satisfied or each unmet line is disclosed as
a deviation, and the presentation has been rehearsed.

**Amended 16 December 2026 (owner, waiver W3).** The rehearsal condition is waived: the
presentation has been delivered and no rehearsal is recorded. The three unmet acceptance
lines have dated waivers (W1-W3). With `v0.1.0` tagged on the same day, Phase 1 is done.
