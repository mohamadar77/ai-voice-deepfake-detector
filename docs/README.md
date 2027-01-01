# Documentation index

Each active document below is the single authority for the subject named next to
it. When two documents disagree, the owner listed here wins and the other one is
wrong. Task completion lives only in [`../TODO-Plan.md`](../TODO-Plan.md); no
document in this directory keeps a second checklist.

Two kinds of authority exist, and prose is the weaker one. Where a document says so
explicitly, a **machine-readable record under `../configs/` or `../reports/` wins
over the prose that describes it** - because the code reads the record, not the
prose. Those records are listed under "Machine-readable authorities" below. Anything
not listed in this file is not an authority; see "Not authoritative" at the end.

## Project overview and proposal

| Document | Authoritative for |
| --- | --- |
| [`../README.md`](../README.md) | Public overview, supported use, quick start |
| [`AI_Voice_Deepfake_Detector_Final_Project_Proposal.docx`](AI_Voice_Deepfake_Detector_Final_Project_Proposal.docx) | The frozen proposal: scope, commitments, acceptance. Never edited (SHA-256 recorded in the architecture plan) |
| [`../TODO-Plan.md`](../TODO-Plan.md) | Task completion and execution status (single source of truth) |
| [`roadmap.md`](roadmap.md) | Milestone sequence and remaining execution priorities |

## Architecture and implementation

| Document | Authoritative for |
| --- | --- |
| [`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md) | Design contracts, architecture decisions, dated deviations from the proposal |
| [`pipeline.md`](pipeline.md) | The implemented offline and serving pipeline and its command inventory |

## Setup and reproduction

| Document | Authoritative for |
| --- | --- |
| [`reproduction.md`](reproduction.md) | Commands, order, prerequisites and expected outputs, from a fresh checkout to the demo. Its verification status says which sections have been run |
| [`environment.md`](environment.md) | Supported platforms, the hosts used, development loop, disk budget |

## Data

| Document | Authoritative for |
| --- | --- |
| [`data.md`](data.md) | ASVspoof 2019 LA provenance, licence, checksums, manifest schema, development reservation; and the provenance of the presentation's demonstration clips, which are illustrative and never measured on |

## Evaluation methodology and results

| Document | Authoritative for |
| --- | --- |
| [`pre-tuning-protocol.md`](pre-tuning-protocol.md) | Selection metric, tuning budget and threshold rule declared before any development score existed |
| [`evaluation-protocol.md`](evaluation-protocol.md) | Locked-evaluation methodology and interpretation rules (written before the report was generated) |
| [`evaluation-results-g2.md`](evaluation-results-g2.md) | The locked REPORTED results, failure analysis and research-question mapping |
| [`df-transfer-protocol.md`](df-transfer-protocol.md) | Phase 2: the ASVspoof 2021 DF transfer test's fixed rules, reading order and what each result changes (written before any DF scoring) |

## Model selection and model card

| Document | Authoritative for |
| --- | --- |
| [`deployed-model-decision.md`](deployed-model-decision.md) | Why `cnn_augmented_seed1` is deployed, and the selection-order caveat |
| [`model-card.md`](model-card.md) | Intended use, measured performance, failures and limitations of the deployed model (still marked draft; open items are listed in its status line) |

## Presentation and course coverage

| Document | Authoritative for |
| --- | --- |
| [`presentation.html`](presentation.html) | The delivered 12-slide deck |
| [`presentation-outline.md`](presentation-outline.md) | Speaker notes and timing for that deck |
| [`course-coverage.md`](course-coverage.md) | Syllabus topic to project evidence, with implemented / design-only / not-implemented status |

## Machine-readable authorities

Where the prose and the record disagree, these win, and the documents that depend on
them say so in their own text. They are committed; the large artifacts they refer to
are not.

| Record | Authoritative for | Prose that defers to it |
| --- | --- | --- |
| [`../configs/pre_tuning_protocol.yaml`](../configs/pre_tuning_protocol.yaml) | The declared selection metric, tie-break, aggregation, threshold rule and LR budget, as loaded and checked by `pretuning.py` | [`pre-tuning-protocol.md`](pre-tuning-protocol.md): "Where the two disagree, the YAML is authoritative, because the code reads the YAML" |
| [`../configs/evaluation_protocol.yaml`](../configs/evaluation_protocol.yaml) | What the locked evaluation actually computed: candidates, conditions, slices, bootstrap specification | [`evaluation-protocol.md`](evaluation-protocol.md): "where the two differ, the YAML and the freeze record define what was computed" |
| [`../reports/evaluation_freeze_g2.json`](../reports/evaluation_freeze_g2.json) | The frozen evaluation identity: state, candidates, bundle hashes, frozen thresholds, manifest hash, git commit. The committed copy is the **FROZEN** copy (sha256 `cfd1406c…`); the REPORTED copy lives on the host | [`evaluation-protocol.md`](evaluation-protocol.md), [`evaluation-results-g2.md`](evaluation-results-g2.md), [`model-card.md`](model-card.md) |
| [`../reports/dev_reservation_frozen.json`](../reports/dev_reservation_frozen.json) | Frozen membership of the speaker-grouped `select` / `threshold` development split (15 / 5 speakers) | [`data.md`](data.md), "Development reservation" |
| [`../configs/dev_reservation.yaml`](../configs/dev_reservation.yaml) | The reservation rule the frozen record was derived from | [`data.md`](data.md), [`pre-tuning-protocol.md`](pre-tuning-protocol.md) |
| [`../configs/robustness_spec.yaml`](../configs/robustness_spec.yaml) | Robustness condition parameters and seeds, the silence-trim diagnostic, and the CNN training-augmentation recipe | [`pipeline.md`](pipeline.md), [`model-card.md`](model-card.md) |
| [`../configs/serving.yaml`](../configs/serving.yaml) | The deployed bundle hash and exact threshold the service refuses to start without | [`pipeline.md`](pipeline.md), [`deployed-model-decision.md`](deployed-model-decision.md) |
| [`../configs/deployed_model_summary.yaml`](../configs/deployed_model_summary.yaml) | The measured numbers the Streamlit UI displays, copied one-way from [`evaluation-results-g2.md`](evaluation-results-g2.md) and pinned by `tests/test_ui.py` | [`model-card.md`](model-card.md) |
| [`../configs/cnn_study.yaml`](../configs/cnn_study.yaml) | The `mel-v1` feature contract, CNN architecture/budget and declared seeds | [`model-card.md`](model-card.md), [`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md) |
| [`../configs/silence/`](../configs/silence/) | The silence-robust training programme (#84): E0 probe settings (`probes.yaml`), E1/E2 probe settings (`probes_e1e2.yaml`), the training treatment (`edge_policy.yaml`), the design 6.1 check (`check_treatment.yaml`), the E1/E2 study (`cnn_study_e1e2.yaml`), the E1 against E2 stop rules `compare-silence` reads (`compare_e1e2.yaml`) and the bundle pins `probe-dev` accepts (`bundle_pins.yaml`) | [`pipeline.md`](pipeline.md), [`reproduction.md`](reproduction.md) |
| [`../configs/df/manifest.yaml`](../configs/df/manifest.yaml) | Codec and vocoder names, bona fide values and file map columns of the ASVspoof 2021 DF text files | [`data.md`](data.md) |
| [`../configs/phase2/evaluation_protocol.yaml`](../configs/phase2/evaluation_protocol.yaml) | What the DF transfer test computes: conditions, tag slices, primary slice, wiring check, bootstrap specification. Beside it, `default.yaml`, `cnn_study.yaml` and `robustness_spec.yaml` are byte-identical copies of the Phase 1 files of those names | [`df-transfer-protocol.md`](df-transfer-protocol.md): "that file and the freeze record win" |

## Future research

| Document | Authoritative for |
| --- | --- |
| [`research-backlog.md`](research-backlog.md) | Everything outside the committed Phase 1 scope, including the Phase 1 to Phase 2 pull gate |
| [`multi-model-design.md`](multi-model-design.md) | Proposed multi-model extension (embedding layer, heads, fusion): design for future work, scope decided, nothing implemented |

## Repository governance and contributor workflow

| Document | Authoritative for |
| --- | --- |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | Contribution workflow, review expectations and required checks; does not override project scope or evaluation rules |
| [`../AGENTS.md`](../AGENTS.md) | Repository-wide coding, data-handling, reproducibility and evaluation constraints for contributors and coding agents |
| [`repository-guide.md`](repository-guide.md) | GitHub repository metadata recommendations, branch/PR workflow, issue/project usage, settings and release process |
| [`../SECURITY.md`](../SECURITY.md) | Private reporting and handling of security vulnerabilities |
| [`../SUPPORT.md`](../SUPPORT.md) | Where to ask usage and project questions |
| [`../CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) | Community behavior and enforcement expectations |
| [`../CHANGELOG.md`](../CHANGELOG.md) | User-facing record of project and repository changes; not task status or experiment results |

`TODO-Plan.md` remains the single task-status authority. GitHub Issues and the
existing Delivery project board carry discrete work items and coordination, not a
second copy of the checklist. The frozen proposal, architecture plan, machine-readable
evaluation records and all other authorities above retain their existing precedence.

## Historical archive

[`archive/`](archive/) holds point-in-time records kept for provenance:

- [`archive/architecture-review-2026-10-13.md`](archive/architecture-review-2026-10-13.md): the architecture review behind the two-phase plan.
- [`archive/dl120-verification-tracker.md`](archive/dl120-verification-tracker.md): the host runbook and log for the 5-candidate freeze, locked scoring and report.
- [`archive/lr-baseline-review-2026-10-14.md`](archive/lr-baseline-review-2026-10-14.md): the review of the LR baseline slice.

Archived documents are historical. They are not edited to match the present, so
they may describe work as pending that has since finished and name scripts or
flags that have changed. Read current decisions and status from the active
documents above, never from the archive.

## Not authoritative

Material that may appear in or beside this directory and is **not** a source of
truth for anything. Nothing here may be cited as project status, scope or design.

| Item | What it is |
| --- | --- |
| `research/INCREMENTAL_UPGRADES_AND_ROBUSTNESS_HARDENING.md` | A superseded external planning input (26 October 2026). Its genuinely missing items were migrated in PR #113, which recorded the decision not to adopt it; it was written without access to this repository, carries an expired schedule of its own, and prescribes duplicate filenames that must not be created. Kept for reference only, by the owner's decision of 6 November 2026; this does not adopt it. |
| `prompts/` | Agent work orders. They describe work someone intends to have done, not the state of the system, and their design statements are proposals until migrated into the documents above. Kept for reference only. |
| `../reports/documentation-audit-step1.md`, `../reports/documentation-reconciliation-step2a.md` | Dated audit and reconciliation records. They report on the documentation at a point in time; the documents they examine remain the authorities. |
| Any other untracked working notes the owner keeps under this directory | Working material the owner has not published. Leave untracked and untouched. |
