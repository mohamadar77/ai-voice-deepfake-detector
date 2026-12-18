# Changelog

Notable project and repository changes are recorded here. This file is not the source
of truth for task completion (`TODO-Plan.md`), evaluation results or model behavior;
see [`docs/README.md`](docs/README.md) for the authoritative record for each topic.

## Unreleased

### Added

- `docs/multi-model-design.md`: preliminary design review for a multi-model extension
  (reusable embedding layer, pluggable heads, calibrated fusion). Design record only;
  no code implements it.

## 0.1.0 - 2026-12-16

Phase 1, the graduation release:
[release notes](https://github.com/mohamadar77/ai-voice-deepfake-detector/releases/tag/v0.1.0).

### What it contains

- ASVspoof 2019 LA manifest, speaker-grouped development reservation and shared
  preprocessing.
- MFCC + Logistic Regression baseline and four log-Mel CNN runs (clean and augmented, two
  seeds each).
- Locked evaluation with robustness conditions and a silence-trim diagnostic
  ([results](docs/evaluation-results-g2.md)).
- FastAPI service, Streamlit UI and Docker image for the deployed model,
  `cnn_augmented_seed1`.

### Added since the presentation

- Apache-2.0 licence for the code and documentation. It does not cover the ASVspoof data
  or the model bundle.
- Release sign-off record, waivers W1-W3 and deviations D1-D4 (`TODO-Plan.md` and the
  architecture plan's deviation register).
- Results of a fresh-checkout run of data preparation and the baseline
  ([`docs/reproduction.md`](docs/reproduction.md)).

### Fixed and corrected since the presentation

- `scripts/demo_setup.sh` runs directly on the Linux host.
- The 838 FLAC files outside the manifest are identified as speaker-verification
  enrollment clips.
- Documents no longer claim that the whole pipeline is reproducible, that training records
  hold dependency versions, that no source maps exist, or that the latency benchmark ran
  250 rounds (it was 250 requests).

### Known limitations

- The frozen threshold does not transfer to compressed or noisy audio, and the models
  partly rely on silence cues. See the [model card](docs/model-card.md), still a draft.
- The serving code has not had its planned review
  ([#89](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/89)).
- CNN training, the locked evaluation and the report have not been repeated from a fresh
  checkout ([#107](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/107)).
- The model bundle is not published; only its checksums are.

### Repository governance

- Add contributor guidance aligned with `AGENTS.md` and the project's evaluation and
  data-handling constraints.
- Document GitHub repository settings, branch workflow, issue usage and release gates.
- Add structured issue and pull-request templates.

None of the changes since the presentation alters a model, threshold, locked result or
serving behavior.
