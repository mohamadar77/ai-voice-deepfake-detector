# Project workflow and pipeline

This document describes what is implemented. The offline experiment path and the serving path both exist: five candidate models (LR baseline and four CNN runs) were trained and evaluated under the locked protocol (REPORTED), and the deployed model (`cnn_augmented_seed1`) is served through FastAPI and Streamlit and packaged in Docker. The data exploration and its shortcut-only baseline were added after `v0.1.0` ([results](data.md#data-exploration-24-december-2026)). The training-fitted PCA/K-means diagnostics are **not implemented** (open in [`../TODO-Plan.md`](../TODO-Plan.md)). See the [reproduction guide](reproduction.md) for commands, the [model card](model-card.md) for measured results and the [architecture plan](architecture-and-delivery-plan.md) for design contracts.

## Offline experiment path

```mermaid
flowchart TD
    A[Official protocols and permitted local audio] --> B[Audited manifest and provenance]
    B --> T[Training partition]
    B --> D[Speaker-grouped development reservation]
    B --> E[Locked evaluation membership]
    T --> P[Shared decoder, windows and features]
    P --> M[LR baseline, clean CNN, augmented CNN]
    D --> S[Selection development: checkpoints and deployment choice]
    M --> S
    S --> H[Reserved development: operating thresholds]
    H --> F[Frozen bundles, protocol, transforms and hashes]
    E --> F
    F --> I[Shared scorer: one score per original clip]
    I --> R[Predictions, metrics, paired robustness and failure report]
```

Dataset sizes come from the audited protocol counts in [`data.md`](data.md). The upload interface supports WAV/FLAC. No cloud storage is used.

Train/development feature exploration cannot use final-test outcomes. Split original clips before windows and augmentation. Fit statistical transforms on training only. Use the same deterministic clip scorer for development, locked evaluation and serving. Training augmentation and random cropping are separate, explicitly seeded training operations.

The locked comparison includes the baseline and both CNN training conditions, not just the deployed winner. The deployed bundle is selected from development results only. In this project that rule was written down after the locked report had been read, so the choice is not a blind selection ([`deployed-model-decision.md`](deployed-model-decision.md)). Set each reported model's threshold on reserved development speakers after model selection. Record the development false-alarm target of at most 5%; do not imply a final-test guarantee.

Robustness is clean audio, one compression setting (Opus 24 kbps) and two noise levels (20 dB and 10 dB SNR), applied to both classes on the same source clips from `configs/robustness_spec.yaml`, plus an evaluation-only silence-trim shortcut diagnostic. Parameters, seeds, membership and metric rules were frozen before final predictions. Speed and pitch changes are deferred. Reports carry EER, macro F1, balanced accuracy, ROC AUC, class counts, confusion matrices, human false positives, synthetic detection and slice counts; the bootstrap interval is emitted for slice EER only ([`evaluation-protocol.md`](evaluation-protocol.md) section 6).

## Serving path

```mermaid
flowchart LR
    U[Streamlit upload] --> A[FastAPI input validation]
    A --> S[Shared versioned clip scorer]
    B[Trusted local model bundle] --> S
    S --> J[Typed score response]
    J --> U
    A --> C[Cleanup on success, error and cancellation]
```

The API owns decoding and inference. Streamlit calls it rather than loading another model. Load a verified bundle once per worker. Initially use one worker and bounded inference concurrency; increase only after measurement. The bundle contains the feature specification, training-fitted transforms, model parameters, score direction, aggregation rule, threshold and version/hash metadata.

Response fields (implemented in `voice_detector.serving`, config in `configs/serving.yaml`): `request_id`, `score`, `score_direction`, `threshold`, `decision` (`flagged_spoof_like` or `not_flagged`, not a verdict), `decision_rule`, `n_windows`, `duration_seconds`, `source_sample_rate_hz`, `model_id`, `model_version`, `preprocessing_version`, `aggregation_rule`, `bundle_hash`, `processing_ms`, `warnings`, and a `notice`. There is no `label`, `confidence` or probability field. A spectrogram is an input visualization, not a causal explanation.

Endpoints: `POST /predict` (one multipart `file` part), `GET /health` (process alive), `GET /ready` (pinned bundle verified and warmup passed), `GET /model` (versions, pins, limits and limitations). The service loads the same bundle through the same `load_cnn_scorer` as evaluation, refuses to start if the bundle hash or the exact threshold differs from the pins in `configs/serving.yaml`, applies the evaluation torch settings, and scores one window set per clip. Uploads are uncompressed WAV (PCM or float) or FLAC, 1–30 seconds, at most 20 MiB. The container is identified from its first bytes before the audio library opens anything (MP3, OGG, AIFF and compressed WAV encodings such as MP3, ADPCM, GSM, mu-law or A-law get 415; a WAV or FLAC whose header cannot be read, or whose decoded length does not match its header, gets 400; an empty upload, or a FLAC that does not declare its length, gets 422). A PCM WAV that was cut off is scored on the samples present, and `duration_seconds` reports their length. The byte cap and a 30 s upload deadline are enforced on the stream for every request, header limits are checked before decoding, decoding is in memory through the shared `load_waveform`, and the decoded length must match the header. Uploads over 1 MiB pass through Starlette's anonymous temporary file (a RAM disk in the container), closed before scoring; the service writes no audio and keeps none after the response, failures included. Logs carry only allowlisted fields (no audio, filenames, scores or addresses); WebSocket support is off, and library loggers that quote request content are silenced. The threshold was fixed on clean development audio and does not transfer under codec or noise (issue #83); every response carries that caveat in `notice`. Run `voice-detector serve --check` to verify a host before serving; the container runs `python -m voice_detector.serving`, which imports no training or evaluation code. Known limit of the localhost demo: uvicorn has no timeout for a connection that never sends a request, so 16 such connections (`limit_concurrency`) make every endpoint answer 503 until they close. A response sent before an upload has fully arrived closes the connection, so slow uploads do not hold slots past their deadline.

## Local packaging

One application image (`Dockerfile`, linux/amd64, CPU-only torch wheels) runs two services, `api` and `ui`, orchestrated by `compose.yaml`: read-only root filesystem, tmpfs `/tmp`, all capabilities dropped, ports bound to `127.0.0.1`. The trusted bundle is mounted read-only; audio, artifacts and checkpoints are never baked into Git or the image. Container-versus-library score parity was checked on 198 development clips (maximum absolute difference 0.0, 0 decision flips; [`model-card.md`](model-card.md) section 6).

## Command inventory

Entry point: `uv run voice-detector <command>` (`src/voice_detector/cli.py`). Arguments and defaults for each command are in [`reproduction.md`](reproduction.md); `--help` is authoritative.

| Command | Stage | Reads audio | Needs dataset |
| --- | --- | --- | --- |
| `smoke` | Validate imports and runtime | no | no |
| `protocol-audit` | Count labels, attacks and speakers in an official CM protocol | no | protocol file only |
| `build-manifest` | Per-clip manifest (CSV and SQLite) with checksums | headers + hashing | yes |
| `reserve-development` | Freeze the speaker-grouped `select` / `threshold` split | no | manifest |
| `explore-data` | Clip measurements, class comparison and shortcut-only baseline, in two stages (`--stage measure`, then `--stage report`) | `measure` only: train and development | yes |
| `extract-features` | Pooled MFCC feature cache for train and development | yes | yes |
| `train-lr` | MFCC + Logistic Regression bundle and development report | no | feature cache |
| `cnn-pilot` | Synthetic-data CPU timing pilot | no | no |
| `train-cnn` | Log-Mel CNN bundle (`--augmented` for the augmented family) | yes | yes |
| `eval-freeze` | DRAFT to FROZEN evaluation record over declared bundles | no | manifest + bundles |
| `eval-score` | Score every frozen candidate and condition into a prediction store | yes | yes |
| `eval-report` | Metrics, slices and bootstrap intervals from a scored store | no | store |
| `eval-supplement` | Post-report supplementary analysis (outside Phase 1; needs explicit authorization on an evaluation store) | no | store |
| `serve` | FastAPI scorer; `--check` verifies the pinned bundle and exits | uploads only | bundle |

### What `explore-data` refuses

These are the main refusals. Each prints a JSON `reason`, and all but the last exit before the `select` role is scored.

| Reason | Cause |
| --- | --- |
| `invalid_workers` | `--workers` is below 1 or above the number of cores |
| `la_root_not_set`, `catalog_not_found`, `manifest_not_verified` | The dataset path or the manifest is missing, or the manifest is not the frozen one |
| `not_measured`, `measurements_are_stale` | The per-clip table is missing, or the commit, settings, manifest or files changed since it was written. Run `--stage measure` again |
| `already_scored` | An earlier run scored, or started to score, the `select` role. Repeat it only with `--rerun-reason`; the next report lists every earlier run |
| `unreadable_run_record` | The record of an unfinished run is damaged |
| `private_content_in_rerun_reason` | The reason holds a path, the host name, or a clip or speaker ID |
| `private_content_in_report` | The same check on the finished reports. The role has been scored, but no report is written |

The committed `reports/data_exploration.json` counts as an earlier run.

### What the evaluation commands refuse

A freeze record pins the model bundles, the manifest (identity fields, checksums, attack, speaker, source recording and duration), the settings files beside the evaluation protocol, the audio and preprocessing settings, and the development reservation record. Each prediction store pins the commit, the library versions and whether tracked files were clean. Each refusal below prints a JSON `reason` and leaves the record as it was.

| Command | Reason | Cause |
| --- | --- | --- |
| `eval-freeze` | `settings_not_pinned` | `--evaluation-config` is not an `evaluation_protocol.yaml` with a `robustness_spec.yaml` beside it |
| `eval-freeze` | `reservation_record_not_found`, `reservation_invalid`, `reservation_mismatch` | The record is missing or fails its checks, or the catalog's development roles differ from it |
| `eval-freeze` | `bundle_provenance_mismatch` | A bundle's run record shows other splits, another training manifest or reservation, or other development class counts |
| `eval-freeze` | `bundle_without_provenance` | A CNN run record names neither a manifest nor a reservation (the four bundles published with `v0.1.0`) |
| `eval-score` | `record_predates_checks` | Evaluation scoring under a record made before these checks |
| `eval-score` | `analysis_fields_mismatch`, `preprocessing_settings_mismatch`, `config_hash_mismatch`, `bundle_hash_mismatch` | Something differs from what was frozen |
| `eval-score` | `audio_checksum_mismatch` | A file differs from its manifest checksum; earlier conditions stay, and `--resume` continues with the right file |
| `eval-score` | `tracked_files_changed`, `provenance_mismatch` | Evaluation scoring from changed files, or with another commit or library version than the development store |
| `eval-score` | `code_changed_during_run` | The code or a library changed while scoring; that condition is not saved |
| `eval-report` | `bootstrap_required`, `bootstrap_invalid` | A locked report without `--bootstrap`, or with settings that give no interval |
| `eval-report` | `no_usable_interval` | No evaluation slice has a finite interval. The record stays `SCORED` |
| all three | `record_invalid` | The freeze record has an unknown field, a partial or malformed pin, or a version this command cannot handle |
| `eval-report` | `provenance_mismatch`, `tracked_files_changed` | The two stores disagree, or the report would run from changed files. The report may come from a later, reviewed commit, which it names |

So no commit or pull may happen between development and evaluation scoring, and no tracked file may be edited while a run is going: the condition being scored would be discarded. Score from a worktree of its own. If a refusal leaves a store with no predictions, delete it before running again. A run made entirely with older code is not stopped by these checks.

### What `train-cnn` refuses

Each refusal prints a JSON `reason` and exits before any training.

| Reason | Cause |
| --- | --- |
| `bundle_exists` | The output folder holds files, is not a folder, or is a mount point. There is no `--force` |
| `empty_catalog` | The manifest catalog has no rows |
| `unreadable_frozen_record` | The committed reservation record is missing, or fails its own checks |
| `reservation_mismatch` | The catalog differs from that record: a clip missing or added, or a changed label, split, role or checksum |
| `bundle_unwritable` | Nothing can be created beside the output folder |

`train_cnn` also raises if a development clip does not fall in exactly one role. The bundle is written to a temporary folder beside the target and renamed into place. Its run record holds the SHA-256 of the weights and normalization file, which the loader checks before loading either; bundles saved without these checksums load as before. The record also holds the manifest hash, the reservation record's hash, Python and dependency versions, CPU model and count, torch thread count and whether tracked files were clean. It holds no hostname.

Streamlit: `uv run streamlit run src/voice_detector/ui.py`, where `src/voice_detector/.streamlit/config.toml` applies (127.0.0.1, 20 MiB uploads). Helper scripts in `scripts/`: `docker_smoke.sh` (with `container_checks.py`, the checks it runs inside the containers), `latency_benchmark.py`, `container_parity.py`, `archive_artifacts.sh`, `preflight.sh`, `setup_linux-vm.sh`, and the presentation helpers `generate_demo_clips.py`, `demo_backup.py`, `demo_setup.sh`.
