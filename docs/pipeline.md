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

Multi-channel audio is averaged to mono on every path, so `audio.mono` in `configs/default.yaml` must be `true`: `load_config` refuses any other value before a bundle is loaded or audio is read, and the CLI and `serve` report that refusal as `config_invalid` with exit code 1 and no traceback (the helper scripts under `scripts/` call `load_config` directly and show a traceback instead). Only the MFCC/Logistic Regression path ever read that setting — every CNN-era caller builds its own `AudioConfig` and averages regardless — so `mono: false` would have given the two model families different audio from the same clip. `load_waveform(source, AudioConfig(mono=False))` still takes channel 0 as a library call; it is the configuration route that is closed (#137). Widening the same check to `audio.sample_rate_hz` and `audio.window_seconds` is [#72](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/72).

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

Endpoints: `POST /predict` (one multipart `file` part), `GET /health` (process alive), `GET /ready` (pinned bundle verified and warmup passed), `GET /model` (versions, pins, limits, limitations and the deployed bundle's log-Mel settings). Its payload is `model-info-v2`: it gains a `mel` object (`sample_rate_hz`, `n_fft`, `hop_length`, `n_mels`, `fmin`, `fmax`, `window_seconds`), which is `null` for a model family with no Mel front end, and which the Streamlit page uses to draw its spectrogram instead of library defaults (#137); the Mel epoch itself stays in `preprocessing_version`. A bundle whose published Mel settings cannot describe a spectrogram is refused at startup (`model_description_invalid`), so `/model` and `/ready` never answer 500 for it. The service loads the same bundle through the same `load_cnn_scorer` as evaluation, refuses to start if the bundle hash or the exact threshold differs from the pins in `configs/serving.yaml`, applies the evaluation torch settings, and scores one window set per clip. Uploads are uncompressed WAV (PCM or float) or FLAC, 1–30 seconds, at most 20 MiB. The container is identified from its first bytes before the audio library opens anything (MP3, OGG, AIFF and compressed WAV encodings such as MP3, ADPCM, GSM, mu-law or A-law get 415; a WAV or FLAC whose header cannot be read, or whose decoded length does not match its header, gets 400; an empty upload, or a FLAC that does not declare its length, gets 422). A float WAV with NaN or inf samples, or with values the shared decoder's float32 conversion turns into inf, gets 422 `unscorable_audio` at every accepted sample rate. A PCM WAV that was cut off is scored on the samples present, and `duration_seconds` reports their length. The byte cap and a 30 s upload deadline are enforced on the stream for every request, header limits are checked before decoding, decoding is in memory through the shared `load_waveform`, and the decoded length must match the header. Uploads over 1 MiB pass through Starlette's anonymous temporary file (a RAM disk in the container), closed before scoring; if that temporary folder fills up, the request gets 503 `server_busy` and the connection is closed; the service writes no audio and keeps none after the response, failures included. Logs carry only allowlisted fields (no audio, filenames, scores or addresses); WebSocket support is off, and library loggers that quote request content are silenced. The threshold was fixed on clean development audio and does not transfer under codec or noise (issue #83); every response carries that caveat in `notice`. Run `voice-detector serve --check` to verify a host before serving. `voice-detector serve` and the container's `python -m voice_detector.serving` both import no training or evaluation code. While no request is being handled, a connection that sends nothing for `server.timeout_keep_alive_seconds` (5 s), or has not completed its request headers 5 s after their first byte (at most about 10 s in all), is closed, so idle or trickling connections cannot keep the `limit_concurrency` (16) slots full; uvicorn has no setting for this, so the service runs its httptools protocol with that one deadline added (`serving/http_deadline.py`). uvicorn counts the connection asking, so `/health` needs fewer than 15 other open connections. A response sent before an upload has fully arrived closes the connection, so slow uploads do not hold slots past their deadline.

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
| `train-cnn` | Log-Mel CNN bundle (`--augmented` for the augmented family); with a `cnn-study-v2` study file, one E1 or E2 run that writes two bundles (#84) | yes | yes |
| `eval-freeze` | DRAFT to FROZEN evaluation record over declared bundles | no | manifest + bundles |
| `eval-score` | Score every frozen candidate and condition into a prediction store | yes | yes |
| `eval-report` | Metrics, slices and bootstrap intervals from a scored store | no | store |
| `eval-supplement` | Post-report supplementary analysis (outside Phase 1; needs explicit authorization on an evaluation store) | no | store |
| `serve` | FastAPI scorer; `--check` verifies the pinned bundle and exits | uploads only | bundle |
| `probe-dev` | Silence probes of the CNNs on development `select` clips (#84): E0 on the Phase 1 bundles (`probes.yaml`), or E1 and E2 bundles with the `treated` and `treated-no-fill` conditions (`probes_e1e2.yaml`, `silence-probes-v3`); `--check` verifies and exits, `--stage report` rebuilds the report from the store | score: yes; `--check`: hashes only; report: no | score and `--check`: yes |
| `check-treatment` | The design 6.1 check of the treated training windows (#84); one run counts. It trains and scores no CNN; `--check` verifies and exits | run: train and `select`; `--check`: hashes only | yes |
| `compare-silence` | E1 against E2 (#84, WP3c): reads `probe-dev` stores of v3 runs and writes one aggregate report with each stage's reading and the matching row of the stage tables in [`reproduction.md`](reproduction.md) (`configs/silence/compare_e1e2.yaml`). Torch-free | no | no |
| `build-df-manifest` | Combined manifest of the 2019 LA development rows and the ASVspoof 2021 DF `eval` trials, with clip tags; `--metadata-only` checks the text files and exits | build: every DF file; `--metadata-only`: no | DF keys and file maps; a build also needs the DF audio and the LA manifest |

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

### What `probe-dev` refuses

Each prints a JSON `reason`. The first group of rows is checked before any clip is scored
(`private_content_in_report` can also refuse a finished report). The second group can stop
a run after scoring has started, because it needs the audio: the run is then recorded with
that reason as its outcome and must be scored again.

| Reason | Cause |
| --- | --- |
| `missing_arguments`, `arguments_not_used`, `invalid_max_clips` | The arguments do not fit the stage, or a `silence-probes-v3` run has no `--compare-settings` (a v2 run takes none) |
| `compare_settings_invalid`, `compare_settings_incomplete` | The compare settings do not load, name another probe file or bootstrap, or still lack the Phase 1 trim rises |
| `already_scored`, `private_content_in_rerun_reason`, `unreadable_report` | An earlier attempt needs `--rerun-reason`, the reason or an earlier record names a path, host or ID, or the report at `--report` cannot be read |
| `output_paths_overlap`, `out_dir_not_ignored`, `report_path_not_ignored`, `output_not_writable` | An output cannot be written, or git would see it |
| `tracked_files_changed`, `settings_not_tracked`, `probe_settings_invalid`, `unknown_condition`, `trim_rule_drifted`, `parity_tolerances_invalid` | The code or the settings are not the committed ones |
| `no_bundles`, `missing_bundles`, `duplicate_bundle`, `bundle_not_found`, `bundle_not_pinned`, `bundle_hash_mismatch`, `bundle_invalid`, `bundle_pins_invalid`, `unsupported_model_family`, `mel_mismatch`, `bundle_load_failed` | A bundle is missing, is not a pinned CNN, or does not load |
| `no_select_metrics`, `recorded_metrics_invalid`, `select_counts_mismatch`, `bundle_provenance_mismatch`, `reservation_mismatch` | A bundle's record does not fit the development reservation |
| `catalog_not_found`, `catalog_unreadable`, `rows_invalid`, `row_not_select`, `pool_rows_invalid`, `subset_invalid` | The manifest rows are not what E0 reads |
| `private_content_in_report` | Text the report holds matches the private-content scan, or the host name is only digits |

| After scoring has started | Cause |
| --- | --- |
| `audio_checksum_mismatch`, `audio_unreadable` | A file changed, is gone or does not decode (`--check` finds a changed or missing file, not one that does not decode) |
| `nonfinite_score`, `parity_failed` | A model's score is not a number, or the recorded metrics are not reproduced |
| `subset_invalid`, `pool_rows_invalid` | No donor can be drawn, or a room-tone pool cannot be built |
| `code_changed_during_run` | The tree changed while scoring; the scores are saved |

| `--stage report` only | Cause |
| --- | --- |
| `store_incomplete`, `store_version`, `store_mismatch` | The store is unfinished, changed, or its files disagree |
| `settings_changed`, `report_exists` | The settings are not the run's, or a report would be replaced without a reason |

### What `check-treatment` refuses

Each prints a JSON `reason`. All but the last row are checked before any audio is read. One
run counts: the records of every attempt are kept in
`$XDG_STATE_HOME/voice-detector/check-treatment/design-6.1/` (`~/.local/state/…` when
`XDG_STATE_HOME` is unset or not absolute), so a new `--report` path does not start a new
history. The inputs every attempt must match are both silence settings,
`configs/robustness_spec.yaml`, `configs/cnn_study.yaml`, the reservation, the manifest hash
the reservation records and a hash of the manifest rows read (`catalog_rows`). The catalog
file's own hash is recorded but not compared. Without `--rerun-reason`, a counted run is
shown again, not scored again.

| Reason | Cause |
| --- | --- |
| `invalid_max_clips`, `output_not_ignored`, `output_not_writable`, `output_overlaps_input`, `report_exists` | `--max-clips` is below 2, or the report path is one git would see, cannot be written, lies in an input or the records folder, or holds a file this command did not write |
| `tracked_files_changed`, `settings_not_tracked`, `check_settings_invalid` | The code or the settings are not the committed ones, or the edge policy's window is not the CNN's |
| `catalog_not_found`, `catalog_unreadable`, `reservation_mismatch`, `row_not_select`, `rows_invalid`, `pool_rows_invalid` | The reservation record, the manifest or its rows are not the frozen ones that 6.1 reads |
| `check_already_running` | Another attempt holds the records folder |
| `check_record_unreadable`, `check_record_old_settings`, `check_record_old_folder` | An attempt record cannot be read, holds other input hashes than this code compares, or sits in a folder of the earlier per-manifest layout. Keep the file and ask the owner |
| `check_reason_required` | An earlier attempt stopped early, or an earlier treatment version holds a counted run: say why with `--rerun-reason` |
| `check_settings_changed` | An input differs from the earlier attempts'. After a counted run only the code may change |
| `check_already_counted` | A rerun after a counted run, at a commit a counted run already used. It needs a commit that fixes the code, and both results are posted on #84 |
| `private_content_in_report` | The host name, `--rerun-reason`, an earlier record or the finished result holds a path, a host name or a clip or speaker ID. On the finished result, the run does not count |

### What `build-df-manifest` refuses

Each prints a JSON `reason` with its evidence and leaves no output. Everything except
`audio_unreadable`, `self_check_failed` and a late `output_exists` is checked before any
audio is decoded. [`data.md`](data.md) describes the manifest and its sources.

| Reason | Cause |
| --- | --- |
| `missing_arguments`, `arguments_not_used` | The arguments do not fit the mode |
| `out_dir_not_ignored`, `output_exists`, `out_dir_unusable` | Git would see the output, the folder is not empty, or it cannot be created or checked (no permission, a file in its path, no `git`) |
| `settings_invalid` | `configs/df/manifest.yaml` cannot be read or holds a wrong value |
| `input_not_found`, `input_unreadable`, `input_not_text`, `input_hash_mismatch` | A text file is missing, cannot be read, is not text (an archive, for example), or is not the released one |
| `metadata_layout`, `duplicate_trial`, `unknown_value`, `attack_label_conflict`, `speaker_missing`, `source_map_layout`, `duplicate_map_entry`, `counts_mismatch`, `recording_in_two_sources` | The keys or file maps do not read as the release should |
| `reservation_record_not_found`, `reservation_invalid` | The frozen reservation record is missing, unreadable or damaged |
| `la_catalog_not_found`, `la_catalog_invalid`, `la_manifest_hash_mismatch` | The LA manifest is missing, unreadable or damaged, or is not the one whose development roles were frozen |
| `la_development_empty`, `la_rows_incomplete`, `la_rows_invalid`, `la_speakers_unknown`, `la_speaker_not_in_evaluation`, `speaker_overlap`, `clip_id_overlap` | The LA rows cannot be used, or share speakers or clips with DF where they must not |
| `audio_dir_not_found`, `audio_dir_unreadable`, `audio_found_twice`, `audio_missing` | An audio folder is missing or cannot be read, or the folders do not hold each trial exactly once |
| `audio_unreadable` | Files do not decode or are not 16 kHz mono; every one is listed |
| `self_check_failed` | The written manifest differs from what was meant |

A file system error after decoding has started, such as a lost or full disk, is not a
refusal and ends the command with a traceback.

### What the evaluation commands refuse

A freeze record pins the model bundles, the manifest (identity fields, checksums, attack, speaker, source recording and duration), the settings files beside the evaluation protocol, the audio and preprocessing settings, and the development reservation record. Each prediction store pins the commit, the library versions and whether tracked files were clean. Each refusal below prints a JSON `reason` and exits with 1. `eval-freeze` then writes nothing, and no refusal changes the record, except that `no_usable_interval` leaves it `SCORED`. A refusal raised while scoring keeps what was already saved; the others write no store or report.

| Command | Reason | Cause |
| --- | --- | --- |
| `eval-freeze` | `settings_not_pinned` | `--evaluation-config` is not an `evaluation_protocol.yaml` with a `robustness_spec.yaml` beside it |
| `eval-freeze` | `reservation_record_not_found`, `reservation_invalid`, `reservation_mismatch` | The record is missing or fails its checks, or the catalog's development roles differ from it |
| `eval-freeze` | `bundle_provenance_mismatch` | A bundle's run record shows other splits, another training manifest or reservation, or other development class counts |
| `eval-freeze` | `bundle_without_provenance` | A CNN run record names neither a manifest nor a reservation (the four bundles published with `v0.1.0`), and `--expect-candidates` does not list the bundle's hash |
| `eval-freeze` | `expected_record_invalid`, `candidates_mismatch` | The `--expect-candidates` record cannot be read, or the candidates differ from its candidates in any declared field |
| `eval-freeze` | `tag_values_undeclared` | `clip_tags.values` does not list exactly the sources, codecs and vocoders that occur |
| `eval-freeze`, `eval-score` | `conditions_invalid`, `robustness_spec_invalid`, `dev_parity_invalid` | The settings could not be scored: `conditions` is not a list of distinct names with `clean`, `robustness_spec.yaml` does not define one of them, or `dev_parity` is missing or malformed |
| `eval-score`, `eval-report` | `record_predates_checks` | Evaluation scoring, or a locked report, under a record made before these checks |
| `eval-score` | `evaluation_already_run`, `evaluation_run_interrupted`, `evaluation_run_failed` | The ledger holds a run on at least one of these clips. An interrupted run continues with `--resume` and its store (the message names it); anything else needs `--second-run-reason` |
| `eval-score` | `evaluation_store_exists`, `evaluation_store_lost`, `evaluation_run_mismatch`, `second_run_reason_invalid` | A new run onto an existing store; a resume of a run whose saved scores the store lacks, or under another record; a reason that is blank, names IDs, paths or a host, or comes with `--resume` |
| `eval-score`, `eval-report` | `evaluation_run_superseded`, `evaluation_run_not_found` | Another run on the same clips made progress and closed this one; or the ledger holds no run for this store |
| `eval-score` | `store_unwritable`, `store_unreadable` | The evaluation store cannot be written, in which case no run is claimed; or `--resume` found a file that is not a readable store |
| `eval-score`, `eval-report` | `ledger_dir_invalid` | `VOICE_DETECTOR_LEDGER_DIR` is not an absolute path |
| `eval-score`, `eval-report` | `evaluation_running`, `ledger_unreadable` | Another evaluation command holds the ledger; or the ledger file is damaged or of another version |
| `eval-report` | `evaluation_run_incomplete`, `evaluation_already_reported`, `report_started_elsewhere`, `report_hash_mismatch`, `ledger_behind_record` | Scoring did not finish; the run has its final report; a cut-off report is finished only in its own `--out-dir`; the recorded report file changed; or the ledger is an older copy than the record |
| `eval-score` | `analysis_fields_mismatch`, `preprocessing_settings_mismatch`, `config_hash_mismatch`, `bundle_hash_mismatch` | Something differs from what was frozen |
| `eval-score` | `audio_checksum_mismatch` | A file differs from its manifest checksum; earlier conditions stay, and `--resume` continues with the right file |
| `eval-score` | `tracked_files_changed`, `provenance_mismatch` | Evaluation scoring from changed files, or with another commit or library version than the development store |
| `eval-score` | `code_changed_during_run` | The code or a library changed while scoring; that condition is not saved |
| `eval-report` | `bootstrap_required`, `bootstrap_invalid` | A locked report without `--bootstrap`, or with settings that give no interval |
| `eval-report` | `no_usable_interval` | No finite interval for the primary slice in every result or, for a record without one, for any evaluation slice. The report is written, and the record stays `SCORED` |
| `eval-report` | `tag_inputs_required` | A tag-slice record without both `--manifest-dir` and `--evaluation-config` |
| `eval-report` | `catalog_not_found`, `manifest_hash_mismatch`, `analysis_fields_mismatch`, `settings_not_pinned`, `config_missing`, `config_hash_mismatch` | A manifest or settings file given to the report is missing or is not the frozen one |
| `eval-report` | `report_exists`, `report_unreadable` | `--out-dir` holds a report of another freeze record, this record's final report, or a file that cannot be read as a report. If the record says `FROZEN` beside its final report, restore the `REPORTED` copy of the record; do not report it again elsewhere |
| `eval-report` | `out_dir_unwritable` | The report cannot be written in `--out-dir` |
| `eval-report` | `store_clips_mismatch` | On a tag-slice record, the evaluation store does not hold every evaluation clip, with its manifest label, for every candidate and condition |
| all three | `clip_tags_unused` | The catalog holds a `clip_tags` table and the record or the settings have no tag slices, which would ignore it. `eval-report` sees this only with `--manifest-dir` |
| all three | `tags_not_found` | The catalog has no `clip_tags` table, or it cannot be read |
| all three | `clip_tags_mismatch`, `clip_tags_incomplete` | The tags are not the frozen ones, or do not cover exactly the evaluation clips |
| all three | `clip_tags_disagree` | A tag differs from the manifest on speaker, attack or source recording or, at report time, from the prediction store on speaker or attack |
| all three | `slice_value_unmatched`, `slice_one_class` | A slice filter names a value that selects no clip, or a slice lacks bona fide or spoof clips |
| all three | `primary_slice_degenerate` | Some bootstrap draws of the primary slice would hold one class only, or only some of its clips link to a source recording |
| all three | `wiring_check_invalid` | The `wiring_check` block of the settings is wrong, or its slice shares a clip with the primary slice |
| `eval-score` | `wiring_check_failed` | An EER is out of tolerance. The first condition's scores and the run record stay, later conditions are not scored |
| `eval-report` | `wiring_check_not_passed` | The settings declare a wiring check and the store has no mark that it passed |
| all three | `record_invalid` | The freeze record has an unknown field, a partial or malformed pin, or a version this command cannot handle |
| `eval-report` | `provenance_mismatch`, `tracked_files_changed` | The two stores disagree, or the report would run from changed files. The report may come from a later, reviewed commit, which it names |

So no commit or pull may happen between development and evaluation scoring, and no tracked file may be edited while a run is going: the condition being scored would be discarded. Score from a worktree of its own. If a refusal leaves a development store with no predictions, delete it before running again; continue an evaluation run with `--resume`. A run made entirely with older code is not stopped by these checks.

#### Records with tag slices

An `evaluation-v2` record selects clips by tags, so all three commands check the tags and the slices before they use it. It needs:

- a `clip_tags` table in `manifest.sqlite` with one row for every evaluation clip and no other. `source_recording` equals the manifest's `source_id`, and a missing value is NULL, never `-` or an empty string;
- settings in a file named `evaluation_protocol.yaml`, with `version: evaluation-v2`, `clip_tags` (`sha256` and every allowed `values`), `primary_slice`, `tag_slices` and, if wanted, `wiring_check`;
- `--manifest-dir` and `--evaluation-config` on `eval-report`, which are optional for older records and checked against the record when given.

`eval-freeze`, also with `--dry-run`, prints under `preflight` the wiring check and the counts of every slice: clips per class, speakers, source recordings and the bootstrap draws that hold one class only. Compare them before committing the record.

Without tag slices none of these checks run, and the default `--evaluation-config` has none. So all three commands refuse a catalog that holds tags to any other record.

A wiring check names a slice whose recordings were evaluated before, and the EER then measured. That slice shares no clip with the primary slice, because the check shows its EER before the locked report does. After the first condition of evaluation scoring, the EER of that slice is computed for every candidate, and a difference above the tolerance stops the run:

```yaml
wiring_check:
  slice_id: <one of the tag slices>
  condition: clean                 # the first condition of the spec
  max_abs_eer_difference: 0.05     # fractions; write 0.01, not 1e-2
  reference_eer: {<candidate_id>: 0.1}   # every candidate, no other
```

Scores are deterministic, so a failed check ends the run: `--resume` is refused. A further run needs the owner's approval, a new record and `--second-run-reason`. The commands enforce only the reason: they would score the same record again.

These checks show that the tags are the frozen ones and fit the manifest. They cannot show that a tag is true.

### The evaluation ledger

A freeze record is a tracked file, so `git checkout` can return it to `FROZEN`. Every evaluation-partition run is therefore also recorded in a ledger outside the repository and the artifacts folder: `evaluation_ledger.db` in `VOICE_DETECTOR_LEDGER_DIR`, else `~/.local/state/voice-detector/` (or under `XDG_STATE_HOME`). Rows are only added.

- A test set is the audio of the evaluation rows, by checksum. A run that shares a clip with an earlier one is a repeat. The published 2019 LA evaluation is built in, so reproducing it needs `--second-run-reason` even on an empty ledger.
- The built-in evaluation is recognised by 1,024 of its 71,237 clips, so a small part of it can be missed: about 1 in 4 random subsets of 100 clips, and 5 of its 67 single-speaker subsets. Recorded runs are compared clip by clip.
- A run that saved no score yet continues with `--resume` into a new store path. After the first saved condition it needs its own store.
- Once one run saves scores or starts its report, every other unreported run on those clips that was already claimed is closed. So two results cannot be compared before one is chosen.
- Each run gets one final report. It names the run, its reason, the scoring commit and the other runs. The run ID and claim time are part of it, so two identical evaluations have the same prediction hash and different report hashes.
- A locked report runs against the ledger that scored the store.

Copy the ledger with both prediction stores, the run records and the freeze record to the owner's archive **after scoring and again after the report**, when no evaluation command is running, and compare SHA-256. Restore it only where no ledger exists.

This stops accidental repeats by one user on one host. It does not cover another host, user or ledger folder, a deleted or restored ledger, older code, direct calls to `score_partition`, or re-encoded audio. Across hosts the archive is the control.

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

### E1 and E2 study runs ([#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84))

**No study run has been made.** The `version` of `--study-config` picks the recipe: `cnn-study-v1` (or none) is the Phase 1 run above, unchanged; `cnn-study-v2` ([`configs/silence/cnn_study_e1e2.yaml`](../configs/silence/cnn_study_e1e2.yaml)) is one run of one arm, one family (`--augmented` or not) and one declared seed.

| Step | Control arm (E1) | Treated arm (E2) |
| --- | --- | --- |
| Training window | the Phase 1 `crop-v2` crop of the clip | made by the treatment `edge-policy-v1`; a clip with a short core gets the `crop-v2` window, counted |
| Augmentation (augmented family) | on the clip, before the crop | on the finished window, after the treatment |
| Normalisation statistics | first 4 s of 2,000 training clips | the treated windows (epoch 0) of the same 2,000 clips |
| Room-tone pool | none | train bona fide only; must be the pool `check-treatment` checked |

Each epoch scores `select` twice: as it is, and as E0's `shuffle-test` on E0's subset with its own donor seed. Both EERs, the time of each pass and a digest of the weights go into the record, and the weights of every epoch are saved. Two checkpoints are kept:

- **natural-best**, the epoch the Phase 1 rule keeps (lowest EER, frozen after 5 epochs without a new best);
- **shuffle-best**, the epoch with the lowest shuffle-test EER.

The run stops when neither EER has improved for 5 epochs, or at 20 epochs (clean) or 10 (augmented).

**Before training** the run is refused, with no folder left behind, if: the study file is wrong (`study_invalid`); the seed is not declared (`seed_not_declared`) or the arm is unknown (`arm_invalid`); tracked files changed or a settings file is untracked (`tracked_files_changed`, `settings_not_tracked`); `--edge-policy` is not the study's own file (treated) or is given at all (control), or the edge policy's window is not the CNN's (`edge_policy_invalid`); `--check-report` is not a passed, complete `check-treatment` report of this treatment version and this commit, from a tree that stayed clean while it scored, whose recorded hashes of `check_treatment.yaml`, `edge_policy.yaml`, `configs/robustness_spec.yaml`, `configs/cnn_study.yaml`, the reservation and the manifest rows (`catalog_rows`, recomputed from the same rows this run reads) all equal this run's (`check_report_invalid`); the shuffle subset is not E0's (`subset_mismatch`); or, augmented, the codec fails or shortens a 4 s window by more than 320 samples (`codec_unusable`). An `--out-dir` that holds files or cannot be created is refused too (`run_folder_taken`, `run_folder_unwritable`). The treated arm builds the room-tone pool after the folder is claimed: if a bona fide file fails its checksum (`pool_rows_invalid`), or the pool is not the checked one (`pool_mismatch`), the run stops before the statistics and leaves `run_started.json`, so it counts as a failed run.

**Run folder** (`--out-dir`, new for every run):

```
run_started.json       commit, study hash, arm, family, seed, time; written first
epochs/epoch_NN.pt     the weights after each epoch
cnn_norm_stats.pt
result/                appears complete or not at all
  cnn_{arm}_{family}_{seed}_natural_best/    a bundle: checkpoint, statistics, run record
  cnn_{arm}_{family}_{seed}_shuffle_best/
  study_run.json       every epoch, both choices, both bundle hashes
```

A folder with `run_started.json` and no `result/` is a failed run: keep it, and count it against the run limit. A run does not resume.

**What the comparison (WP3c) reads.** Each bundle's run record keeps `schema_version: cnn-study-v1`, has its own threshold and `dev_select_metrics`, and adds `study`, `arm`, `family`, `edge_policy` (with the pool's digest), `check_report_sha256`, `robustness_spec_sha256`, `checkpoint_role`, `selection` (both epochs, the stop reason, and the shuffle subset and donor digests), `short_core_skips` and `window_length_fixes`. A Phase 1 run holds these keys as null. A pin in `configs/silence/bundle_pins.yaml` for one of these bundles has `bundle_hash` (from `result/study_run.json` only), `stage` (`e1` for control, `e2` for treated), `arm`, `family`, `seed` and `checkpoint` (`natural_best` or `shuffle_best`), under the bundle's folder name. `probe-dev` refuses a bundle whose record says anything else. No such pin exists yet. The API loads a bundle that sits directly under its artifacts root, so serve one from `result/` or from a copy under the same name.

**The comparison (`compare-silence`, WP3c).** A `silence-probes-v3` run of `probe-dev` needs `--compare-settings configs/silence/compare_e1e2.yaml` and records its SHA-256, so the stop rules are fixed when E1 is first scored; it refuses the file while the Phase 1 trim rises in it are still null. Its `run.json` also records each bundle's `stage`, `arm` and `checkpoint_role` (from the pin, which the run record must match) and `edit_sha256`: per condition, one hash over the exact audio each subset clip was scored on, or its skip reason. E0's run.json keeps its keys. The fingerprint covers the audio the models were given, not the feature or scoring code: two stores from different commits pair if their audio matches, and only each store's own check of the recorded `select` metrics stands between them and a change in that code. `compare-silence --stage 1` reads one or more E1 stores; `--stage 2` and `--stage 3` read E1 and E2 stores, which may come from different commits. Before any statistic it refuses a smoke store, a store scored under other compare settings, and stores that differ in clips, facts, edits, donors (drawn again from `facts.csv` and held to the recorded hashes), room tone, seeds or the settings hashes of the probe, edge policy, evaluation protocol, robustness spec, study, reservation, manifest and compare files (`stores_not_paired`, naming the field); the pins and catalog hashes are reported, not compared, because E2's pins are added after E1 is probed. It also refuses a model without its role (`store_without_roles`), a missing or repeated role (`wrong_stage_models`), an uncommitted settings file, and a report path git would see or a file there that it did not write. Every rule reads `pass`, `fail` or `not_readable`; one value that cannot be computed gives the outcome `no_reading`, which names no next step. The seam guard's "not testable" is its own state and does not block. The report names the matching rows of the stage tables by fixed keys (all of them, so a costly result that also fails shows both) and holds no clip, speaker, path or host name.

**What these runs cannot show.** E2 against E1 compares the whole recipe (edge treatment, the source of the statistics and the order of augmentation), not the edges alone. In the augmented treated arm the noise level is set against the whole window, filler included, and `check-treatment` did not check augmented windows. Checkpoints are chosen and judged on `select`, which is optimistic for both arms. The raw shuffle-test EER includes the cost of the splice: it picks epochs within a run and is not compared across arms.

Streamlit: `uv run streamlit run src/voice_detector/ui.py`, where `src/voice_detector/.streamlit/config.toml` applies (127.0.0.1, 20 MiB uploads). Helper scripts in `scripts/`: `docker_smoke.sh` (with `container_checks.py`, the checks it runs inside the containers), `latency_benchmark.py`, `container_parity.py`, `archive_artifacts.sh`, `preflight.sh`, `setup_linux-vm.sh`, `df_rehearsal.py` (the DF rehearsals, [`reproduction.md`](reproduction.md) section 13), and the presentation helpers `generate_demo_clips.py`, `demo_backup.py`, `demo_setup.sh`.
