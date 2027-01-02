# Changelog

Notable project and repository changes are recorded here. This file is not the source
of truth for task completion (`TODO-Plan.md`), evaluation results or model behavior;
see [`docs/README.md`](docs/README.md) for the authoritative record for each topic.

## Unreleased

Audio-path drift guards ([#137](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/137)):
two settings could silently make training, evaluation, serving and the UI treat audio
differently. `audio.mono` is now refused unless it is `true`, in `load_config`, which every
path shares, and in `PreprocessingConfig.from_mapping`; the CLI and `serve` report it as a
`config_invalid` refusal rather than a traceback, before a bundle is loaded or audio is read.
`load_waveform(source, AudioConfig(mono=False))` is unchanged as a library call. `GET /model`
becomes `model-info-v2` and publishes the deployed bundle's full log-Mel settings as `mel`
(`null` for a family with no Mel front end), and the Streamlit page draws its spectrogram with
those settings instead of `MelSpec`'s defaults, or draws none and says so. A bundle whose
published Mel settings cannot describe a spectrogram is refused at startup
(`model_description_invalid`), and `/ready` no longer builds the whole `/model` payload. No
score, threshold, preprocessing fingerprint, frozen record or `/predict` response changes, and
the `/ready` body is byte-identical.

Logistic-regression scoring ([#164](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/164)):
`eval-score` now averages window margins in float64, as training does. Stored
predictions and published results are unchanged. New LR scores can differ from
earlier stores by about 1e-7, which can move a clip exactly on the decision threshold.

Continuous integration ([#210](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/210),
[#16](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/16)): CI installs
ffmpeg with libopus, so the Opus codec tests run instead of skipping. Pushes now run CI only
on `main` and `v*` tags; a branch without a pull request gets CI with
`gh workflow run ci.yml --ref <branch>` or a draft pull request. Each run publishes a
"Test Results" check and pull request comment, and keeps the JUnit XML and an HTML copy as
the `pytest-test-reports` artifact for 14 days (`docs/repository-guide.md`).

Silence-robust training, work package 3c ([#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84)):
the new `compare-silence` command reads `probe-dev` stores of E1 and E2 and writes one
aggregate report with each stage's reading (design 6.2 to 6.5 as revision 2 reads them) and
the matching row of the stage tables. Its rules are in `configs/silence/compare_e1e2.yaml`,
whose Phase 1 trim rises were declared on 1 Jan 2027 from the E0 report: the mean raw
false-alarm rise of each family, halves 18 to 25 points (clean) and 13 to 21 (augmented).
`probe-dev` runs of `silence-probes-v3`
now need `--compare-settings` and record its hash, each bundle's stage, arm and checkpoint
role, and a fingerprint of the edited audio per condition; E0's store and report are
unchanged. Nothing has been probed or compared on real stores.

Silence-robust training, work package 4 ([#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84)):
`train-cnn` can run the control arm (E1) and the treated arm (E2), declared in
`configs/silence/cnn_study_e1e2.yaml`. A run keeps a natural-best and a shuffle-best bundle,
saves every epoch's weights and needs a passed `check-treatment` report. Bundle pins accept
the stages `e1` and `e2`. A Phase 1 run trains the same weights as before; its record gains
the new keys as null, and each epoch gains a weights digest and timings. Before training,
the check report's hashes of `configs/robustness_spec.yaml`, `configs/cnn_study.yaml` and the
manifest rows must equal the run's too. Nothing has been trained or scored on real audio.

Phase 2, ASVspoof 2021 DF transfer test: `scripts/df_rehearsal.py` runs the three rehearsals
that step 5 of the host runbook ([`docs/reproduction.md`](docs/reproduction.md) section 13)
needs before the freeze, each in its own folder and ledger, with a memory pass rule fixed
before the first run. Nothing they write is a result. They have not been run on the host.

Silence-robust training, work package 3b ([#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84)):
the training treatment (`edge-policy-v1`), the new `check-treatment` command, which computes
the design 6.1 manipulation check and counts one run, and the `treated` and `treated-no-fill`
probe conditions (`silence-probes-v3`, not for Phase 1 bundles). No training or scoring
changes, and nothing has run on real audio. `configs/silence/probes.yaml` is unchanged.
Before its one counted run, the `check-treatment` guard was tightened. Every attempt is now
kept in one records folder, whatever the manifest, and folders of the earlier per-manifest
layout are refused. A restart after an early stop must match every recorded input: both
silence settings, `configs/robustness_spec.yaml`, `configs/cnn_study.yaml`, the reservation,
the manifest, and a hash of the rows that are read. After a counted run, only the code may
change: a rerun needs `--rerun-reason`, a new commit and the counted run's inputs. The
catalog file's own hash is still recorded but not compared, because rebuilding an identical
catalog changes it. A record holding other input hashes is refused, not matched. A new
treatment version needs `--rerun-reason` while an earlier version holds a counted run.

Phase 2: the protocol and settings of the ASVspoof 2021 DF transfer test are declared
([`docs/df-transfer-protocol.md`](docs/df-transfer-protocol.md), `configs/phase2/`), with the
host runbook in [`docs/reproduction.md`](docs/reproduction.md) section 13. No DF audio has been
downloaded and nothing has been scored. No Phase 1 record, setting or model changed.

Evaluation lifecycle ([#163](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/163),
[#172](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/172)). Every
evaluation-partition run is now recorded in a local ledger outside the repository.
Scoring audio that was evaluated before needs `--second-run-reason`, each run gets one
final report, and records without pinned fields (`v0.1.0`) take no new locked report.
`eval-freeze` refuses settings that `eval-score` would refuse. No published record,
bundle, store or result changed.

The ASVspoof 2021 DF transfer manifest builder and its `build-df-manifest` command
([#185](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/185),
[#186](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/186)). Step 3 of
the owner-approved DF transfer plan: combines the 2019 LA development rows with the DF
`eval` trials into one manifest, with `--metadata-only` able to check the real keys and
file maps before any audio is downloaded. The LA manifest and its hash are unchanged; no
DF audio has been downloaded, and no DF manifest has been built, yet.

`eval-supplement` now resamples only the speakers with a clip in each slice, as the locked
report does, and gives no interval to a slice with fewer than two
([#182](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/182)). It was never run
on evaluation data.

`probe-dev` now refuses, before any decode, a bundle whose recorded development metrics were
taken at a threshold other than the bundle's own ([#183](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/183)).
It also refuses, before scoring, a host whose name equals a settings name, a model family or
one of three run-history words (`outcome`, `max_clips`, `written`) that a report can hold.
Such a host could be refused only after scoring, when the report was written. Scores,
statistics and file formats are unchanged.

`ffmpeg` no longer inherits the terminal. A codec-augmented training run, or a scoring run
with a codec condition, could be stopped at its first codec call when started in the
background of a terminal, with no message
([#177](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/177)). The
transforms and their output are unchanged.

Fixes from the serving code review
([#89](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/89)). The model,
threshold, preprocessing and scores are unchanged.

Also a fix to the container smoke script
([#148](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/148)): its
read-only and retention checks could not fail. The image and the service are unchanged.

Also fixes to CNN training
([#141](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/141),
[#142](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/142)). Nothing
was retrained, and no published bundle, hash or result changed.

Also a data exploration of the dataset
([#6](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/6)). It is
descriptive and changes no model, threshold or result.

Also checks that close gaps in the evaluation freeze, and checks that run before the
one-way steps of an evaluation on tag slices. No model, threshold, frozen record or
published result changed.

Also a fix to the Linux host setup script
([#149](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/149)): it reported
success without the dataset. It now reads `VOICE_DETECTOR_LA_ROOT`, creates no links and
stops when the dataset, `ffmpeg` or its `libopus` encoder is missing.

The same script now also installs `tmux`, `curl` and `unzip`, falls back to Fedora's
`ffmpeg-free`, and installs `uv` 0.13.0 when it is missing. With
`VOICE_DETECTOR_DOWNLOAD_LA=1` it downloads the official `LA.zip` (7.6 GB, kept beside the
dataset folder), resumes a partial download, does not fetch a complete one again, and
unpacks it only if its SHA-256 matches [`docs/data.md`](docs/data.md). It refuses a target
that git would not ignore or that is not empty, and skips the download once the dataset is
in place.

Also a fix to the training crop of `train-cnn`
([#162](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/162)) and new run-record fields
([#153](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/153)). They apply to new runs only.
Nothing was retrained, and no published bundle, hash, threshold or result changed.

Also `probe-dev`, the development-only probe of how much the Phase 1 CNNs rely on edge
silence (E0, [#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84)).
It ran once on real data, on commit `6ec52b3`; the result is
[recorded on #84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84#issuecomment-8218983584).
No model, threshold, frozen record or published result changed.

### Changed behaviour

- The evaluation commands now refuse changed audio, manifest fields, settings, code or
  library versions, bundles that do not match the development reservation, and a locked
  report without intervals; [`docs/pipeline.md`](docs/pipeline.md) lists the refusals.
  New freeze records pin three more values. Records made before load unchanged, but
  `eval-score` no longer scores the evaluation partition under them, and `eval-freeze`
  refuses CNN bundles whose run records name no training data, unless
  `--expect-candidates` names a freeze record that holds them.
- A catalog that holds clip tags is refused to settings and records without tag slices,
  which would ignore them. Settings without tag slices are also refused a `wiring_check`
  block.
- `eval-report` refuses to replace another record's report or a record's final report,
  and accepts `--manifest-dir` and `--evaluation-config`. A record that names a primary
  slice is final only with that slice's interval in every result. A bootstrap error now
  stops the report instead of leaving the interval empty.

- `train-cnn` refuses, before training: an output folder that holds files, is a mount
  point or cannot be written beside (there is no `--force`), and a catalog that differs
  from the frozen reservation record.
- CNN run records now hold the manifest hash, the reservation record's hash, dependency
  versions, CPU, thread count and whether tracked files were clean.
- `train-cnn` cuts a clip longer than 4 s at a new place in every epoch, derived from the
  run seed, the clip ID and the epoch (`crop-v2`, `src/voice_detector/crop_policy.py`).
  Before, the place depended only on the seed and the clip's position in the list, so it
  never changed between epochs, and run seeds that differ by one shared a shifted stream.
  The published models were trained with that old crop (`crop-v1`), so a model trained now
  is not a retraining of one of them. Run records gain `crop_policy`. Augmented runs also
  record `augmentation.global_seed`, where it came from, and `augmentation.codec_tool`
  (ffmpeg and libavcodec versions, the encoder and a hash of a fixed encode and decode).
  Records made before have none of these keys. A clean run still needs no ffmpeg. An
  augmented run that can use the codec now stops before training if ffmpeg or its libopus
  encoder is missing.

- Uploads in no recognised audio format now get 415 `unsupported_format` instead of 400
  `undecodable_audio`, as AIFF, OGG and MP3 already did, and an empty upload gets 422
  `empty_audio`. The container is identified from its first bytes before the audio
  library opens them. A WAV or FLAC that cannot be read still gets 400.
- A WAV with an ID3 tag in front is refused with a 415 that says so; the audio library
  read such files but lost samples at the end.
- WAVs holding MP3, ADPCM, GSM, mu-law or A-law audio are refused with 415; only PCM and
  float WAV, and FLAC, are scored. `/model` lists the accepted encodings.
- WAVs with the extensible header (ffmpeg writes it for 24-bit or 96 kHz audio) are
  accepted as WAV. A FLAC that does not declare its length (written to a pipe) gets a
  422 that says so.
- The response `notice` now says that noisy, compressed or phone audio raises false
  alarms.
- The container runs `python -m voice_detector.serving`, which imports no training or
  evaluation code.

### Fixed

- `voice-detector serve` imported the development reservation code, which serving must
  not load; `voice_detector.cli` now imports it only in the commands that use it
  ([#147](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/147)).
- `voice-detector smoke` skipped its import check, because a second function of the same
  name replaced it, so it reported `ok` with a package missing. It again imports and
  lists all nine required packages, and refuses with `required_import_failed` (exit 1)
  when one cannot be loaded. Run records keep their dependency versions unchanged
  ([#152](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/152)).
- A float WAV with NaN or inf samples got 422 `unscorable_audio` at 16 kHz but 400
  "could not be read" at any other rate. It now gets 422 at every accepted rate, as do
  float values that the shared decoder turns into inf. Valid audio decodes exactly as
  before ([#146](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/146)).
- A full upload spool (`/tmp`) answered 500 `internal_error`; it now answers 503
  `server_busy` and closes the connection. The API container's `/tmp` tmpfs grows from
  256 MiB to 384 MiB, enough for `limit_concurrency` uploads of the maximum size at once,
  and a test checks that the limits fit
  ([#144](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/144)).
- Connections that never sent a request could hold uvicorn's 16 connection slots until
  they closed, so `/health` answered 503. The API now closes a connection that, while no
  request is being handled, sends nothing for 5 s, or has not completed its request
  headers 5 s after their first byte (at most about 10 s in all)
  ([#143](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/143)).
- The upload size cap and deadline applied only to the exact path `/predict`; the
  router also accepted `/predict%0A`. They now apply to every request.
- A rejected or failed upload stayed in memory after the response until garbage
  collection; it is now released with the response.
- The Streamlit UI kept a scored clip in memory until Streamlit dropped the browser
  session, which can be long after the tab closed; it now removes the clip from
  Streamlit's upload store and widget state before scoring it, and shows the result,
  with the clip's name, next to a new, empty uploader. Its upload limit is 20 MiB,
  matching the API.
- The Streamlit UI ignores proxy environment variables, so a clip is never sent to a
  proxy, and an error message no longer vanishes on a second click.
- `uv run streamlit run src/voice_detector/ui.py` listened on every interface; the new
  `src/voice_detector/.streamlit/config.toml` binds it to 127.0.0.1.
- A set but empty `${VAR:-default}` variable now takes the default, as in a shell, so an
  empty `VOICE_DETECTOR_API_HOST` no longer binds every interface. Empty host values
  are rejected.
- A client that hangs up while queued is no longer scored. Responses sent before an
  upload has fully arrived close the connection.
- An unusable multipart charset gives a typed 400, and any unmapped error a typed 500,
  instead of a plain-text 500.
- uvicorn WebSocket handling (which logged client addresses and queries) is off, and
  python-multipart log messages are silenced.
- `.dockerignore` patterns now match at any depth, and also exclude `demo_clips/` and
  MP3, M4A, OGG and Opus files.
- Documentation now says what the code does about temporary files and retained
  uploads.
- A failed save could leave a CNN bundle with new weights beside the old threshold. The
  bundle is now published in one step, and the loader checks the weights and
  normalization file against checksums in the run record. Older bundles load as before.
- `train-cnn` trained on a catalog with missing, extra or altered clips without a
  complaint, and left a development clip from an unknown speaker out of both roles.

### Added

- `voice-detector build-df-manifest`: builds the manifest of the ASVspoof 2021 DF transfer
  test from the 2019 LA development rows and the DF `eval` trials, with clip tags. It
  accepts only the released keys and file maps and the LA manifest whose development roles
  were frozen. `--metadata-only` checks the text files without audio. No DF audio has been
  downloaded and no DF manifest has been built; no published result changed.
- `voice-detector probe-dev` (#84): scores development `select` clips under nine edits of
  their edge silence with the four Phase 1 CNNs, after it reproduces each model's recorded
  `dev_select_metrics`. It writes per-clip scores to a git-ignored folder and an aggregate
  report without clip or speaker IDs. Only development `select` clips are scored:
  evaluation, train and `threshold` rows are filtered out and the rows are checked again
  before decoding. Unpinned or missing Phase 1 bundles, untracked settings or pins files
  and output paths git does not ignore are refused before any audio is decoded.
  `configs/silence/probes.yaml` moves to `silence-probes-v2` (a v1 file is refused), and
  `configs/silence/bundle_pins.yaml` pins the four CNN bundles. `CompactMelCNN` and the CNN
  scorer gain per-column scores; their window scores are unchanged.
  Corrected before its first run on real data: the paired intervals resample only speakers
  with a paired clip (`n_speakers` there counts them); the report's `subset.all_spoof` is
  the policy the draw used, true in a smoke run, and `subset.max_clips_per_group` records
  the smoke cap (`null` otherwise); and before any audio is decoded, a missing or
  malformed value inside `dev_select_metrics` is refused as `recorded_metrics_invalid`
  (a wholly missing, empty or non-mapping block stays `no_select_metrics`).
  Also before the first real run: the report is built only from the run's store, and
  `--stage report` rebuilds it without scoring; `--check` verifies settings, bundles, rows
  and every audio checksum and writes nothing; the subset draw and the output folders are
  checked before any clip is scored. Each attempt records itself in the store folder before
  scoring, and the history of runs comes from those records; a store whose files disagree is
  refused; and input errors are refusals, not tracebacks. The store moves to
  `silence-probe-store-v2` and the
  report to `silence-probe-report-v2`, which adds ROC AUC, confusion matrices, balanced
  accuracy, macro F1, speaker counts per class, intervals on EER, false alarms, detection
  and score shift, paired differences from natural, the fake-minus-real room-tone contrast
  in place of `tone_fake_minus_tone_real_eer`, and `report_history`. Reliance, readings and
  the other contrasts are computed as before. A tree that changes while scoring is recorded in
  `run.json` and noted in the report. [`docs/reproduction.md`](docs/reproduction.md)
  gives the procedure.
- `voice-detector explore-data`: clip measurements, a class comparison and a
  shortcut-only baseline on train and development, with its settings in
  `configs/data_exploration.yaml`. The results are in `reports/data_exploration.md` and
  `reports/data_exclusions.md`: duration and edge silence alone reach an EER of 31.81%
  on the `select` role, where chance is 50%.
- `docs/multi-model-design.md`: design for a multi-model extension (reusable embedding
  layer, pluggable heads, calibrated fusion) with the scope decisions of 24 December 2026.
  Design record only; no code implements it.

### Evaluation tooling

- The report's EER intervals sort the scores once and weight clips by their speaker's
  draw count, instead of repeating the clips for every resample. The values are the same;
  the step is much faster on large test sets.
- Evaluation settings can declare slices on clip tags (dataset, codec, vocoder), for a test
  set that combines datasets. They make an `evaluation-v2` freeze record, whose report adds
  an interval by source recording where every clip has one and leaves blank resamples out of
  the percentiles. `evaluation-v1` records are read and reported as before.
- The evaluation commands accept `evaluation-v2` records. Before they write anything they
  check the clip tags against the record and the manifest, and that every slice selects
  what it names and can be reported. Settings may declare a `wiring_check`: an EER known
  from before, on a slice apart from the primary one, which evaluation scoring has to
  reproduce on its first condition. The report refuses a store that does not hold every
  evaluation clip.
  [`docs/pipeline.md`](docs/pipeline.md) lists the refusals.
- A slice filter key the report does not know is now refused instead of being ignored, as
  are repeated keys in the evaluation settings and a spec that declares no slices.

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
