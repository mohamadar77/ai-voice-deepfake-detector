# Reproduction guide

How to go from a fresh checkout to the Phase 1 results and the demo.

**Verification status (2026-12-16).** Sections 1-5 have been run from a fresh checkout.
Sections 6, 7, 10 and 12 have not been repeated since the original results: CNN
training, the locked evaluation and report, the benchmarks and the archive step. Their
command names, flags and defaults were checked against `voice-detector <command> --help`
on 27 October. The rest of the reproduction is open in
[`../TODO-Plan.md`](../TODO-Plan.md) §10 ([#107](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/107)) and waived for `v0.1.0` (W2).

The owner ran sections 1-5 on 16 December 2026 on Linux VM, in a new clone of
`main` at `1de16b7`. It took about 15 minutes, with the dataset already extracted and in
the file cache, and most packages in the local `uv` cache. No evaluation clip was scored.

| Step | Result against the original |
| --- | --- |
| Install, lint, tests | Clean; 626 passed, 1 skipped (it needs real clips) |
| Protocol counts | Match in all three partitions |
| Manifest | 121,461 clips, identical hash `b172e50c…` |
| Development reservation | Committed record preserved, identical hash `b932b859…` |
| MFCC features | Same clips, windows and cache keys. 63% of the stored values differ, by at most 0.000244 |
| LR baseline on development data | Identical `C`, EER (15.97%), macro F1, balanced accuracy, error counts and all 24,844 clip decisions. ROC AUC differs by 1.1e-7 |
| LR threshold | **Not an exact match:** 1.2973205 against the published 1.2972940, a difference of 2.6e-5 |

The run asked for the published threshold to seven decimals, so it is recorded as failing
that check. The likely cause is rounding on a different processor. The original record does
not name its hardware, so this cannot be proved. The published threshold stands.

## Prerequisites

- Linux x86_64 host (verified hosts: [`environment.md`](environment.md)). macOS
  cannot install the locked CPU `torch` wheel (`uv sync` fails on macOS x86_64), so
  nothing below runs on a Mac except `ruff`, which the CI also runs.
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Git. Docker with Compose v2
  for sections 9 and 11.
- ASVspoof 2019 LA, extracted, with the official CM protocols
  (provenance, licence, archive checksums: [`data.md`](data.md)). Point
  `VOICE_DETECTOR_LA_ROOT` at the extracted `LA` directory; it must also be set for
  every later command that reads audio. The host setup script
  (`scripts/setup_linux-vm.sh`) can download it: with `VOICE_DETECTOR_DOWNLOAD_LA=1`
  and `VOICE_DETECTOR_LA_ROOT=data/raw/LA` (or an empty folder outside the
  repository) it fetches the official `LA.zip` (7.6 GB, kept beside that folder; about
  15.3 GB free needed), and unpacks it only if its SHA-256 matches `data.md`.
- `ffmpeg` with `libopus` on `PATH`. The codec robustness condition and augmented
  CNN training call it (`augmentation.check_ffmpeg`); it sits outside `uv.lock`.
  The original run used ffmpeg 8.1.3 with libopus
  ([`archive/dl120-verification-tracker.md`](archive/dl120-verification-tracker.md)).
- Disk: the Phase 1 budget in [`environment.md`](environment.md) is about 50-60 GB.
- CPU only, no GPU. The long steps are multi-hour. Recorded durations: locked
  scoring 4,926 s and the locked report 2 h 16 min, both with 30 workers on
  Linux VM ([`evaluation-results-g2.md`](evaluation-results-g2.md)). Run
  long steps detached (`tmux`).

What is **not** in Git and so cannot come from a fresh checkout: audio, the manifest,
feature caches, model bundles (weights), prediction stores, and the REPORTED copy of
the freeze record. Section 12 covers the retained archive.

## 1. Environment

```bash
git clone https://github.com/mohamadar77/ai-voice-deepfake-detector.git
cd ai-voice-deepfake-detector
uv sync --frozen --all-groups
uv run voice-detector smoke --config configs/default.yaml
uv run ruff check .
uv run pytest
```

`smoke` and `pytest` need no dataset, network or trained checkpoint. `smoke` imports
every required package and refuses (`required_import_failed`, exit 1) if one is missing
or fails to load.

## 2. Protocol audit and manifest

Optional metadata-only audit of each official protocol (reads no audio); the
counts must match [`data.md`](data.md):

```bash
uv run voice-detector protocol-audit \
    --protocol "$VOICE_DETECTOR_LA_ROOT/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt" \
    --split train
```

Build the per-clip manifest. It reads the audio headers and hashes every file. It took
64 seconds on Linux VM with the files already in memory; a first read from disk
takes longer:

```bash
export VOICE_DETECTOR_LA_ROOT=/path/to/LA
uv run voice-detector build-manifest --la-root "$VOICE_DETECTOR_LA_ROOT"
```

Output: `artifacts/manifest/manifest.csv` and `manifest.sqlite`. The command refuses
a manifest that disagrees with the published ASVspoof 2019 LA counts (121,461
clips) unless `--no-expected-counts` is passed. The role-free manifest hash
recorded in the Phase 1 evidence is `b172e50c…`.

## 3. Development reservation

The speaker-grouped `select` / `threshold` split is committed as
`reports/dev_reservation_frozen.json` (commit `81c3cf7`) and is the authoritative
membership. This step re-derives the split from `configs/dev_reservation.yaml` and
stamps the roles into the manifest.

```bash
uv run voice-detector reserve-development --dry-run
uv run voice-detector reserve-development
git status --short reports/    # must print nothing
```

Because the committed record already freezes exactly this membership against exactly
this manifest, the run is a *restore*: the committed record is kept byte-for-byte
(the output shows `record_preserved: true` and `commit_this: null`) and only the
catalog is re-stamped. The command refuses, and writes nothing, if the derived
membership, the manifest (`manifest_hash_after`) or the reservation rule differs from
the committed record (`record_disagrees`, `record_manifest_mismatch`,
`record_spec_mismatch`). Treat a refusal as evidence about your rebuilt manifest or
your config and investigate it; do not pass `--force`, which rewrites the committed
record. To inspect without touching it, add `--record-out` pointing at a scratch path.

The step changes the manifest hash by design (role-bearing hash `b932b859…`), so it
must run before feature extraction. Defaults: `--reservation-config
configs/dev_reservation.yaml`, `--record-out reports/dev_reservation_frozen.json`.

### Data exploration (optional, added after `v0.1.0`)

No later step needs this. It decodes the train and development clips, then fits and
scores the shortcut-only baseline. Results: [`data.md`](data.md#data-exploration-24-december-2026).

```bash
uv run voice-detector explore-data --stage measure --workers "$(nproc)"
uv run voice-detector explore-data --stage report --rerun-reason "reproduction check"
git diff --stat reports/    # the new run replaced the committed reports
```

The reason is required because the committed report counts as an earlier run. The new
report lists it under "Earlier runs". Do not commit the replaced reports unless you mean
to; `git restore reports/` brings the originals back.

Run both stages on the same commit, or the second refuses with `measurements_are_stale`.
The original run, on commit `0011aaa` with 48 workers, took 22 seconds to measure and 39
seconds to report. Expect a `select` EER of about 31.81%. The per-clip table, the scores and
the figures go to `artifacts/data_exploration/`.

## 4. MFCC features

```bash
uv run voice-detector extract-features
```

The default splits are `train development`; `evaluation` is refused. Output:
`artifacts/features/features_train.npz` and `features_development.npz`.

## 5. Logistic regression baseline

```bash
uv run voice-detector train-lr
```

Defaults: `--protocol configs/pre_tuning_protocol.yaml`, `--frozen-record
reports/dev_reservation_frozen.json`, `--out-dir artifacts/lr_baseline`. It selects
`C` on `dev_select`, sets the threshold on `dev_threshold`, and writes the bundle
and a versioned development report. The bundle directory name (`lr_baseline`) is
the candidate id used by section 7.

Expect `C` = 0.01 and a development EER of 15.97%. The threshold may differ from the
published 1.2972940 in the fifth decimal on another processor (see "Verification
status").

## 6. CNN training (four runs)

Optional timing pilot on synthetic data (no dataset needed): `uv run voice-detector
cnn-pilot`.

Four runs: clean and augmented, each with the two seeds declared in
`configs/cnn_study.yaml`. `eval-freeze` and `eval-score` resolve a candidate as
`<artifacts_root>/<candidate_id>`, where the candidate id is the bundle directory
name (`cli.py`, `eval-freeze`), so write each bundle to its candidate directory with
`--out-dir`; the default `artifacts/cnn_study/<run_label>` would be refused.

```bash
uv run voice-detector train-cnn --run-label clean --seed 20261004 \
    --out-dir artifacts/cnn_clean_seed1
uv run voice-detector train-cnn --run-label clean-seed2 --seed 20261005 \
    --out-dir artifacts/cnn_clean_seed2
uv run voice-detector train-cnn --run-label augmented_seed1 --seed 20261004 --augmented \
    --out-dir artifacts/cnn_augmented_seed1
uv run voice-detector train-cnn --run-label augmented_seed2 --seed 20261005 --augmented \
    --out-dir artifacts/cnn_augmented_seed2
```

The run labels are the ones recorded in `reports/evaluation_freeze_g2.json` (`clean`,
`clean-seed2`, `augmented_seed1`, `augmented_seed2`). A label only names the run and
the bundle's `model_version` (`cnn:<label>`; `cnn:augmented_seed1` for the deployed
model); the candidate id still comes from the directory name.

Defaults: `--study-config configs/cnn_study.yaml`, `--robustness-config
configs/robustness_spec.yaml` (used with `--augmented`), `--frozen-record
reports/dev_reservation_frozen.json`. Each run is at most 20 epochs with early
stopping on development clip EER.

`train-cnn` refuses an output folder that already holds files, so retraining needs a
new `--out-dir`; there is no `--force`. The folder may be missing or empty, but not a
mount point. It also refuses a catalog that differs from the committed reservation
record, so run section 3 after every manifest build. All refusals are listed in
[`pipeline.md`](pipeline.md).

Retraining produces new bundles. Bit-identical weights, and therefore the recorded
bundle hashes (e.g. `999bd10a…` for `cnn_augmented_seed1`), are **not** claimed or
verified; to reproduce the reported numbers exactly, use the archived bundles
(section 12).

### E1 and E2 training runs (#84; not to be run yet)

**Nothing here is authorised.** Each host step, `check-treatment` and each stage below
included, needs the owner's own yes. What a run does and refuses is in
[`pipeline.md`](pipeline.md).

Before the first run:

- `check-treatment` must have **passed on the host**, on the settings and **at the commit**
  that will train. Its report is an input of every run, control arm included.
- Use a separate checkout of the merged commit, with its own `artifacts/`. **Do not move it
  to another commit** and keep its tracked files clean until the last training run has
  ended: a run refuses a report of another commit, and a counted check is shown again, not
  scored again. Probes or comparisons that need newer code run from another checkout.
- That checkout's `artifacts/` holds no manifest. Build one there with sections 2 and 3, or
  set `MANIFEST` to an existing `<manifest folder>`; `check-treatment` and every run below
  read it. The check compares the rows it reads and the reservation's manifest hash, not the
  catalog file, so a rebuild of the same data matches.
- **One `check-treatment` run counts.** Every attempt is recorded in
  `$XDG_STATE_HOME/voice-detector/check-treatment/design-6.1/` (`~/.local/state/…` when
  `XDG_STATE_HOME` is unset or not absolute), not in `artifacts/`. Run every attempt as the
  same user with the same `XDG_STATE_HOME`: another folder starts an empty history. A run
  that stopped early starts again only with the same inputs and `--rerun-reason`. After a
  counted run only the code may change: a rerun needs `--rerun-reason`, a new commit and the
  counted run's inputs, and its reason and both results are posted on #84. A folder of the
  earlier per-manifest layout is refused; keep it and ask the owner.
- If `check-treatment` misses any limit, nothing is trained: a new dated revision comes
  first (revision 2, section 6).
- Do not train E1 or E2 while DF scoring runs on the host.
- The programme's limits: **14 runs, 36 device-hours and 12 hours per run**. They are not
  enforced in code. A failed run (`run_started.json`, no `result/`) counts. The estimate of
  about 24 hours for the ten runs below comes from Phase 1 epoch times; with the slowest
  Phase 1 augmented epoch it is about 35.5 hours, E3 included. Recompute after the first
  E1 run, from `train_seconds`, `natural_eval_seconds` and `shuffle_eval_seconds`.

```bash
MANIFEST=artifacts/manifest   # or the <manifest folder> chosen above
check() {
  uv run voice-detector check-treatment \
    --settings configs/silence/check_treatment.yaml \
    --edge-policy configs/silence/edge_policy.yaml \
    --manifest-dir "$MANIFEST" \
    --reservation reports/dev_reservation_frozen.json \
    --report artifacts/check_treatment_report.json "$@"
}

check --check   # settings, rows and every checksum; reads no samples, writes nothing
check           # the counted run
```

Define this once. Run one command at a time, in `tmux` or another session that survives a
disconnect. An output folder is used once: after a failed run, choose a new one.

```bash
study() {
  uv run voice-detector train-cnn \
    --study-config configs/silence/cnn_study_e1e2.yaml \
    --manifest-dir "$MANIFEST" \
    --check-report artifacts/check_treatment_report.json "$@"
}
treated=(--arm treated --edge-policy configs/silence/edge_policy.yaml)
```

**The runs go in three stages, with a stop after each.** The stop rules were recorded before
any run (#84); do not start a stage until the reading before it is recorded and the owner has
said yes.

**Stage 1: the control, clean.**

```bash
study --arm control --seed 20261004 --out-dir artifacts/silence_runs/control_clean_20261004
study --arm control --seed 20261005 --out-dir artifacts/silence_runs/control_clean_20261005
```

Stop. Probe these bundles (the comparison work, WP3c, must be merged first, and their pins
need their own yes), then:

| Reading of E1 | Next |
| --- | --- |
| "Small" reliance at natural-best | Stop: the crop fix was enough |
| `select` EER above 5% at natural-best | Stop: the control is broken; find out why |
| "Small" at shuffle-best in both seeds, not at natural-best | Stop before E2: the epoch rule was enough |
| The same in one seed only | Tell the owner before E2 |

The probe run and the comparison, once the four pins are added. WP3c is merged and the Phase 1
trim rises are declared in `configs/silence/compare_e1e2.yaml` (1 Jan 2027, from the E0 report). Nothing here authorises
a probe run: it and the pins each need their own yes. `<bundle>` stands for each bundle
folder of the stage-1 runs, natural-best and shuffle-best of both seeds.

```bash
probe_v3() {
  uv run voice-detector probe-dev \
    --probes configs/silence/probes_e1e2.yaml \
    --compare-settings configs/silence/compare_e1e2.yaml \
    --bundle-pins configs/silence/bundle_pins.yaml \
    --manifest-dir "$MANIFEST" \
    --reservation reports/dev_reservation_frozen.json "$@"
}
probe_v3 --bundle <bundle> ... --out-dir artifacts/silence_probes_e1 \
  --report artifacts/silence_probes_e1_report.json --check
probe_v3 --bundle <bundle> ... --out-dir artifacts/silence_probes_e1 \
  --report artifacts/silence_probes_e1_report.json
uv run voice-detector compare-silence --settings configs/silence/compare_e1e2.yaml \
  --stage 1 --store artifacts/silence_probes_e1 --report artifacts/silence_compare_stage1.json
```

The report's `outcome.rows` names the matching rows of this table by key
(`stop_crop_fix_enough`, `stop_control_broken`, `stop_epoch_rule_enough`,
`tell_owner_one_seed`, or `continue_to_e2`), and `no_reading` when a value it needs could
not be computed.

**Stage 2: the treatment, clean.**

```bash
study "${treated[@]}" --seed 20261004 --out-dir artifacts/silence_runs/treated_clean_20261004
study "${treated[@]}" --seed 20261005 --out-dir artifacts/silence_runs/treated_clean_20261005
```

Stop. Compare E2 with E1 at shuffle-best, then:

| Reading of E2 | Next |
| --- | --- |
| The primary comparison and every guard rail pass in both seeds | Stage 3 |
| Pooled `select` EER above 10%, or any attack above 20% | Stop: collapse |
| Pooled above 5% up to 10%, or an attack above 10% up to 20% | The owner decides |
| The comparison or another guard rail fails in either seed | No new settings and no retry; at most one E3 variant |

Probe the two E2 bundles at shuffle-best into their own store, with the same `probe_v3` and
its own yes, then compare them with the E1 store. The stores may come from different
commits; `compare-silence` refuses them unless they scored the same clips with the same
edits, donors and settings hashes.

```bash
uv run voice-detector compare-silence --settings configs/silence/compare_e1e2.yaml \
  --stage 2 --store artifacts/silence_probes_e1 --store artifacts/silence_probes_e2 \
  --report artifacts/silence_compare_stage2.json
```

Keys: `stage3`, `stop_collapse`, `owner_decides_costly`, `no_retry_at_most_one_e3`, or
`no_reading`; every matching row is listed. If E2 misses the 2-point reliance rule and fake
room tone raises its false alarms by 3 points or more, the report says I8 is the variant to
design next (revision 2, section 4); that approves no building. `--stage 3` prints the same
tables for the stage-3 pairs and names no next step.

**Stage 3, only after a pass: the augmented pairs and the third seed.**

```bash
study --arm control --seed 20261004 --augmented --out-dir artifacts/silence_runs/control_augmented_20261004
study "${treated[@]}" --seed 20261004 --augmented --out-dir artifacts/silence_runs/treated_augmented_20261004
study --arm control --seed 20261005 --augmented --out-dir artifacts/silence_runs/control_augmented_20261005
study "${treated[@]}" --seed 20261005 --augmented --out-dir artifacts/silence_runs/treated_augmented_20261005
study --arm control --seed 20261006 --out-dir artifacts/silence_runs/control_clean_20261006
study "${treated[@]}" --seed 20261006 --out-dir artifacts/silence_runs/treated_clean_20261006
```

E3 is not part of this command; it needs its own work.

### Silence probes of the CNNs (E0, optional)

[#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84) asks how much
the four Phase 1 CNNs rely on edge silence. `probe-dev` answers it on development
`select` clips only, trains nothing and changes no Phase 1 record. **One authorized run
has been made** (commit `6ec52b3`; all four CNNs read "large" reliance, 32.9 to 35.5
points; result on #84). **This section does not authorize another one:** a further run
still needs its own authorization and `--rerun-reason`. It needs the four archived
bundles (section 12), the dataset and the manifest.

Use the same two output paths for every attempt, and run one attempt at a time. Each
attempt records itself in `--out-dir/attempts/` before it scores anything, and the history of
earlier runs is read from those records and from the report at `--report`. A new folder with
a new report path starts an empty history, so also post each authorised attempt on #84.

```bash
probe() {
  uv run voice-detector probe-dev \
    --probes configs/silence/probes.yaml \
    --out-dir artifacts/silence_probes \
    --report artifacts/silence_probes_report.json "$@"
}
inputs=(--bundle-pins configs/silence/bundle_pins.yaml
  --manifest-dir artifacts/manifest
  --reservation reports/dev_reservation_frozen.json
  --bundle artifacts/cnn_clean_seed1 --bundle artifacts/cnn_clean_seed2
  --bundle artifacts/cnn_augmented_seed1 --bundle artifacts/cnn_augmented_seed2)

probe "${inputs[@]}" --check   # loads the models, hashes every audio file; writes nothing
probe "${inputs[@]}"           # scores, then writes the report
```

Before and during the run:

- The tracked files must be clean. Do not pull, switch branch or edit until it ends: a
  changed tree stops the report (`code_changed_during_run`), and a report built later from that
  run says so.
- Run it in a session that survives a disconnect, such as `tmux`.
- After any earlier attempt, `--check` asks for `--rerun-reason` too, as the run will.
- A few failures can only happen once scoring has started (donor draw, room-tone pools,
  decoding, a non-finite score, the parity gate); [`pipeline.md`](pipeline.md) lists them.
- `--check` reads and hashes every file but decodes and scores nothing. `--max-clips N`
  **scores real data**, so a smoke run needs the same authorization as a full one.
- The design estimated about an hour of scoring. A review estimated 7 to 8 minutes of
  statistics after it, on 10,000 resamples; on made-up scores an Intel Mac took 144
  seconds per model, about 10 minutes for four. The one authorized run took about 45
  minutes on CPU on the Linux host, without a separate scoring/statistics split recorded
  ([#84](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/84)). The fake
  room-tone pool takes about 1.5 GB of memory.

A failure after scoring does not lose the run. The report is built from the store in
`--out-dir`, so it can be built again without bundles, manifest or audio:

```bash
probe --stage report
```

Give `--rerun-reason` to replace a report that the run did not find when it started; the
new report lists it under `report_history`. `rerun_history` lists every other attempt,
earlier or later, with its reason and outcome (`null`: the process stopped before it could
say). A report built from a store copied away from its records says so
(`provenance.attempt_records_found`). `--out-dir` holds clip and speaker IDs and the host
name: never commit or delete it. `store_sha256` differs between two otherwise identical
runs, because `run.json` holds timings and a run ID; compare the hashes of the condition
files instead.

The report path must be one git ignores. Committing an approved summary is a separate
decision: copy the report to its committed path by hand, after reading it.

### ASVspoof 2021 DF transfer manifest (Phase 2; not yet built)

`build-df-manifest` prepares the data of the Phase 2 transfer test and scores nothing.
[`data.md`](data.md) lists the downloads and their fingerprints. **No DF audio has been
downloaded, and this section does not authorize it.** The whole test is in
section 13. Check the text files first; this takes
seconds and needs no audio:

```bash
df_text=(--metadata "$DF_KEYS/keys/DF/CM/trial_metadata.txt"
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCTK_MetaInfo.tsv"
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCC_MetaInfo.tsv")

uv run voice-detector build-df-manifest --metadata-only "${df_text[@]}"
```

A build decodes all 533,928 DF files. It publishes the whole manifest or none of it:

```bash
uv run voice-detector build-df-manifest "${df_text[@]}" \
  --audio-dir "$DF_AUDIO" \
  --la-manifest-dir artifacts/manifest \
  --reservation reports/dev_reservation_frozen.json \
  --out-dir "$DF_MANIFEST" > "$DF_MANIFEST.build-$(date +%Y%m%dT%H%M%S).json"
```

- Repeat `--audio-dir` for each folder of `.flac` files; subfolders are not searched.
- Give an `--out-dir` that outlives the checkout, not one inside a temporary worktree.
- Run it in a session that survives a disconnect, such as `tmux`. Progress goes to stderr
  and the result, or the refusal with every bad file, to stdout.
- Keep the printed result: only it holds the settings hash and whether tracked files were
  clean. The command above saves it beside the output folder, under a new name each time.
  The folder that will hold `$DF_MANIFEST` must exist first. The file holds local paths, so
  never commit it.
- A build that is killed can leave a hidden `.<folder name>.partial-<number>` folder beside
  the output folder. Delete it once no build is running.
- Do not pull, switch branch or edit until it ends. The manifest records the commit found
  when it is written; the printed result records the one found at the start.
- The duration has not been measured.

## 7. Evaluation freeze, scoring and report

These stages are one-way (`DRAFT -> FROZEN -> SCORED -> REPORTED`; see
[`evaluation-protocol.md`](evaluation-protocol.md)). Write a **new** freeze record for
a reproduction; never run `eval-score` or `eval-report` against the committed
`reports/evaluation_freeze_g2.json`, whose published REPORTED state belongs to the
original locked run. Evaluation scoring and the locked report refuse it
(`record_predates_checks`).

The 2019 LA evaluation was already run, so the commands score it again only with a
reason, which the new report then names: add
`--second-run-reason "reproduction of v0.1.0"` to the evaluation `eval-score` below.
Read [the evaluation ledger](pipeline.md#the-evaluation-ledger) first.

Since the checks listed in [`pipeline.md`](pipeline.md), `eval-freeze` accepts bundles
whose run records show the frozen reservation: newly trained ones do. The four archived
CNN bundles record neither. They can go into a **new** record only with
`--expect-candidates reports/evaluation_freeze_g2.json`, which also requires the
candidates to be exactly the ones in that record. The new record does not say which
bundles were accepted this way, without any check of their training data, so keep what
`eval-freeze` prints with it. An exact re-score of the `v0.1.0`
results still uses commit `c4445f50…`, as noted below. Before scoring, tracked files
must be unchanged: if you ran the optional data exploration (section 3), restore
`reports/` first, and do not commit or pull between the two `eval-score` runs.

```bash
uv run voice-detector eval-freeze \
    --bundle artifacts/lr_baseline \
    --bundle artifacts/cnn_clean_seed1 \
    --bundle artifacts/cnn_clean_seed2 \
    --bundle artifacts/cnn_augmented_seed1 \
    --bundle artifacts/cnn_augmented_seed2 \
    --out reports/evaluation_freeze_repro.json
```

Development rehearsal first (it also supplies the parity gate), then the locked
evaluation partition:

```bash
uv run voice-detector eval-score \
    --freeze-record reports/evaluation_freeze_repro.json \
    --partition development \
    --store artifacts/evaluation/predictions_dev.db \
    --workers 5

uv run voice-detector eval-score \
    --freeze-record reports/evaluation_freeze_repro.json \
    --partition evaluation \
    --store artifacts/evaluation/predictions.db \
    --dev-store artifacts/evaluation/predictions_dev.db \
    --second-run-reason "reproduction of v0.1.0" \
    --workers 5
```

`--resume` continues a partial store (for an evaluation run, without the reason); `--max-clips N` is a development-only smoke
option. Then the report. At the Phase 1 commit the bootstrap is slow (issue #78
measured about 5.5 h on the development store). Later code computes the same values
much faster; it has not been timed on that store.

```bash
uv run voice-detector eval-report \
    --freeze-record reports/evaluation_freeze_repro.json \
    --store artifacts/evaluation/predictions.db \
    --dev-store artifacts/evaluation/predictions_dev.db \
    --bootstrap --workers 5
```

`--manifest-dir` and `--evaluation-config` on `eval-report` are optional here, and are
checked against the record when given. An `--out-dir` that already holds a final report,
or a report of another record, is refused.

Output: a report JSON under `artifacts/evaluation/`. The original run's hashes are
in [`evaluation-results-g2.md`](evaluation-results-g2.md): report file sha256
`c0116ce2…`, predictions hash `1ef12a29…`. A reproduction on newly trained bundles is
not expected to match them; a match is evidence only when the archived bundles and
the original commit `c4445f50…` are used.

`eval-supplement` (post-report analysis of a scored store) exists but is outside
Phase 1 and requires explicit owner authorization before use on an evaluation
store (deviation register, [`architecture-and-delivery-plan.md`](architecture-and-delivery-plan.md)).

## 8. Serving

The service reads the pinned bundle from `<artifacts_root>/cnn_augmented_seed1`
(`configs/serving.yaml`) and refuses to start if its hash or the exact threshold
differs from the pins.

```bash
uv run voice-detector serve --check \
    --freeze-record reports/evaluation_freeze_g2.json
uv run voice-detector serve                      # API on 127.0.0.1:8000
uv run streamlit run src/voice_detector/ui.py    # UI, second terminal, from the repo root
```

The UI calls the API at `VOICE_DETECTOR_API_URL` (default `http://127.0.0.1:8000`).
Both bind to localhost (the UI through the committed `src/voice_detector/.streamlit/config.toml`, which
Streamlit reads from beside the script); reach a remote host through an SSH tunnel
([`environment.md`](environment.md)). `--check` with the committed FROZEN record
only passes with the original pinned bundle; with a retrained bundle, update the
two pins in `configs/serving.yaml` in a reviewed change (a recorded decision).

`voice-detector serve` and `python -m voice_detector.serving` start the same service;
both are supported. While no request is being handled, the API closes a connection
that sends nothing for `server.timeout_keep_alive_seconds` (5 s), or has not completed
its request headers 5 s after their first byte (at most about 10 s in all), so connections that never send a request cannot fill uvicorn's
`limit_concurrency` slots for long. uvicorn counts the connection that asks, so
`/health` answers while at most `limit_concurrency` − 2 other connections are open.

## 9. Docker

```bash
VOICE_DETECTOR_BUNDLE_DIR=/path/to/cnn_augmented_seed1 docker compose up --build --wait
```

One image, two services (`api`, `ui`); the bundle is mounted read-only. The full
smoke test, which also prints image size and cold start, is
`VOICE_DETECTOR_BUNDLE_DIR=... scripts/docker_smoke.sh`. Measured results and the
host they came from: [`model-card.md`](model-card.md) section 6 and
[`environment.md`](environment.md).

Run the image through compose. The root filesystem is read-only and `/tmp` is a tmpfs
that compose provides. The `api` service's tmpfs (384 MiB) holds every upload that can
spool at once, `server.limit_concurrency` × (`input.max_upload_bytes` +
`input.multipart_overhead_bytes`), plus 32 MiB for the caches the image keeps there;
`tests/test_serving_limits_fit.py` fails if a change to either file breaks that. If
`/tmp` fills anyway, the request gets 503 `server_busy`. With a plain `docker run`,
pass `--read-only --tmpfs /tmp:size=384m,mode=1777`; without a writable `/tmp`, every
upload over 1 MiB fails.

## 10. Benchmarks and parity checks

Both scripts run on the host with the bundle available, on development or
synthetic clips only (never the evaluation partition):

```bash
uv run python scripts/latency_benchmark.py \
    --config configs/latency_benchmark.yaml --output reports/latency_benchmark.json

VOICE_DETECTOR_ARTIFACTS_DIR=/path/to/artifacts \
  uv run python scripts/container_parity.py --clip-dir /path/to/LA/ASVspoof2019_LA_dev/flac \
  --count 200 --seed 20261021 --output reports/container_parity.json
```

## 11. Demo materials

`scripts/generate_demo_clips.py --output-dir demo_clips` writes the synthetic,
too-short, MP3 and digital-silence test inputs. The human-speech clip must be
recorded by the presenter. `scripts/demo_backup.py` writes pre-scored fallback
JSON. `scripts/demo_setup.sh` is a step-by-step presentation-day checklist, to be
read and run section by section, not executed blindly. Demo clips are git-ignored
and must not be committed.

## 12. Archive and retention

```bash
bash scripts/archive_artifacts.sh \
    --artifacts artifacts \
    --reported-record /path/to/evaluation_freeze_g2.REPORTED.json \
    --frozen-record reports/evaluation_freeze_g2.json \
    --dest /path/outside/the/repo/archive_g2 \
    --check-published-hashes
```

The original archive (`archive_g2_20261020`: 80 files, SHA-256 checksums, verified
off-host) is held outside Git. The owner decided on 16 December 2026 that the model
bundle stays private, so there are no public artifact-retrieval instructions. Its
checksums are in the [model card](model-card.md).

## 13. ASVspoof 2021 DF transfer test (Phase 2; not yet run)

The rules are in [`df-transfer-protocol.md`](df-transfer-protocol.md). **No DF audio has
been downloaded, and this section does not authorize the download or any step.** Freezing,
scoring and reporting cannot be undone.

> **Do not freeze** until both rehearsal commands of step 5 have passed on the pinned commit
> and the manifest of step 4. Neither has been run on the host yet.

Run every command from the root of the DF checkout. Write these, as absolute paths, into one
file of `export` lines outside any checkout, `source` it in every new shell (also inside
`tmux`), and check before each step:

```bash
: "${RUN:?}" "${DF_LEDGER:?}" "${DF_ARCHIVE:?}" "${VOICE_DETECTOR_ARTIFACTS_DIR:?}" "${VOICE_DETECTOR_LEDGER_DIR:?}" "${VOICE_DETECTOR_LA_ROOT:?}"
```

| Variable | Meaning |
| --- | --- |
| `RUN` | A new, durable folder outside any checkout, for everything this test writes |
| `VOICE_DETECTOR_ARTIFACTS_DIR` | `$RUN/artifacts` |
| `DF_LEDGER` | One permanent ledger folder for every DF run ever, outside `$RUN` and any checkout |
| `VOICE_DETECTOR_LEDGER_DIR` | `$DF_LEDGER`, for scoring and report. A new, empty folder would not know of an earlier DF run |
| `DF_ARCHIVE` | A durable folder for copies of this test's results, never the Phase 1 archive |
| `VOICE_DETECTOR_LA_ROOT` | The folder that holds `ASVspoof2019_LA_dev` |
| `ARCHIVE` | A copy of the Phase 1 archive; it is only read |
| `DF_KEYS`, `DF_MAPS` | The unpacked keys and file maps ([`data.md`](data.md)) |
| `DF_AUDIO` | The unpacked DF audio |

Never use a Phase 1 record, store or report folder. The only use of
`reports/evaluation_freeze_g2.json` is as `--expect-candidates`.

### Step 1. Disk and checkout

Have at least 100 GB free where `$RUN` and `$DF_AUDIO` are (`df -h`): the archives are
34.5 GB and the size of the unpacked audio is not published.

Use a **separate clone**, checked out detached at one commit of `main` that includes the
rehearsal script. Do not pull, switch branch or edit in it from the first rehearsal to the
report, and never touch the checkout that produced Phase 1. A code fix means: merge it, pin
the new commit, rebuild the manifest if the builder or decoder changed, and repeat the
rehearsals. After the freeze it also means a new freeze and new development scores.

```bash
git status --porcelain --untracked-files=no
```

This must print nothing (`eval-freeze` does not check it). Install with `uv sync --frozen`
and run everything with `uv run --frozen`, so that `uv.lock` is never rewritten.

### Step 2. Check the text files and copy the frozen inputs

This check takes seconds, needs no audio and comes before the download:

```bash
uv run --frozen voice-detector build-df-manifest --metadata-only \
  --settings configs/df/manifest.yaml \
  --metadata "$DF_KEYS/keys/DF/CM/trial_metadata.txt" \
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCTK_MetaInfo.tsv" \
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCC_MetaInfo.tsv"
```

In `$ARCHIVE`, check `SHA256SUMS`. Then copy, never move:
`bundles/<candidate>` to `$RUN/artifacts/<candidate>` for the five candidates, and
`manifest/manifest.sqlite` to `$RUN/artifacts/la_manifest/`. Copy without macOS `._` and
`.DS_Store` files: a bundle's hash covers every file in its folder.

### Step 3. Download (needs the owner's own yes)

Download the DF audio from the record in [`data.md`](data.md), which also accepts its
licence. Record each file's size and SHA-256, and unpack into `$DF_AUDIO`. The layout of
the archives has not been checked.

### Step 4. Build the manifest

```bash
uv run --frozen voice-detector build-df-manifest \
  --settings configs/df/manifest.yaml \
  --metadata "$DF_KEYS/keys/DF/CM/trial_metadata.txt" \
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCTK_MetaInfo.tsv" \
  --source-map "$DF_MAPS/ASVspoof2021_DF_VCC_MetaInfo.tsv" \
  --audio-dir "$DF_AUDIO" \
  --la-manifest-dir "$RUN/artifacts/la_manifest" \
  --reservation reports/dev_reservation_frozen.json \
  --out-dir "$RUN/artifacts/df_manifest"
```

The notes on this command in section 6 apply. Keep its printed result. **Its
`clip_tags_sha256` must equal the one in the settings.** Then count the audio files that are
byte-identical to an LA evaluation file:

```bash
python3 -c 'import sqlite3,sys
q="SELECT checksum_sha256 FROM clips WHERE official_split=?"
a,b=({r[0] for r in sqlite3.connect(p).execute(q,("evaluation",))} for p in sys.argv[1:])
print(len(a&b))' "$RUN/artifacts/la_manifest/manifest.sqlite" "$RUN/artifacts/df_manifest/manifest.sqlite"
```

If it is not 0, the ledger may treat the DF run as a repeat of the Phase 1 evaluation. Then
the owner approves the text of a `--second-run-reason` before step 8.

### Step 5. Rehearsals

Three rehearsals, in this order, run by `scripts/df_rehearsal.py`: (1) a label-only report on
the real manifest and tags with random scores; (2) a full-size run through `eval-report`,
measuring peak memory; (3) LA development with a small synthetic DF through build, freeze,
score and report, with the real bundles. **Nothing they write is a result.** They run on
Linux only and need an otherwise idle host. Run them in `tmux`.

A record made from the committed settings, the real manifest and the same commit **is** the
real run's identity, and the ledger counts a test set by its audio. So each command works in
a new folder (`--root`) with its own ledger, artifacts, stores, reports, record and settings,
and changes the bootstrap seed and the wiring targets. It refuses a folder that overlaps the
real or the default ledger, and fails if either changes. `--real-ledger` is only compared,
never written.

Rehearsals 1 and 2 first decode and silence-trim 2,000 DF clips, with no model and no score.
Their scoring gives random scores, reads no audio and takes development parity as passed.

```bash
uv run --frozen python scripts/df_rehearsal.py real-manifest \
  --root "$RUN/rehearsal_real" \
  --real-ledger "$DF_LEDGER" \
  --manifest-dir "$RUN/artifacts/df_manifest" \
  --source-artifacts "$RUN/artifacts" \
  --reservation reports/dev_reservation_frozen.json \
  --expect-candidates reports/evaluation_freeze_g2.json \
  --report-workers 10
```

Rehearsal 3 runs the real commands and models. Give `--workers` the number that steps 7 and 8
will use.

```bash
uv run --frozen python scripts/df_rehearsal.py synthetic \
  --root "$RUN/rehearsal_synthetic" \
  --real-ledger "$DF_LEDGER" \
  --la-manifest-dir "$RUN/artifacts/la_manifest" \
  --source-artifacts "$RUN/artifacts" \
  --reservation reports/dev_reservation_frozen.json \
  --expect-candidates reports/evaluation_freeze_g2.json \
  --real-manifest-result "$RUN/rehearsal_real/rehearsal_result.json" \
  --workers 30 \
  --report-workers 10
```

A command passes when it exits 0 and its `rehearsal_result.json` says `"passed": true`. The
pass rule, fixed before the first run:

- At the start, at least 70% of the memory is available.
- In every stage at least 15% of the memory stays available, and the stage's own processes
  have at most 256 MiB in swap.
- Step 8 is predicted to leave 15% too. The prediction adds the full-size scoring process of
  rehearsals 1 and 2 to the whole process tree of the synthetic scoring. It is an estimate:
  step 8 itself is never run beforehand.

Also read `earlier_runs` in both results: anything listed there is a run that the ledger or
the list of runs before the ledger knows on the same audio. If a command fails, its `failure`
and the files in its `logs/` say why. Start again with a new `--root`. Rehearsal 3 also
refuses a first result from another commit, other settings or other library versions. A different `--workers`
in step 7 and 8 needs rehearsal 3 again with that number.

### Step 6. Freeze

Run the command first with `--dry-run` added. Compare the `preflight` counts with
[`df-transfer-protocol.md`](df-transfer-protocol.md) before running it without. The
`manifest_hash` in its output must equal the one in
`$RUN/rehearsal_real/rehearsal_result.json`; if it does not, the manifest changed after the
rehearsals and they are run again.

```bash
set -o pipefail
uv run --frozen voice-detector eval-freeze \
  --manifest-dir "$RUN/artifacts/df_manifest" \
  --config configs/phase2/default.yaml \
  --evaluation-config configs/phase2/evaluation_protocol.yaml \
  --reservation-record reports/dev_reservation_frozen.json \
  --expect-candidates reports/evaluation_freeze_g2.json \
  --bundle "$RUN/artifacts/lr_baseline" \
  --bundle "$RUN/artifacts/cnn_clean_seed1" \
  --bundle "$RUN/artifacts/cnn_clean_seed2" \
  --bundle "$RUN/artifacts/cnn_augmented_seed1" \
  --bundle "$RUN/artifacts/cnn_augmented_seed2" \
  --out reports/evaluation_freeze_df.json | tee "$RUN/freeze_output.json"
```

Keep that output: it shows that `--expect-candidates` was used, and with which record.
Through it the four CNN bundles are accepted by hash alone, with no check of their training
data.

### Step 7. Development scores and parity

```bash
uv run --frozen voice-detector eval-score \
  --manifest-dir "$RUN/artifacts/df_manifest" \
  --config configs/phase2/default.yaml \
  --freeze-record reports/evaluation_freeze_df.json \
  --partition development \
  --store "$RUN/stores/predictions_dev_df.db" \
  --workers 30
```

### Stop: publish the frozen record before any DF score

Copy `reports/evaluation_freeze_df.json` off the host, compare its SHA-256, commit it from
another machine and merge it. Note the merge commit. The file stays untracked in the DF
checkout, which is never pulled. Just before step 8, compare the SHA-256 of the file on the
host with the merged copy again.

### Step 8. DF scores

```bash
uv run --frozen voice-detector eval-score \
  --manifest-dir "$RUN/artifacts/df_manifest" \
  --config configs/phase2/default.yaml \
  --freeze-record reports/evaluation_freeze_df.json \
  --partition evaluation \
  --store "$RUN/stores/predictions_df.db" \
  --dev-store "$RUN/stores/predictions_dev_df.db" \
  --workers 30
```

Use `tmux` or similar. The wiring check runs after `clean` and stops the run if it fails.
Scores are saved after each whole condition. Then archive (see below).

### Step 9. Report, once

```bash
uv run --frozen voice-detector eval-report \
  --manifest-dir "$RUN/artifacts/df_manifest" \
  --evaluation-config configs/phase2/evaluation_protocol.yaml \
  --freeze-record reports/evaluation_freeze_df.json \
  --store "$RUN/stores/predictions_df.db" \
  --dev-store "$RUN/stores/predictions_dev_df.db" \
  --out-dir "$RUN/report" \
  --bootstrap \
  --workers 10
```

Use no more `--workers` than the `--report-workers` the rehearsals passed with. There are ten
model and condition pairs, so more than 10 do not help. Run time and
memory have not been measured. Afterwards, archive again and commit the `REPORTED` record
from another machine as a second change. Read the report in the order of section 5 of the
protocol, then apply section 6.

### Archive, after step 8 and again after step 9

With no evaluation command running, copy into a new folder under `$DF_ARCHIVE`: both
prediction stores and the files written beside them in `$RUN/stores`, the freeze record,
`$RUN/freeze_output.json`, the DF manifest folder, the whole `$DF_LEDGER` folder and, after
step 9, `$RUN/report`. Compare the SHA-256 of every copy with its source, then copy the
folder off the host. `scripts/archive_artifacts.sh` is for Phase 1 and does not apply.

### If something fails

| Event | What to do |
| --- | --- |
| Scoring stops (crash, disconnect) | The same command and `--store`, with `--resume` added and `--second-run-reason` removed. Never a new store |
| A code fault found after DF scoring has started | Stop. A fix changes the commit, so the store cannot be resumed. A further run needs the owner's approval, a new record, new development scores, a new evaluation store and report folder, and `--second-run-reason` |
| `parity_failed` | Stop before DF. The tolerances do not change |
| `wiring_check_failed` | Stop; the run is closed. Follow section 7 of the protocol. A further run needs the owner's approval, a new record, evaluation store and report folder, `--second-run-reason`, the same `$DF_LEDGER`, and new development scores if the commit or a frozen input changed |
| The report stops (crash, out of memory) | The identical command with the same `--out-dir`; fewer workers are allowed |
| `no_usable_interval` | The record stays `SCORED`. Stop and ask the owner |

What every refusal means is in [`pipeline.md`](pipeline.md#what-the-evaluation-commands-refuse).

## Temporary audio handling

Uploaded audio is decoded in memory for the request. An upload larger than 1 MiB
passes through an anonymous temporary file while the form is parsed (Starlette's spool;
in the container `/tmp` is a RAM disk), and that file is closed before scoring. The API
keeps no reference to the audio after the response, on success or error, and logs carry
allowlisted fields only. Non-WAV/FLAC bytes are refused before the audio library opens
them, because its MP3 decoder prints upload bytes to stderr.

The Streamlit UI also spools uploads over 1 MiB to a temporary file, then holds the clip
in memory. Streamlit caps each upload at 20 MiB but not how many spool at once, so the
UI container's 256 MiB `/tmp` is sized for the single-user demo, not by construction.
"Score clip" first removes the clip from Streamlit's upload store and widget
state, then scores it; the page that follows shows the result with a new, empty
uploader. The clip's name, result and spectrogram (not its audio) stay in the session
until another clip is chosen.
Streamlit keeps the session of a closed tab for 120 s (`server.disconnectedSessionTTL`)
and drops it only when it next tidies its stored sessions, for example when another tab
closes. Until then these stay in the UI process: a clip that was uploaded but never
scored, and the last result and spectrogram of a closed tab, including a tab closed
while its clip was being scored. A second clip dropped while the first is being scored,
whose upload ends after the scoring does, never appears on the page and stays until that
tab scores again or its session is dropped. See [`pipeline.md`](pipeline.md),
`tests/test_serving_asgi.py` and `tests/test_ui_streamlit.py`.

## Reproducibility records

Training and evaluation steps write JSON run records. They do not all hold the same
fields. The training records carry the configuration, seed, Git commit, preprocessing
settings, timing and metrics. CNN records written since
[#141](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/141) also
carry the manifest hash, the reservation record's hash, dependency versions, hardware
and whether tracked files were clean. Augmented records written since the crop fix also
hold the ffmpeg version line, the libavcodec line and a hash of a fixed encode and decode,
though not the libopus library version
([#153](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/153)). The
records of the four original CNN runs have none of these. The LR record holds the
manifest hash but no dependency versions or hardware
([#54](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/54)).
The freeze record carries the lifecycle hashes. Records for the
original runs are in the retained archive, not in Git, except the committed FROZEN
freeze record and the development-reservation record.
