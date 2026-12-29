# Data contract and dataset provenance

Status (24 December 2026): the ASVspoof 2019 LA benchmark was acquired and
integrity-verified on the training host (11 October 2026) and the G0 environment and
data gates passed. The manifest was built from it (121,461 clips, matching the
published counts), and every later stage in [`pipeline.md`](pipeline.md) ran on it.
The data exploration and exclusion report (#6) was added after `v0.1.0`; see
[Data exploration](#data-exploration-24-december-2026). One item remains open: the
exact download URL (below).

> The 6 October 2026 entries in this file recorded the G0 feasibility *attempt* on
> the macOS planning machine, where the locked environment was not installable.
> That record is superseded and preserved at the end under **History**. See also
> `docs/environment.md`, which was reconciled the same way.

## Dataset identity

- Database: **ASVspoof 2019** — the 3rd Automatic Speaker Verification Spoofing and
  Countermeasures Challenge database.
- Partition in use: **Logical Access (LA)** only. Physical Access (PA) is out of
  scope (see Exclusions).
- Audio: FLAC, **16 kHz, 16-bit**, single channel. File-name prefixes `LA_T_*`
  (train), `LA_D_*` (development), `LA_E_*` (evaluation).

## Source and release

- Official release: ASVspoof 2019 database, © 2019 The Centre for Speech Technology
  Research (CSTR), University of Edinburgh, published via the University of Edinburgh
  DataShare — handle <https://datashare.ed.ac.uk/handle/10283/3336>.
- Required citation (per the bundled `README.txt`): Todisco, Wang, Sahidullah,
  Delgado, Nautsch, Yamagishi, Evans, Kinnunen and Lee, *ASVspoof 2019: Future
  Horizons in Spoofed and Fake Audio Detection*, Proc. Interspeech 2019. This must be
  cited in any published study or result on the corpus (model card, slides, report).
- Immediate acquisition (what was actually downloaded on the host): a bundled
  `dataset.zip` containing `LA.zip`, `PA.zip`, the challenge PDFs, and
  `LICENSE_text.txt`. This is a redistributed bundle/mirror — the official DataShare
  release ships LA and PA as separate archives.
  - Download URL: **not recorded.** Checked on 27 October 2026: no file, issue or
    log in the repository contains the mirror URL that served `dataset.zip`, so it
    remains an open owner item. The official source is the DataShare handle above;
    the SHA-256 values below, not a URL, identify the exact bytes used. Do not infer
    a mirror from this file.
- Authoritative fingerprints of the exact bytes acquired (SHA-256):
  - `dataset.zip`: `397f5dc2fdd261ecd6555975843a8b393b4f4c7278449c380d42519bb9ccca7b`
  - `LA.zip`: `208a7e4e3913f8c75ae1afd19bf32a5b29ae68435e9e30e23e5e98b6a155e4ec`

  The SHA-256 values are the authoritative identifier of what was used; the URL is a
  convenience pointer. Anyone reproducing the work should match these hashes.
- Official `LA.zip` download: the ASVspoof 2019 page
  (<https://www.asvspoof.org/index2019.html>) links
  <https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download>,
  a file of record 10283/3336. On 28 December 2026 DataShare's own metadata for it read
  `LA.zip`, 7,640,952,520 bytes, MD5 `30c98f11d8b2bc21f2c257bfd78bb5c5`; no SHA-256 of
  it was computed that day. `scripts/setup_linux-vm.sh` downloads it only when
  `VOICE_DETECTOR_DOWNLOAD_LA=1` is set, and unpacks it only if its SHA-256 equals the
  `LA.zip` value above. That file, not the mirror, is now the documented way to get
  the data. The mirror URL above stays unrecorded.

## License and attribution obligations

- License: **Open Data Commons Attribution License (ODC-By) v1.0** (per the bundled
  `LICENSE_text.txt`). Worldwide, royalty-free, non-exclusive; commercial use
  permitted; derivative and collective databases permitted; database provided "as
  is" with no warranty.
- The one condition that affects our deliverables is **attribution**. If we publicly
  convey the database/a derivative, or publicly use a "Produced Work" (our results,
  model card, slides, or demo), we must carry an attribution notice. Notice text to
  use in the model card, slides, and demo (G4):

  > Contains information from the ASVspoof 2019 database
  > (<https://datashare.ed.ac.uk/handle/10283/3336>), made available under the ODC
  > Attribution License (<https://opendatacommons.org/licenses/by/1-0/>).

- ODC-By §2.4: the license governs rights in the **database**; rights in the
  individual audio contents may differ. Use stays within research/evaluation under
  the official protocol.

## Integrity verification (11 October 2026)

Verified with `uv run voice-detector protocol-audit` on each official CM protocol
file (reads the label columns only; decodes no audio). Every count matches the
published ASVspoof 2019 LA figures exactly:

| Official split | Protocol file | bonafide | spoof | total | attacks | speakers |
| --- | --- | --- | --- | --- | --- | --- |
| train | `ASVspoof2019.LA.cm.train.trn.txt` | 2,580 | 22,800 | 25,380 | A01–A06 (3,800 each) | 20 |
| development | `ASVspoof2019.LA.cm.dev.trl.txt` | 2,548 | 22,296 | 24,844 | A01–A06 (3,716 each) | 20 |
| evaluation | `ASVspoof2019.LA.cm.eval.trl.txt` | 7,355 | 63,882 | 71,237 | A07–A19 (4,914 each) | 67 |

Consequences for evaluation design (all already required by `AGENTS.md`):

- Train and development share attacks **A01–A06**. Evaluation uses attack IDs
  **A07–A19**, which are disjoint *as IDs* but not entirely as algorithms: **A16 and
  A19 reuse the A04 and A06 algorithms** from training (Wang et al., 2020, *Computer
  Speech & Language*; confirm against the challenge PDFs bundled in `dataset.zip`).
  The unseen-attack headline is therefore A07–A15, A17 and A18. A16/A19 are reported
  as a known-algorithm control on unseen speakers, alongside development A01–A06
  (corrected 13 October 2026; see #35). Do not present known-attack numbers as the
  headline result.
- Class imbalance ≈ **1 : 8.8** (bonafide : spoof). Lead with EER, macro-F1 and
  balanced accuracy; consider class weighting. Never headline raw accuracy.
- Per-split speaker counts 20 / 20 / 67. Cross-split speaker disjointness (a known LA
  property) is asserted by the G1 manifest builder before the speaker-grouped
  development reservation is frozen.

## Local layout

Extracted to `data/raw/LA/` in the working tree (git-ignored via `data/**`).
Contents: `ASVspoof2019_LA_train`, `ASVspoof2019_LA_dev`, `ASVspoof2019_LA_eval`,
`ASVspoof2019_LA_cm_protocols`, `ASVspoof2019_LA_asv_protocols`,
`ASVspoof2019_LA_asv_scores`, `README.LA.txt`.

## Exclusions and transformations

- **Physical Access (PA) excluded**: `PA.zip` was deleted and never extracted; PA is
  out of scope for this project.
- **ASV task files unused**: `ASVspoof2019_LA_asv_protocols` and
  `ASVspoof2019_LA_asv_scores` are for the speaker-verification (ASV) task, not the
  countermeasure (spoof-detection) task. The CM pipeline uses only
  `ASVspoof2019_LA_cm_protocols`. Do not wire ASV scores into CM evaluation.
- **Files in the LA directory but not in the manifest**: the directory holds 122,299
  FLAC files; the manifest lists exactly the 121,461 protocol rows. The 838 extra files
  (696 in `ASVspoof2019_LA_eval/flac`, 142 in `ASVspoof2019_LA_dev/flac`, names like
  `LA_D_A5452066` with an `A` before the digits) are the enrollment clips for the
  speaker-verification (ASV) task. On 16 December 2026 their names were compared with
  the clips listed in the four `ASVspoof2019.LA.asv.{dev,eval}.{female,male}.trn.txt`
  files in `ASVspoof2019_LA_asv_protocols`, and the two sets were identical (issue #77).
  They are excluded because training, scoring and the manifest read countermeasure
  protocol rows only; a full SHA-256 pass on 18 October confirmed all 121,461 manifest
  files exist and match.
- **Very short clips**: 1,277 manifest clips are shorter than 1.0 s (issue #14). They
  are scored in the benchmark but rejected by the serving API (minimum 1 s); the
  locked report pools them into the `lt_1s` duration bin without separate validation.
- **No source-recording grouping**: this project uses no mapping to the original source
  recordings, so `source_id` is null and the bootstrap resamples by `speaker_id` (67
  evaluation speakers). *Corrected 2026-12-16:* earlier versions said no mapping is
  published. The organizers list file maps to VCTK, VCC2018 and VCC2020 on the
  [ASVspoof 2021 page](https://www.asvspoof.org/index2021.html); Phase 1 did not check
  their contents (deviation D2). They were first read on 24 December 2026, for the DF
  transfer test below. Cross-collection overlap work is Phase 2.
- **Exact duplicates: none.** On 16 December 2026 all 121,461 SHA-256 checksums in the
  manifest were found to be different, so no two files are byte-identical, within or
  across partitions. The same audio encoded differently would not be found this way.
- **No audio transformation at acquisition**: files are the original 16 kHz / 16-bit
  FLAC as distributed. Any windowing, augmentation, or feature extraction is applied
  downstream, after split assignment, and recorded per experiment.

## Data exploration (24 December 2026)

Added after `v0.1.0` for issue #6. Full results:
[`data_exploration.md`](../reports/data_exploration.md),
[`data_exploration.json`](../reports/data_exploration.json) and
[`data_exclusions.md`](../reports/data_exclusions.md). The settings and the rule for
reading the result were committed in `configs/data_exploration.yaml` before the one run
on the real data. Only train and development audio was decoded. Evaluation gets counts
only.

**Length and edge silence alone separate the classes better than chance.** A Logistic
Regression on three numbers (duration, leading silence, trailing silence), fitted on
train, has an EER of 31.81% on the `select` role (95% interval 26.91% to 35.05%). Chance
is 50%. The pooled number hides a split between attacks:

| Attack | EER on `select` [95% interval] |
| --- | --- |
| A01 | 2.08% [1.55%, 2.71%] |
| A03 | 5.12% [3.29%, 7.12%] |
| A04 | 1.11% [0.84%, 1.41%] |
| A02 | 46.00% [36.93%, 53.97%] |
| A05 | 49.30% [41.23%, 56.31%] |
| A06 | 46.03% [38.76%, 52.76%] |

The main cue is leading silence. Its development median is 1.02 s for bona fide clips
and 0.10 s, 0.35 s and 0.03 s for A01, A03 and A04.

On all development clips, the set the published development numbers use, this baseline
has an EER of 31.59%. The MFCC baseline has 15.97% and the four CNN runs 0.42% to 1.89%
([evaluation results](evaluation-results-g2.md), section 5).

No clip was excluded because of these findings.

What follows, [agreed before the run](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/6#issuecomment-8029785345):
training that cannot use silence comes before any new model. `v0.1.0`, its threshold and
waiver W1 do not change.

Limits:

- It covers attacks A01 to A06 only. The evaluation attacks may differ.
- It shows what the dataset allows, not how much the CNN relies on silence (#84).
- 7 of the 15 `select` speakers have no spoof clips, so part of the difference can be
  between speakers. On the 8 speakers with both classes the EER is 30.92%
  (25.00% to 35.17%).

The per-clip table, the scores and the figures stay local.

## ASVspoof 2021 DF: transfer test data (Phase 2)

Status (29 December 2026): the builder is written and tested on synthetic data, and its
metadata check (`load_df_trials`) passes on the real keys and file map. No DF audio has been
downloaded and no DF manifest exists. The metadata was first read on 24 December and
downloaded again on 29 December, with the same fingerprints.

| Item | Source | Size | Fingerprint | Stated licence |
| --- | --- | --- | --- | --- |
| Keys, `DF-keys-full.tar.gz` | [asvspoof.org](https://www.asvspoof.org/asvspoof2021/DF-keys-full.tar.gz) | 25,985,925 bytes | MD5 `dabbc5628de4fcef53036c99ac7ab93a`; SHA-256 `426f93e1cdaf507bf36c355c00c0567137ba1fe8bc177b17281eeae6f4d870a6` | ODC-By (ASVspoof 2021 page) |
| File map to VCTK, VCC 2018 and VCC 2020, `ASVspoof2019_2021_VCTK_VCC_MetaInfo.tar.gz` | [ASVspoof 2021 page](https://www.asvspoof.org/index2021.html) | 16,862,221 bytes | SHA-256 `a4188df4be1157cd242c6f176d416e59b53086e168de9926b629d4e1d9edfa92` | ODC-By |
| Audio | [Zenodo record 4835108](https://zenodo.org/records/4835108) | 34.5 GB | Not downloaded | ODbL 1.0 |

The licences of the VCC source recordings have not been checked. No audio is
redistributed.

`src/voice_detector/df_manifest.py` builds one combined manifest in the schema below:

- **Rows.** The ASVspoof 2019 LA development rows, copied unchanged from an LA manifest
  whose hash is checked, and one `evaluation` row for every DF trial of subset `eval`
  marked `notrim`. DF trials are never training or development rows. The `progress` and
  `hidden` subsets are left out and counted.
- **`source_id`.** The recording named by the file map, spelt one way: `/` becomes `_`,
  and a final `_HUB` or `_SPO` is dropped. Text-to-speech trials of the 2019 part have
  none, so theirs is null.
- **`speaker_id`.** For converted speech this is the target speaker.
- **`local_path`.** Absolute for DF clips, because a relative path is read under
  `VOICE_DETECTOR_LA_ROOT`. The LA rows keep their relative paths.
- **`clip_tags`.** One row per evaluation clip with its source, codec, vocoder and
  source recording, as [`pipeline.md`](pipeline.md) requires for tag slices.

It refuses, and leaves no output, when the SHA-256 of a text file or a count differs from
the real release (below), a value is unknown, a trial, map entry or audio file is repeated, an audio file is missing,
a DF speaker is an LA training or development speaker, a 2019 speaker is not an LA
evaluation speaker, a recording occurs in two sources, or the output folder is not empty.
A trial that is absent from the file map counts as one without a recording, so the counts
catch a missing entry only where a recording is expected; the summary gives the number of
absent trials. Every DF file is decoded in full with the scoring decoder and must be
16 kHz mono.

Verify the downloads against the fingerprints above before unpacking them. The builder
checks and stores the SHA-256 of the three unpacked text files it reads, which must be:

| Unpacked file | SHA-256 |
| --- | --- |
| `keys/DF/CM/trial_metadata.txt` | `70e0e7d5964562cb0166e79143f73beaeaf77ee18e799fa4156355a57006d800` |
| `ASVspoof2021_DF_VCTK_MetaInfo.tsv` | `f9faba9e43870b5cf30493332d30b7b98f602ea306989c9eabdde87a68fb70e4` |
| `ASVspoof2021_DF_VCC_MetaInfo.tsv` | `ac89dc6525c8f339800553c4006743e967efaed14ec33c6298bb722c667367fd` |

What the caller states about them, as read on 29 December 2026:

- **File maps.** Both are tab-separated with one header row and five fields, counted from 0:
  the trial is field 0, the recording of a bona fide trial is field 1, and the source
  recording of a converted one is field 4. No row fills both, and a row that does is
  refused. Every `eval` trial has a row.
- **Codec conditions.** `nocodec`, `low_mp3`, `high_mp3`, `low_m4a`, `high_m4a`, `low_ogg`,
  `high_ogg`, `mp3m4a` and `oggm4a`.
- **Vocoder classes.** `neural_vocoder_autoregressive`, `neural_vocoder_nonautoregressive`,
  `traditional_vocoder`, `waveform_concatenation` and `unknown`.
- **Bona fide trials.** The attack is `-` and the vocoder is `bonafide`.

The 67 speakers of the 2019 part, spelt like `LA_0001`, are exactly the 67 evaluation
speakers of the LA manifest (hash `b932b859…a133d1`), checked on 29 December 2026. Still to
be checked before a build: the names, format and layout of the audio files.

Counts read from the keys and file map on 24 December 2026: 611,829 metadata rows, of
which 533,928 are `eval` trials (all `notrim`) from 93 speakers.

| Source | Bona fide | Spoof | Source recordings |
| --- | --- | --- | --- |
| 2019 LA (`asvspoof`) | 7,939 | 73,856, of which 56,997 without a recording | 2,144 |
| VCC 2018 | 3,780 | 182,403 | 420 |
| VCC 2020 | 3,150 | 262,800 | 350 |

The VCC part has 26 speakers, of which 14 occur on fakes. Only the VCC part is new
evidence: the 2019 part reuses recordings of the ASVspoof 2019 LA evaluation partition.

## Primary data contract

The primary study uses ASVspoof 2019 Logical Access (LA), preserving its official
train, development and evaluation partitions. Acquisition follows the published
release terms (recorded above) and precedes audio processing.

The canonical manifest is one row per original clip. Local paths are resolution
details and are not provenance. The manifest must contain:

| Field | Meaning | Required handling |
| --- | --- | --- |
| `clip_id` | Stable identifier from the official protocol | Required; unique within the manifest |
| `source_id` | Original source recording/group when published | Nullable; never inferred silently |
| `speaker_id` | Speaker identifier when published | Nullable; required for grouped development split when available |
| `attack_id` | Spoof attack identifier when published | Nullable for bona fide clips |
| `label` | `bonafide` or `spoof` | Required; explicit mapping from protocol |
| `official_split` | `train`, `development` or `evaluation` | Required; immutable |
| `development_role` | `select`, `threshold` or null | Required for development rows after reservation is frozen |
| `duration_seconds` | Decoded duration | Required after validation |
| `sample_rate_hz` | Decoded sample rate | Required after validation |
| `channels` | Decoded channel count | Required after validation |
| `checksum_sha256` | Audio checksum | Required before feature caching |
| `provenance` | Release/protocol/source notes | Required; preserve unknowns explicitly |
| `local_path` | Local storage path | Local-only, excluded from committed manifests |

The partition is assigned before windows, augmentation, features or caches. Every
derived record carries `clip_id`, `official_split`, source/speaker identifiers when
available, transformation name and seed. A window never becomes an independent
sample for final clip-level metrics.

## Development reservation

Development speaker membership is frozen before tuning. `select` is used for
features, model settings and checkpoints. `threshold` is opened only after
candidate bundles are fixed and sets the operating threshold targeting at most 5%
human false positives. Every clip of a speaker carries the same role, so no voice
informs both a model choice and its operating point.

**The rule** (`configs/dev_reservation.yaml`, schema `dev-reservation-v1`,
implemented in `src/voice_detector/reservation.py`):

- about 25% of the 20 development speakers are reserved for `threshold`
  (5 speakers) and the rest go to `select` (15), rounded half up and clamped so
  neither role is empty;
- a speaker's rank is `sha256("<seed>|<speaker_id>")` with a dedicated
  reservation seed, and the lowest-ranked speakers are reserved. SHA-256 is
  fixed by its specification, so the membership reproduces on any Python or
  NumPy version; a PRNG shuffle does not guarantee that. The seed is kept
  separate from `project.seed`, so changing a training seed cannot move a frozen
  protocol boundary;
- **coverage is checked before the membership may be frozen**: both roles hold
  both classes and all of A01-A06, and every reserved speaker contributes at
  least one bona fide clip, since only bona fide clips set the threshold. A
  failure refuses the freeze; the *fraction* is then adjusted, never the rule,
  and the reason is recorded.

**Where the numbers live.** The frozen record (`reports/dev_reservation_frozen.json`)
is the authoritative membership: speaker IDs only, with per-role counts by label
and attack, per-speaker counts, the manifest hash before and after, and the
reservation seed, method and commit. It holds no clip IDs, paths or audio. The
manifest's own `development_role` column is the working copy and is git-ignored.

**The record outranks the manifest, and is enforced that way.** The manifest is
git-ignored and can be rebuilt at any time, and after a rebuild its role column is
empty and has no membership left to disagree with. `reserve-development`
therefore reconciles against the committed record *first* and only then against
the manifest: a re-run that derives a different membership — because the
fraction or seed changed — is refused on the record alone, so a routine rebuild
can never let a frozen boundary move silently. The guards (the committed record's
membership, its manifest and rule, and the manifest's own role column) are overridable
only with `--force`. The run's output reports it and the catalog's metadata records it
(`reservation_forced`), but a later rebuild of the catalog loses that metadata, so the Git
history of the record is the durable trace until an audit trail inside the record is added
(issue #118). Loading the record
re-derives the membership from the seed and fraction the record itself carries
and checks the roles are disjoint, so a hand-edited record is rejected even
though its hashes would still agree with the manifest. A role value outside
`{null, select, threshold}` — `""` from a CSV round-trip, say — is a hard error
when read back, never silently treated as unassigned.

**A matching re-run restores; it does not re-freeze.** When the committed record
already freezes exactly this membership against exactly this manifest (same
`manifest_hash_after`) under exactly this reservation rule (its `spec` equals the
config's), `reserve-development` keeps the record byte-for-byte, because its freeze time,
commit and hashes are provenance, and only re-stamps the catalog, whose own reservation
metadata then cites that record (issue #56). A record that agrees on membership but names
a different manifest, names a different rule, or lacks the provenance the catalog cites is
refused (`record_manifest_mismatch`, `record_spec_mismatch`, `record_provenance_incomplete`)
and the refusal prints the evidence. Only `--force` rewrites a committed record, and the
output says so (`record_preserved: false`, `forced: true`). A `--note` cannot change a
preserved record and is reported as ignored.

**The freeze changes the manifest hash by design.** `compute_manifest_hash`
covers `development_role`, so the role-bearing manifest has a different hash from
the role-free one (`b172e50c…`). A feature cache or run record therefore cannot
cite a manifest whose reservation has since moved. For that reason the
reservation is frozen on the host **before** the #7 feature extraction.
`reservation.verify_frozen_reservation` lets a later slice prove it is reading
the manifest the record was frozen against.

**Disclosure.** With 5 reserved speakers the operating threshold rests on few
speakers. Its achieved false-positive rate holds on this reservation and is not a
guarantee on other data; the evaluation partition is never consulted to improve
it. The selection and threshold rules themselves are declared in
[`pre-tuning-protocol.md`](pre-tuning-protocol.md).

## G0 exit evidence

G0 is complete when the training host passes the Python 3.12 / uv check, the locked
dependency environment installs, dataset access/terms/storage/checksums are recorded,
and the protocol parser validates the official rows.

As of 11 October 2026 all four hold:

- **Environment:** `uv sync --frozen --all-groups`, `uv run voice-detector smoke`,
  `uv run ruff check .` and `uv run pytest` pass on the Linux Runtime Host (see
  `docs/environment.md`).
- **Access / terms / storage:** recorded above — ODC-By 1.0, SHA-256 checksums, and
  the LA-only footprint fits within the host's ~209 GB.
- **Protocol validation:** the three CM protocols audit to the published counts in
  the table above, with bonafide rows carrying no attack and spoof rows carrying a
  system ID.

The earlier x86_64 macOS wheel mismatch is resolved by using the reserved Linux
x86_64 host; it required no lockfile or dataset change.

## Demonstration clips (not dataset material; recorded 2026-11-06)

The clips used in the 5 November 2026 presentation are a small illustrative set, not
an evaluation set. **No number in this project is measured on them**, nothing here is
a performance claim, and they were never used for fitting, selection or thresholds.
Recorded for provenance per `AGENTS.md`, and to close the demo-set half of
[#109](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/109).

| Input | Origin | Terms | Role in the demo |
| --- | --- | --- | --- |
| Own-voice recording (`human_speech.wav`) | The owner's own consented recording of himself, converted to 16 kHz mono WAV | The owner's own voice; no third-party terms apply | The bona fide side |
| Text-to-speech clips | **Ondoku3** (<https://ondoku3.com>), an online text-to-speech service operated by Mr. Co., Ltd. Web service with no version identifier; used on or before 2026-11-05. Prompt text not recorded | Checked 2026-11-06; see "Ondoku3 terms" below. Use in a research presentation is expressly permitted. Produced on a **free** account, so a visible credit notice is required wherever the audio plays; `Voice by Ondoku3.com` was added to the deck on 2026-11-06, after the delivery | The spoof side |
| `synthetic_tts.wav`, `too_short.wav`, `digital_silence.wav`, `invalid.mp3` | Generated locally by `scripts/generate_demo_clips.py` from code in this repository (no external service): a synthesized speech-like clip, a 0.5 s clip, 3 s of digital zeros, and a minimal MP3 header | Repository code; none required | Invalid-input rejections (duration, silence, format) |

Observed behaviour on 5 November, **anecdotal and uncounted**: the Ondoku3 clips were
flagged spoof-like, which is the correct direction for synthetic speech. The number of
clips, the exact scores and the outcome for the own-voice clip were not recorded. This
is an impression from a live demonstration, not a measured detection rate on
contemporary text-to-speech, and it does not alter any locked result or the model
card's statement that no modern voice-cloning system was evaluated. The contrary
observation in [#103](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/103)
(two own-voice phone recordings flagged spoof-like) stands unchanged.

The clips themselves are not committed: `demo_clips/` is git-ignored, and the own-voice
recording is personal audio that the privacy rules in `AGENTS.md` keep out of Git.

### Ondoku3 terms, as they apply to this use

Read from the service's own pages on **2026-11-06**: the usage/licence article
(<https://ondoku3.com/en/post/terms-licence/>, page dated 22 July 2026) and the Terms
of Use (<https://ondoku3.com/en/terms/>). Summarised, not reproduced; the operator
reserves the right to change the terms without notice, so the access date above is part
of the record. This is a factual summary for provenance, **not legal advice**, and the
owner is the party who accepted these terms.

**The use is expressly permitted.** The licence article lists, among permitted uses,
use of Ondoku audio in lectures and research presentations, and using Ondoku audio in a
presentation one gives oneself. A graduation-project demonstration is that. None of the
Business-Plan-only purposes in Terms of Use Article 12 is engaged: no audio was produced
on commission, nothing was embedded in a product, no content whose main component is the
audio was distributed, and there was no broadcast use.

**One condition attaches, and it is the open point.** For free-account use, Ondoku
requires a credit notice visible to the audience wherever the audio is played. Terms of
Use Article 13 paragraph 1 triggers that duty on disclosing the audio to a third party,
expressly including playing it in a facility that third parties enter - which is what a
presentation room is. The duty falls away only if the clips were generated on a paid
account (Article 13 paragraph 1 item 1). The licence article gives accepted wordings such
as `Audio: Ondoku` or `Voice by Ondoku3.com`.

**Account and credit, resolved 2026-11-06.** The clips were generated on a **free**
Ondoku3 account (owner), so the credit condition applied.

- **The delivered deck carried no credit notice.** Verified by searching
  [`presentation.html`](presentation.html) and
  [`presentation-outline.md`](presentation-outline.md) at the delivered revision: the
  only attribution either file contained was the ASVspoof ODC-By notice. So the
  condition was **not met on the slide** at the 5 November delivery. Whether the owner
  credited Ondoku aloud, or on screen outside the deck, is not recorded and is not
  claimed here either way.
- **Fixed for reuse on 2026-11-06:** `Voice by Ondoku3.com` now appears as visible text
  on slide 10, the slide on which the clips play, and the outline records that it must
  stay while these clips are used. The line was added after the delivery, not before -
  the deck file therefore differs from what the audience saw, in this one respect.
- The obligation is continuing, not one-off: it attaches wherever and whenever the audio
  plays. Any recording of the talk, any re-showing of the deck and any reuse of the clips
  needs the notice. If the clips are replaced, update or drop the line to match.

> **Still open, owner only** ([#109](https://github.com/mohamadar77/ai-voice-deepfake-detector/issues/109)): the clip count and what the own-voice
> clip scored, and who authored the prompt text entered into Ondoku3 (copyright in the
> generated audio follows the input text, Terms of Use Article 14 paragraph 1).

**Copyright in the generated audio follows the input text** (Terms of Use Article 14
paragraph 1): it belongs to the copyright holder of the text that was entered, and
Article 14 paragraph 4 requires prior permission where that text is someone else's. The
prompt text was not recorded, so this is a second small provenance gap - immaterial if
the owner typed his own sentences, which is the likely case, and worth one line to
confirm.

**Why nothing further is engaged.** The clips were never redistributed: `demo_clips/` is
git-ignored, no clip is committed, and none was published, so the third-party
distribution duties in Article 13 paragraph 2 do not arise. The project also makes no
claim that the synthetic audio is anyone's own recording - it is labelled synthetic
throughout - which is the relevant prohibited act in the licence article. The terms say
nothing about using generated audio as machine-learning input; in this project the clips
were demonstration inputs only and were never training, development or evaluation data,
so the question does not arise here. It would need checking before any future use of
such audio as data.

## Artifact policy

Audio, extracted features, checkpoints, prediction files, SQLite catalogs and
uploaded recordings remain ignored/local. Commit the schema, small approved
summaries, checksums without restricted paths, and reproducibility metadata. Do not
commit credentials or `.env` files.

## History — G0 feasibility attempt (6 October 2026, superseded)

The following was recorded on 6 October 2026 on the macOS planning machine, before a
Linux x86_64 host was reserved. It is kept for provenance; the blocker it describes
is resolved (see `docs/environment.md` and the G0 exit evidence above).

- Local `data/` contained documentation only; no ASVspoof audio or protocol files
  were present.
- Workspace volume: approximately 520 GiB available at the time of inspection.
- Shell Python: 3.14.6. The project requires Python 3.12.
- uv installed: 0.12.0. Python 3.12.13 was downloaded into
  `/tmp/voice-detector-python` for the G0 attempt.
- `uv sync --frozen --all-groups` was blocked on that x86_64 macOS environment
  because the locked PyTorch resolution has no compatible x86_64 macOS wheel. Treated
  as unresolved until rechecked on the intended machine — which it now has been.
- No dataset, model, checkpoint or evaluation prediction was downloaded or inspected
  during that G0 task.
