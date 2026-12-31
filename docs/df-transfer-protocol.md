# Protocol for the ASVspoof 2021 DF transfer test (Phase 2)

Declared 30 December 2026, before any DF audio was downloaded and before anything was
scored. The owner accepted the protocol choices on 24 December 2026, and on 30 December 2026
the two-grouping silence rule, the limits on investigating a failed wiring check (section 7)
and what "Not shown to carry over" changes (section 6). The settings the code
reads are [`../configs/phase2/evaluation_protocol.yaml`](../configs/phase2/evaluation_protocol.yaml);
where the two differ on what is computed, that file and the freeze record win. This
document fixes what is read, in which order, and what each result changes. The commands
are in [`reproduction.md`](reproduction.md), section 13.

This is a new protocol beside [`evaluation-protocol.md`](evaluation-protocol.md), which
covers the Phase 1 evaluation on ASVspoof 2019 LA. It changes nothing there: the Phase 1
results, models, thresholds and records stay as they are, whatever DF shows.

## 1. The question

Do the five frozen Phase 1 models, with their frozen thresholds, still tell real speech
from converted speech on data they have not been evaluated on? There is no training, no
tuning, no calibration and no threshold change. A bad result is a valid result. It would
not alone show the cause: published detectors also fail mainly on real VCC speech, and the
share of non-speech differs between it and 2019 speech [S1].

## 2. What is scored

- **Test set:** the `eval` subset of DF: 14,869 bona fide and 519,059 spoof trials from 93
  speakers [S1]. The `progress` and `hidden` subsets are left out.
- **Models:** `lr_baseline`, `cnn_clean_seed1`, `cnn_clean_seed2`, `cnn_augmented_seed1`
  and `cnn_augmented_seed2`, with the bundle hashes and thresholds of the Phase 1 freeze
  record. `eval-freeze --expect-candidates` compares every declared field with it.
- **Conditions:** `clean` (the DF file as released) and `silence_trim`, with the Phase 1
  parameters. `silence_trim` is a shortcut diagnostic, not a robustness claim.
- **Rows:** 533,928 trials x 2 conditions x 5 models, about 5.3 million.
- **Parity data:** the ASVspoof 2019 LA development rows are in the same manifest and are
  scored first. They are not part of the test.
- **Clip tags:** dataset, codec, vocoder, speaker, attack and source recording of every
  DF trial, computed from the released keys and file maps. Their SHA-256 is
  `b0b5e99a2a2f4244b833eea02b9fae174f19341fb59b866e13a24df8d9ded337`.

## 3. Independence

DF has three sources: ASVspoof 2019 LA evaluation recordings, VCC 2018 and VCC 2020
[S1][S3]. **The 2019 part is what Phase 1 was tested on, so it is not new evidence.** Only
the VCC part is, and it adds 26 speakers. Its attacks are voice conversion [S1], though
five VCC 2020 systems chain speech recognition with text-to-speech [S5]. It says nothing
about current generators.

DF is looked at once here. The stage C comparison in
[`multi-model-design.md`](multi-model-design.md) will be a second look. No Phase 1 model is
chosen, tuned or re-thresholded from these results, and any later training idea that they
prompt must say that DF informed it.

## 4. What is reported

Each slice gets EER, ROC AUC, macro F1, balanced accuracy, human false-positive rate,
synthetic detection rate, class counts and the confusion matrix at the frozen threshold,
and a 95% interval for EER.

**Primary endpoint:** EER on slice `vcc` under `clean`, per model. Everything else is
descriptive, unadjusted for the number of slices, and never called significant.

| Slice ID | Clips | Role |
| --- | --- | --- |
| `vcc` | sources VCC 2018 and VCC 2020 | **Primary**, on `clean` |
| `vcc2018`, `vcc2020` | one source | Descriptive |
| `la2019` | 2019 LA | Descriptive; reuses 2019 evaluation recordings |
| `la2019_unseen`, `la2019_known` | 2019 LA, fakes limited to A07-A15, A17, A18; to A16, A19 | Descriptive; unfamiliar attacks are kept separate, and every VCC attack is unfamiliar |
| `la2019_nocodec` | 2019 LA without codec | Wiring check (section 5) |
| `pooled` | everything | Official-style figure; mixed independent and reused |
| `codec_<name>` (9) | one codec, all sources | Descriptive |
| `vcc_codec_<name>` (9) | one codec, VCC only | Descriptive |
| `vocoder_<name>` (5) | fakes of one vocoder class, all bona fide | Descriptive |
| `vcc_vocoder_<name>` (4) | the same, VCC only (VCC has no waveform concatenation) | Descriptive |

There are no per-attack and no duration slices. Compare codecs on the `vcc_codec_` slices:
the all-source codec slices do not hold the same mix of 2019 and VCC recordings (bona fide
counts from 1,120 to 2,293), so a difference between them may come from the mix.

### Counts, computed from the keys before the freeze

`eval-freeze` prints the same counts under `preflight`; compare them with this table. A draw
is one of the 10,000 speaker resamples, counted when it holds one class only. Recordings are
resampled only where every clip has one (`-` otherwise), and no such slice has a one-class
recording draw. The counts sum to 3,665,950 rows per model and condition.

| Slice ID | Bona fide | Spoof | Speakers | One-class speaker draws | Recordings resampled | Clips without a recording |
| --- | --- | --- | --- | --- | --- | --- |
| `vcc` | 6,930 | 445,203 | 26 | 0 | 770 | 0 |
| `vcc2018` | 3,780 | 182,403 | 12 | 81 | 420 | 0 |
| `vcc2020` | 3,150 | 262,800 | 14 | 0 | 350 | 0 |
| `la2019` | 7,939 | 73,856 | 67 | 0 | - | 56,997 |
| `la2019_unseen` | 7,939 | 62,432 | 67 | 0 | - | 51,200 |
| `la2019_known` | 7,939 | 11,424 | 67 | 0 | - | 5,797 |
| `la2019_nocodec` | 386 | 3,453 | 63 | 0 | - | 2,695 |
| `pooled` | 14,869 | 519,059 | 93 | 0 | - | 56,997 |
| `codec_nocodec` | 1,156 | 52,920 | 89 | 0 | - | 2,695 |
| `codec_low_mp3` | 1,140 | 52,858 | 87 | 0 | - | 2,585 |
| `codec_high_mp3` | 1,135 | 52,940 | 85 | 0 | - | 2,700 |
| `codec_low_m4a` | 1,146 | 52,895 | 89 | 0 | - | 2,632 |
| `codec_high_m4a` | 1,120 | 52,950 | 86 | 0 | - | 2,685 |
| `codec_low_ogg` | 2,293 | 63,624 | 93 | 0 | - | 10,925 |
| `codec_high_ogg` | 2,293 | 63,624 | 93 | 0 | - | 10,925 |
| `codec_mp3m4a` | 2,293 | 63,624 | 93 | 0 | - | 10,925 |
| `codec_oggm4a` | 2,293 | 63,624 | 93 | 0 | - | 10,925 |
| `vcc_codec_nocodec` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_low_mp3` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_high_mp3` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_low_m4a` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_high_m4a` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_low_ogg` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_high_ogg` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_mp3m4a` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vcc_codec_oggm4a` | 770 | 49,467 | 26 | 0 | 770 | 0 |
| `vocoder_neural_vocoder_autoregressive` | 14,869 | 136,085 | 93 | 0 | - | 16,925 |
| `vocoder_neural_vocoder_nonautoregressive` | 14,869 | 115,540 | 93 | 0 | - | 5,740 |
| `vocoder_traditional_vocoder` | 14,869 | 232,594 | 93 | 0 | - | 28,535 |
| `vocoder_waveform_concatenation` | 14,869 | 5,797 | 93 | 0 | - | 5,797 |
| `vocoder_unknown` | 14,869 | 29,043 | 93 | 0 | 2,293 | 0 |
| `vcc_vocoder_neural_vocoder_autoregressive` | 6,930 | 119,160 | 26 | 0 | 770 | 0 |
| `vcc_vocoder_neural_vocoder_nonautoregressive` | 6,930 | 109,800 | 26 | 0 | 770 | 0 |
| `vcc_vocoder_traditional_vocoder` | 6,930 | 187,200 | 26 | 0 | 770 | 0 |
| `vcc_vocoder_unknown` | 6,930 | 29,043 | 26 | 0 | 770 | 0 |

### Intervals

10,000 resamples with seed 20261015, 95% percentile intervals.

- Speakers are resampled for every slice. The nine codec copies of a recording stay
  together, because they share a speaker. For converted speech the speaker is the target
  speaker.
- Voice conversion can spread one source recording over several speaker IDs, so where every
  clip of a slice links to a source recording, recordings are resampled as well. Every VCC
  trial links to one (770 recordings). 2019 text-to-speech trials do not, so slices that
  hold them are grouped by speaker only.
- **The interval read is the wider one**, per slice and model; a tie goes to speaker. Both
  are printed.
- A resample that holds one class only gives no EER. Percentiles are taken over the other
  draws, whose number the report gives. This does not happen on the primary slice; on
  `vcc2018` it happens in 81 of 10,000 speaker draws.

### Limits of these intervals

VCC fakes rest on 14 speakers (4 in VCC 2018), so the percentile intervals may be too
narrow. The 2019 no-codec slice of the wiring check has 386 bona fide and 3,453 spoof
trials, so it is noisier than the 2019 pooled figure it is compared with. A failure near the
5.0-point edge is read with that in mind.

## 5. Reading order, fixed in advance

1. **Integrity:** the record is `REPORTED`, parity passed, and every model and condition
   has 533,928 trials with the counts of section 2.
2. **Wiring check.** `eval-score` runs it after `clean`, before any report: the EER of
   `la2019_nocodec` must be within 5.0 points of the pooled Phase 1 evaluation EER of the
   same model, values compared unrounded. The targets are LR 21.53%, clean CNN seeds 7.45%
   and 6.18%, augmented seeds 10.74% and 6.94%. A failure marks the run as suspect
   (section 7). There is no clip-by-clip comparison with the locked Phase 1 predictions.
3. **Primary endpoint**, per model, both seeds side by side.
4. False alarms on real VCC speech and the detection rate, at the frozen thresholds.
5. `silence_trim` against `clean`.
6. The descriptive slices, `pooled` last.

## 6. What each result changes

Read on the deployed model, `cnn_augmented_seed1`; the other four are reported beside it.
Cut-offs apply to the 95% interval of section 4 (the wider one) of the `vcc` EER under
`clean`, compared unrounded. Test the rows in this order; the first that holds applies.

| Result | Rule | What changes |
| --- | --- | --- |
| No transfer | The upper bound is 50% or more, or the EER is 45% or more | The model card and README say the LA accuracy does not carry over to VCC, and the demo notice says not to rely on the score for converted voices. The planned order stands |
| Holds | The upper bound is 20% or less | The model card states the figure, limited to the VCC attacks. The planned order stands |
| Degrades | The lower bound is above 20% | The model card and README say the LA accuracy does not carry over to VCC. The planned order stands |
| Not shown to carry over | Neither of these: the interval straddles 20% | The model card states the figure and its interval; the model card and README say that the LA accuracy was not shown to carry over to VCC. The planned order stands |

20% is about where the weakest Phase 1 model sat on unseen attacks (LR, 19.9%).

Further rules, each independent of the table:

| Rule | What changes |
| --- | --- |
| False alarms: on `vcc` under `clean`, the deployed model flags more than 20% of real speech at its frozen threshold (point estimate) | The demo notice says the threshold does not carry over |
| Misses: on the same slice it detects under 50% of spoof | The demo notice says most converted voices can pass as human |
| Silence: on `vcc`, `silence_trim` is worse than `clean` for the deployed model, and the two intervals do not overlap **under speaker grouping and also under recording grouping** | Silence is recorded as implicated, and shortcut-robust training ([`research-backlog.md`](research-backlog.md), item 4) is put to the owner before WavLM |

The silence rule is strict, so a real effect can go unflagged: **no flag is not evidence of
no effect.**

The Phase 1 numbers, models and thresholds do not change in any case.

## 7. Failures

The 5.0-point tolerance and its targets never change after a failure.

After a failed wiring check the run is closed. The investigation may read the wiring
output, the keys and file maps, the clip tags, the manifest, the decoding and the label
mapping. **The `la2019_nocodec` slice is the only part of the failed store whose scores may
be read:** no VCC or other-slice score, and no clip-by-clip comparison with the locked
Phase 1 predictions. A further run needs the owner's approval, a documented cause, a
new freeze record and `--second-run-reason`.

Other failures, and how to continue a run, are in [`reproduction.md`](reproduction.md),
section 13. A deviation from this protocol is recorded, not silently replaced.

## 8. What is not claimed

- This is not a leaderboard result. The EER comes from this project's metric code, not the
  organisers' script, and no min t-DCF is reported.
- Scores are not probabilities. They do not prove authenticity, identify a speaker or
  verify a spoken claim.
- The 2019 part and the pooled figures are not new evidence.
- Nothing here describes generators newer than VCC 2020.

## Sources

[S1] [Liu et al., ASVspoof 2021 overview](https://arxiv.org/html/2210.02437v3).
[S3] [ASVspoof 2021 evaluation package](https://raw.githubusercontent.com/asvspoof-challenge/2021/main/eval-package/README.md).
[S5] [VCC 2020 overview](https://arxiv.org/abs/2008.12527), Table 2.
Data provenance, fingerprints and licences: [`data.md`](data.md).
