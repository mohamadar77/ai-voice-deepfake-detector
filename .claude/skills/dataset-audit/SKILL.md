---
name: dataset-audit
description: Read-only audit of a dataset's provenance, manifest, checksums, partitions, speaker or source leakage, class balance and shortcut cues such as silence and duration. Use before training on or evaluating with a dataset, when adding one, or when a result looks too good. Does not change data.
---

# /dataset-audit — can this data support the claim?

Find problems in the data that could make an experiment invalid. `AGENTS.md` is
authoritative; `docs/data.md` owns the dataset facts.

## When to use

- Before a new dataset, partition or manifest is used.
- Before an experiment whose result depends on a property of the data.
- When a result looks too good, or differs sharply between attacks or speakers.

**Not for** designing an experiment (`/experiment-design`), tracing a published result
(`/reproducibility-audit`), or repairing data.

## Read first

- `.claude/skills/shared/project-context.md`.
- `docs/data.md`: provenance, exclusions, data contract, development reservation.
- `reports/data_exploration.md`, `reports/data_exploration.json` and
  `reports/data_exclusions.md`: what is already measured.
- `src/voice_detector/manifest.py`, `src/voice_detector/reservation.py` and
  `src/voice_detector/sql/catalog_counts.sql`.

## Steps

1. **Set the scope:** which dataset, which partitions, and the claim it must support.
   Choose the checks below that matter for that claim, and say which you leave out.
2. **Start from existing evidence.** Cite it with its commit and date. Measure again only
   what is missing or out of date.
3. **Find out what is reachable.** The dataset and manifest are usually on the Linux host,
   not on the laptop. If they are missing, audit the committed evidence, then list the
   exact commands for the owner to run. Do not report those checks as done.
4. **Run the checks** that apply.
5. **Rank the findings** and give a verdict for the stated claim.

| Check | What to establish |
| --- | --- |
| Provenance and terms | Release, source, licence, attribution, whether the use is allowed |
| Manifest | Matches the data contract, unique clip IDs, the hash equals the recorded one |
| Integrity | Files exist, checksums match, unreadable or suspicious clips |
| Duplicates | Identical checksums. Re-encoded copies need another method: say if not checked |
| Partitions | Official split kept, no clip in two splits, development roles match the frozen record |
| Leakage | Speakers, source recordings and derived clips that cross a split |
| Balance | Clips and speakers per class, attack and role; speakers with only one class |
| Audio | Sample rate, channels, duration, level, silence, codec, by class **and** by attack |
| Shortcuts | Whether simple cues alone separate the classes |
| Versioning | The same rows can be rebuilt from recorded inputs |
| Privacy | Personal voices, consent, and IDs that must not be published |

## Project constraints

- Audit evaluation data by counts, manifest fields and checksums only. Do not decode
  evaluation audio, measure its features or look at its scores.
- Compare speakers across all splits. A null `source_id` means unknown, not "no overlap":
  LA has none, and `docs/data.md` explains why.
- Silence and duration already separate some attacks (A01, A03, A04) in this dataset.
  Always report these cues per attack: the pooled number hides them.
- A shortcut in the data shows what a model *could* use. It does not show that a model
  uses it; that needs a separate test on development audio.
- Open the catalog read-only: `sqlite3 "file:<path>/manifest.sqlite?mode=ro"`. The table is
  `clips`.
- `explore-data --stage report` scores the `select` role, and later runs need
  `--rerun-reason`. That is a counted use of development data: ask first.
- Fit any audit model, scaler or statistic on training data only.

## Output

1. Scope, claim and verdict: **fit for this use**, **fit with limits**, **not fit**, or
   **cannot tell yet**.
2. Inventory: clips, speakers and classes per split.
3. Each check: result, evidence (command, file or query), and commit. Mark checks not run.
4. Leakage and shortcut assessment, by attack.
5. Findings P0 to P3, each with its effect on the claim and a proposed remedy.
6. Limits, and the commands that repeat the audit.

## Boundaries

- Read-only. Never edit, move, delete or re-split data, and never run
  `reserve-development --force` or rebuild a manifest over an existing one.
- Changing partitions, manifests or exclusions needs its own approval and a dated record.
  Historical membership is never changed.
- Downloading a dataset needs approval of its source, terms and size.

## If something is missing

A check that could not run is "not checked", never "passed". If a hash differs, stop and
report both values before drawing any other conclusion from that data.
