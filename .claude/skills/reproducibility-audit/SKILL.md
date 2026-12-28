---
name: reproducibility-audit
description: Trace a reported ML result back to its commit, data, configuration, seeds, model bundle and metric code, and judge whether it can be reproduced. Use before publishing or citing a result, after an important run, or when asked if a number can be repeated. Read-only; does not rerun experiments.
---

# /reproducibility-audit — can this result be traced and repeated?

Judge each reported result by its evidence, not by how well it is described. `AGENTS.md`
is authoritative.

## When to use

- Before a result goes into a report, a paper, a model card or a release.
- After an important run, while missing information can still be recovered.
- When someone asks whether a number can be repeated.

**Not for** running the experiment again (`/experiment-run`, Reproduce mode), auditing the
data itself (`/dataset-audit`), or general documentation checks (`/docs-reconcile`).

## Read first

- `.claude/skills/shared/project-context.md`.
- The document that reports the result, and the records it cites.
- "Reproducibility records" and the verification status in `docs/reproduction.md`.
- `docs/evaluation-protocol.md` section 10, for known deviations.
- For Phase 1: `reports/evaluation_freeze_g2.json`, `docs/evaluation-results-g2.md`,
  `docs/model-card.md`, and the sign-off record in `TODO-Plan.md`.

## Steps

1. **List the results** in scope, each with its exact value and where it is stated.
2. **Trace each one** through the chain below. For each link, record the evidence and
   whether you checked it or only read about it.
3. **Compare the copies.** The same number, hash or threshold must agree everywhere.
4. **Recompute what is cheap and allowed:** file hashes, configuration hashes, or a metric
   from development predictions. Run the shared frozen check for Phase 1.
5. **Look for silent differences:** changed preprocessing or metric versions, dependency
   updates, uncommitted code, a deviation that no record mentions.
6. **Give a verdict for each result**, then list what is missing and whether it can still
   be recovered.

| Link | Evidence |
| --- | --- |
| Code | Commit exists and is reachable; tracked files were clean |
| Data | Manifest hash, role-bearing or role-free (they differ); reservation record |
| Configuration | Hashes in the record equal the files at that commit |
| Preprocessing and metrics | Recorded versions equal the constants in the code |
| Model | Bundle hash equals the freeze record, `configs/serving.yaml` and the model card |
| Randomness | Seeds for training, augmentation, probes and bootstrap |
| Environment | `uv.lock` at that commit; Python, library and ffmpeg versions; hardware |
| Selection and threshold | Which data chose them, under which rule, and when |
| Metric | Clip-level scores, one per clip; score direction; interval method and seed |
| Serving | The service uses the same bundle, threshold and preprocessing |
| Deviations | Each is dated and says what it affects |

## Verdict

| Status | Meaning |
| --- | --- |
| **Fully reproducible** | Everything needed exists and was checked, **and** a rerun has reproduced the result within a stated tolerance |
| **Partially reproducible** | Traceable, but some evidence is missing, was not checked, or no rerun is recorded |
| **Not reproducible** | Critical information or files are missing or contradict each other |

Say which link limits the verdict. A complete record without a rerun is "partially
reproducible". Exact and approximate repetition are different: give the difference.

## Project constraints

- Many Phase 1 files are outside Git. If you cannot reach the archive, its contents are
  "reported", not "verified".
- The four original CNN run records lack a manifest hash, versions and hardware. That gap
  is known; do not fill it with a guess.
- The deployed model was chosen after the locked report had been read. Report this
  whenever you describe how it was selected.
- A repeat on other hardware may differ slightly. `docs/reproduction.md` has a measured
  example for the threshold.

## Output

1. Verdict for each result, with the limiting link.
2. Trace table: link, evidence, verified or reported, problem.
3. Differences between copies, with both values and places.
4. Missing information: recoverable or lost, and how.
5. Findings P0 to P3, with a remedy for each.
6. The commands that would settle the open points, with cost, for approval.

## Boundaries

- Read-only. Never correct a record, hash or reported number: propose a dated note.
- Never rerun training, scoring or bootstrap from here, and never open locked predictions.
- Comparing a new run with a historical one needs the user's authorization if it involves
  evaluation data.

## If something is missing

Name the file or value and where it should be. Absence in Git does not mean that it does
not exist: ask before you call it lost.
