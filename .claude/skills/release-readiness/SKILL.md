---
name: release-readiness
description: Check whether a software, model or research release is ready, with evidence for version, bundle hashes, model card, evaluation, reproducibility, packaging, privacy and claims, and give a verdict. Use when asked if a version can be released. Does not tag, publish or deploy.
---

# /release-readiness — can this be released?

Give a verdict that rests on evidence. Every open item is either met, waived by the owner
with a date, or a blocker. `AGENTS.md` is authoritative.

## When to use

- The user asks whether a version, model or research package can be released.
- Before the owner makes a release decision.

**Not for** a normal PR (`/pr-prepare`), or for doing the release.

## Read first

- `.claude/skills/shared/project-context.md`.
- "Release process" in `docs/repository-guide.md`.
- `TODO-Plan.md`: acceptance checklist, sign-off record of `v0.1.0`, waivers.
- `CHANGELOG.md`, `docs/model-card.md`, `docs/reproduction.md` and `configs/serving.yaml`.

## Steps

1. **Define the release:** version, exact commit, type, and what users get. The type
   decides which checks apply: **software**, **model** or **research**.
2. **List what changed** since the last tag, and compare it with the changelog. If
   preprocessing, scoring, a bundle or a threshold changed, it is a model release, however
   small the diff is.
3. **Run the frozen check** and compare the protected items in the shared context.
4. **Go through the table.** Give each row: met, not met, waived or not checked, with its
   evidence and commit.
5. **Use earlier reports** from `/reproducibility-audit`, `/docs-reconcile`,
   `/dataset-audit` or `/code-review` if they cover this commit. If one is missing and
   needed, name it as an open item; do not redo it here in a weaker form.
6. **Plan the way back:** how a user returns to the last version, and what cannot be undone.
7. **Give the verdict.**

| Area | Applies to | Evidence |
| --- | --- | --- |
| Version and notes | All | `pyproject.toml`, the package, API version and changelog agree; the tag is new |
| Commit | All | On `main`, clean; CI passed on this exact commit |
| Tests on the target | All | Full suite on the Linux host, same commit |
| CLI and API | All | Changed commands, flags or response fields are listed; breaking changes are named |
| Container | Software, model | `scripts/docker_smoke.sh` result on this commit; image platform |
| Dependencies | All | `uv.lock` matches; changes since the last release are reviewed |
| Bundle | Model | Bundle hash and threshold agree in the bundle, `configs/serving.yaml` and the model card; `serve --check` passes |
| Parity | Model | Served scores equal evaluation scores (`scripts/container_parity.py`) |
| Model card | Model, research | Accurate for this version; open items listed, or still marked DRAFT |
| Evaluation | Model, research | Own protocol and freeze record; counts, intervals, slices, false-positive rate |
| Baselines | Research | Fair comparison with an equal budget |
| Provenance | Model, research | Data, terms, experiment records; reproducibility status of each main result |
| Claims | All | No probability, authenticity, leaderboard or generalization claim beyond the evidence |
| Privacy and security | All | Uploads stay temporary, nothing sensitive in logs or files, open security issues |
| Documents | All | `docs/README.md` index, setup and reproduction steps are right for this version |
| Rights | All | Licence, attribution, and permission to share each file. The `v0.1.0` bundle stays private |

## Project constraints

- `v0.1.0` is final. A correction is a new version, never a moved tag or an edited record.
- A waiver is valid only with an owner, a date, a reason and its effect. You may propose
  one, never grant it. Waivers W1 to W3 belong to `v0.1.0` and do not carry over.
- A new model needs its own evaluation protocol. The locked 2019 LA evaluation cannot be
  used again to choose or approve it.

## Output

1. Verdict: **ready**, **ready with waivers** (list them) or **not ready**.
2. Blocking findings: evidence, and what would clear each.
3. Other findings.
4. Checklist with status and evidence.
5. Limits that the release notes must state.
6. Recommended decision, and the way back.

"Ready" needs every applicable row met. A row that was not checked blocks it.

## Boundaries

- Never create or move a tag, publish, push, upload, deploy, or change a version here.
  After the verdict, each of these needs the owner's yes.
- Do not update the sign-off record. Draft the entry for the owner.

## If something is missing

"Not checked" is a valid status and must be visible. If the only evidence is on a host or
in the archive, list the command for the owner and wait with the verdict.
