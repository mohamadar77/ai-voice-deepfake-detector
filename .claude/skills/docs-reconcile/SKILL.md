---
name: docs-reconcile
description: Compare documentation with the code, configuration records and project status, and propose minimal corrections. Use when documents may be outdated or disagree, after a merge that changes behavior, or before a release. Reports first; edits only after approval.
---

# /docs-reconcile — make the documents agree with the evidence

Find statements that are wrong, outdated or in conflict, and propose the smallest
correction in the document that owns the subject. `AGENTS.md` is authoritative.

## When to use

- After a change that affects commands, behavior, interfaces or status.
- When two documents disagree, or a document disagrees with the code.
- Before a release or a hand-over.

**Not for** writing new documentation, judging a result (`/reproducibility-audit`), or
updating the one document that belongs to your current change. Just do that one.

## Read first

- `.claude/skills/shared/project-context.md`.
- `docs/README.md`: who owns what, what is a record, and what is not an authority.
- The documents in scope. For status: `TODO-Plan.md` and `docs/roadmap.md`.

## Steps

1. **Set the scope:** a change, a subject or a document. Check the whole set only when
   asked.
2. **List the claims that can be checked:** commands, flags, paths, defaults, counts,
   hashes, versions, dates, status, links.
3. **Check each claim** against its evidence, in this order: record or code, then the
   owning document, then the others. For commands, use `src/voice_detector/cli.py` or
   `--help`.
4. **Classify each difference:** outdated, contradictory, duplicated, missing, unproven,
   or historical and correct for its date.
5. **Decide which side is wrong.** Sometimes it is the code. If a document states a
   decision that the code does not follow, report it as a defect and do not reword it.
6. **Check status claims.** An item is done only if its output exists and meets its
   criteria. Check the linked issue or PR where it matters.
7. **Check links and references**, including section anchors.
8. **Propose the edits**, one per file, smallest first, and wait for approval.
9. **After approval**, edit, check the links again, and show the diff.

## Project constraints

- `TODO-Plan.md` is the only status tracker. Do not add a checklist anywhere else.
- Never edit the proposal, `docs/archive/`, a frozen record, or a dated decision. Add a
  dated note next to a decision that no longer holds.
- Measured numbers have one source. Correct the copy, never the source, and give both
  values. `configs/deployed_model_summary.yaml` is copied from
  `docs/evaluation-results-g2.md`, and `tests/test_ui.py` pins it.
- `docs/research-backlog.md` holds proposals. Do not turn one into a plan or a milestone.
- If ownership changes, or a document is added, update `docs/README.md`.
- User-visible changes belong in `CHANGELOG.md`, which does not track status.

## Output

1. Scope, commit, and the documents checked.
2. Difference table: place, claim, evidence, type, priority, which side is wrong.
3. Proposed edits by file, with the old and new wording.
4. What was checked and is correct, in one line.
5. Questions that only the owner can answer.

## Boundaries

- Report and propose first. Edit only what the user approved.
- Do not decide status, waive an item or close an issue. Bring the evidence.
- Keep corrections factual. Do not restructure or restyle a document on the way.

## If evidence is missing

Write "unproven", not "wrong". If neither side can be checked from this checkout, for
example because the evidence is on a host, say what would settle it.
