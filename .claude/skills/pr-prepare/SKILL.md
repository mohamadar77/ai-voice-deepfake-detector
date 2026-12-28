---
name: pr-prepare
description: Inspect a branch's full diff and write an accurate pull request title and description with scope, verification evidence, risks and review focus. Use when work is ready for a PR or the user asks for PR text. Does not commit, push, open or merge.
---

# /pr-prepare — a PR a reviewer can trust

Check that the branch contains what it should, then write the PR text from evidence.
`AGENTS.md` is authoritative.

## When to use

- A branch is finished, and the user wants a PR or its text.
- An open PR's description no longer matches its diff.

**Not for** finding bugs (`/code-review`) or for a release (`/release-readiness`).

## Read first

- `.claude/skills/shared/project-context.md`.
- `.github/PULL_REQUEST_TEMPLATE.md`: the text must follow it.
- "Pull request expectations" and "Branch and commit workflow" in `CONTRIBUTING.md`.
- The issue, and the design that was approved, if there is one.

## Steps

1. **Get the real diff.** Fetch, then `git log --oneline origin/main..HEAD` and
   `git diff origin/main...HEAD`. Local `main` may be old. Read all of it, and list
   uncommitted and untracked files separately.
2. **Compare it with the intended scope.** List unrelated changes, leftovers, debug code
   and anything missing.
3. **Look for what must not be there:** audio, caches, checkpoints, prediction stores,
   databases, secrets, `.env`, private paths, clip or speaker IDs, large files.
4. **Check frozen evidence:** `python3 .claude/skills/shared/check_frozen.py`, and look at
   the diff for the other items in the shared context.
5. **Collect the verification.** For each check: the command, the result, the commit and
   the machine. Run `ruff` and the focused tests if they have not run on this commit. For
   CI: `gh pr checks <number>` or `gh run list --commit <sha>`.
6. **Check the rest:** documents that own the changed behavior, `CHANGELOG.md`, tests for
   new behavior, readers of a changed interface or format.
7. **Write the PR**, and present it with anything that should be fixed first.

## Project constraints

- Tick a box in the template only if it is true. Leave the others open and explain.
- "Tests passed" needs the command, the commit and the counts. Name skipped tests: on an
  Intel Mac those that need PyTorch are skipped, so CI is the evidence for them.
- If a score, threshold, protocol, bundle or record is affected, say so first.
- Use `Closes #n` only if the PR completes the issue; otherwise `Part of #n`.
- Do not describe a development result as generalization, or a score as a probability.

## Output

1. **Ready or not**, with what blocks it.
2. Title: conventional and imperative, such as `fix(eval): refuse an empty slice`.
3. Description, in the repository's template:
   - what changed and why, and the design decisions behind it;
   - checks that ran, with results, and checks that did not, with reasons;
   - effect on data, model, evaluation and serving;
   - risks, known limits and follow-ups;
   - where the reviewer should look first.
4. Unrelated or uncommitted files that you found.

## Boundaries

- Do not commit, push, open, edit or merge a PR unless the user asked for that action.
  "Prepare a PR" means the text; if it is not clear whether to open it, ask.
- When asked to commit, stage named files only, and follow the owner's commit rules.
- Never remove unrelated work from the branch. Report it.

## If something is missing

A check without evidence is listed under "not run". If the purpose of a change is unclear
from the diff, the issue and the conversation, ask; do not invent a reason.
