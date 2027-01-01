---
name: ci-triage
description: Diagnose a failed GitHub Actions run and separate code defects from dependency, environment, resource, flaky-test and infrastructure problems. Use when CI is red, a check fails on a PR, or CI and local results differ. Reads logs only; does not rerun, edit or push.
---

# /ci-triage — why is CI red?

Find the failing step, its cause, and the smallest correction. `AGENTS.md` is
authoritative.

## When to use

- A run failed or was cancelled, or a PR check is red.
- CI and a local run disagree.

**Not for** bugs seen outside CI (`/debug-investigate`), or for improving the pipeline:
CI hardening is tracked in issues #15 to #29.

## Read first

- `.claude/skills/shared/project-context.md`.
- `.github/workflows/ci.yml`: one job on Ubuntu, on pull requests, pushes to `main` and
  `v*` tags, and manual dispatch. It installs ffmpeg, runs `uv sync --frozen --all-groups`, `ruff check`
  and `pytest`, without data, GPU or a model bundle, then publishes a "Test Results" check
  and the `pytest-test-reports` artifact (JUnit XML and HTML).
- "Continuous integration" in `docs/repository-guide.md`.

## Steps

1. **Find the run:** `gh run list --branch <branch> --limit 10`, then
   `gh run view <id> --json conclusion,event,headSha,jobs`. Check that its commit is the
   one you mean.
2. **Read the failure:** `gh run view <id> --log-failed`. Start at the first error. Note
   the job, the step, the test and the message.
3. **Find the last good run** on the same branch or on `main`, and list what changed:
   `git diff <good>..<bad> --stat`. Include `uv.lock`, `pyproject.toml` and the workflow.
   If nothing relevant changed, compare the runner image and action versions in the logs.
4. **Classify it** with the table. Name the evidence, not the impression.
5. **Reproduce it** if you can: the single test, on the same commit, with the locked
   environment. On an Intel Mac, tests that need PyTorch only run in CI.
6. **Recommend one correction**, and how to verify it.
7. **Say if CI missed something** that it should have caught.

| Class | Evidence that supports it |
| --- | --- |
| Code defect | Fails every time on this commit, passes on the parent, the trace leads to the change |
| Wrong or outdated test | The behavior changed on purpose, and the test states the old behavior |
| Dependency | The install step fails, or a version differs from the last good run |
| Environment | Depends on the operating system, a system library, locale, time or path |
| Order or concurrency | Fails only in a full run, or only in some orders |
| Resources | Out of memory or disk, a timeout, a killed process |
| Flaky test | The **same commit** has both passed and failed, with no change in dependencies |
| Infrastructure | Checkout, cache, network or service error before project code runs |

Lint failures need no triage: give the rule, the file and the fix.

## Project constraints

- CI stays free of data, secrets, GPU and private bundles. Do not suggest adding them.
- Do not suggest skipping, loosening or deleting a test to get a green run. If a test is
  wrong, explain why.
- A lockfile change is a dependency change. If it can alter features or scores, it is
  Governed work: recommend `/consult`.

## Output

1. Summary: run, commit, job, step and first error.
2. Class, and confidence: confirmed, likely or unknown.
3. Evidence: log lines, and the comparison with the last good run.
4. Impact: what is blocked, and whether `main` is affected.
5. Recommended correction, and who or what must act.
6. How to verify it, and any gap in CI coverage.

## Boundaries

- Reading runs and logs is free. Rerunning a job, editing a workflow, pushing or
  commenting each needs the user's yes.
- Quote only the log lines you need, without tokens or private paths.

## If the evidence is not enough

If logs have expired or are cut off, say so. A single failure is not proof of a flaky
test: call it "unknown", and ask to rerun the same commit. If `gh` is not signed in, ask
for the log.
