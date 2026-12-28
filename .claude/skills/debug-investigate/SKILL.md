---
name: debug-investigate
description: Find the root cause of a bug or unexpected result with evidence before proposing a fix. Use for errors, wrong scores, flaky behavior or results that changed without an obvious reason. Investigates only; for a failed GitHub Actions run start with ci-triage.
---

# /debug-investigate — find the cause before the fix

Explain a failure with evidence, then propose the smallest safe fix and a test that would
have caught it. `AGENTS.md` is authoritative.

## When to use

- An error, crash or wrong output whose cause is not obvious.
- A score, metric or timing that changed without a known reason.
- Behavior that differs between machines, or between training, evaluation and serving.

**Not for** an obvious typo or a clear one-line fix: just fix it, if asked. For a failed CI
run, start with `/ci-triage`.

## Read first

- `.claude/skills/shared/project-context.md`.
- The full error or log, from its first line.
- Open issues with the same symptom: it may be known.
- Recent commits that touch the code on the path.

## Steps

1. **State the problem:** expected, actual, since when, how often, and on which commit and
   machine.
2. **Reproduce it** with the smallest input. Prefer synthetic audio and the fixtures in
   `tests/`. If you cannot reproduce it, say so and go on from the evidence.
3. **Trace the path** from the input to the symptom, using the graph for callers. Find the
   first point where a value is wrong. The place that raises the error is often later.
4. **Write two or more explanations** that fit the facts. For each: what else must be
   true, and one check that would rule it out.
5. **Run the check that separates them best.** Change one thing at a time, and write down
   results that do not fit.
6. **Confirm the cause.** It must explain every symptom, and switching it off must remove
   the failure. Otherwise it is still a hypothesis.
7. **Look for the same fault elsewhere**, and for results it may already have affected.
8. **Propose the smallest fix**, its risks, and a regression test that fails now.

## Project constraints

- For a wrong score, check in this order: sample rate and channels, amplitude, windows and
  padding, feature normalization, score direction, aggregation, threshold. Compare
  training, evaluation and serving at each step.
- For a wrong metric, look for leakage, class mix-ups, window-level instead of clip-level
  scoring, and stale caches.
- Do not debug with evaluation audio or locked predictions.
- A fault that affected a published result is P0. Report it at once. The record stays as
  it is; the correction is a dated note.
- Tests that need PyTorch are skipped on an Intel Mac. A skipped test is not evidence.
- Put temporary scripts and output outside the repository, and remove any debug print.

## Output

1. Problem, and how to reproduce it.
2. Root cause with evidence (`file:line`, output), or the remaining hypotheses in order.
3. Confidence: **confirmed**, **likely** or **unknown**, and what would raise it.
4. What was ruled out, and how.
5. What else it affects, including earlier results.
6. Proposed fix, regression risks, and the test.
7. Open questions.

## Boundaries

- Do not change project files while investigating, unless the user already asked for the
  fix. A temporary change to test an idea goes in a scratch copy or worktree.
- Recommend `/consult` first when the fix changes an interface, shared preprocessing or
  scoring, a stored format or a research method.
- Do not stop processes, delete caches or change a host without approval.

## If you cannot find it

Stop after the useful checks are used up. Report what is known, what is ruled out, and the
one measurement that would help most. Do not present a workaround as a root cause.
