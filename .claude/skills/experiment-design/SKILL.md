---
name: experiment-design
description: Write a testable, reproducible protocol for an ML experiment before anything runs - hypothesis, data, leakage controls, baselines, ablations, metrics, selection, threshold and stopping rules, seeds and budget. Use when proposing a new model, feature, training method or robustness study. Does not train or evaluate.
---

# /experiment-design — decide the rules before seeing results

Write a protocol that can prove the idea wrong, and that someone else can run.
`AGENTS.md` is authoritative.

## When to use

- A new model, feature, augmentation, training method or robustness study.
- A question that needs a new comparison or a new test set.

**Not for** software design (`/consult`), running anything (`/experiment-run`), or
describing results that already exist.

## Read first

- `.claude/skills/shared/project-context.md`.
- `docs/research-backlog.md`: is the question already there, and with what conditions?
  Its gates are proposed; do not treat them as approved or add new ones.
- `docs/pre-tuning-protocol.md` and `configs/pre_tuning_protocol.yaml`: the pattern for
  rules declared in advance.
- `configs/cnn_study.yaml`, `configs/silence/`, and `docs/data.md`.
- Earlier results on the same question, including failed ones, and drafts in `artifacts/`.

## Steps

1. **Ask one question.** Write the hypothesis, the result that would disprove it, and what
   is learned either way. If no result could disprove it, rewrite it.
2. **Choose the data.** For each choice in the protocol, name the partition and role that
   may be used. If the data is unaudited for this use, recommend `/dataset-audit`.
3. **Control leakage and shortcuts.** Say how speakers, sources and derived clips stay in
   their split, and how you would notice a model that uses silence or duration.
4. **Choose comparisons.** At least one simple baseline and the current model, trained
   and tuned with an equal budget. Each ablation changes one thing.
5. **Fix the rules now:** primary metric, secondary metrics, slices, model selection,
   tie-break, threshold rule, stopping rule, exclusions, and what counts as success.
6. **Plan for variance.** List the seeds, how the spread is reported, and the interval
   method. State the smallest difference that would matter, and whether the number of
   seeds and speakers can show it.
7. **Set the budget.** Estimate time, memory and disk from a recorded run or a pilot. Say
   when to stop early.
8. **List the outputs:** run records, bundles, predictions, logs and where they go.
9. **Check it can run.** Name the existing command for each stage. If there is none, that
   code comes first, through `/consult`.
10. **Save the draft** if the user wants a file, and present it for approval.

## Project constraints

- Split roles: fit on training data; select on `dev_select`; set thresholds or
  calibration on `dev_threshold`. Never use the locked 2019 LA evaluation, and never
  choose a setting because of a locked result.
- Every test set, including a new one, needs its own declared protocol and freeze record.
- Development gains do not show generalization. State what the design cannot show.
- Repeated looks at `dev_select` weaken it. Record how often it has been used.
- Deal with the silence and duration shortcut explicitly: a silence-only or duration-only
  baseline, a condition that removes or equalizes the cue, and results per attack.
- A new front-end or preprocessing step gets a new version. Existing versions, the
  `Scorer` interface and the score direction do not change.
- Outputs are scores unless calibration is part of the protocol.
- Externally pretrained models are a separate setting. Label them so.

## Output

One specification, `DRAFT` until the user approves it:

```text
Title, version, date, author, status (DRAFT | APPROVED by <who> on <date>)
1  Question, hypothesis, and the result that disproves it
2  Why it matters, and the expected contribution
3  Data, partitions and roles; what is off limits
4  Leakage and shortcut controls
5  Models, baselines and ablations; equal budgets
6  Metrics, slices, seeds, intervals and the smallest difference that matters
7  Selection, tie-break, threshold and stopping rules
8  Success, failure and inconclusive: what each would lead to
9  Compute, time and storage budget
10 Commands, configuration, outputs and run records
11 Risks, limits and what this cannot show
12 Effect on frozen Phase 1 evidence (expected: none)
```

Draft: `artifacts/experiments/<name>/spec.md`. After approval, its settings go in
`configs/<topic>/<name>.yaml`, the prose in `docs/<name>-protocol.md`, and the decision as
a dated entry in `docs/architecture-and-delivery-plan.md`. Scale the length to the
experiment: write "not applicable" with a reason instead of filling a section.

## Boundaries

- Never start training, scoring or a download from this skill. A small pilot also needs
  approval.
- Approval of the protocol does not approve the code or the run.
- After a result has been seen, changing a rule is a deviation: record it with a date and
  a reason, and keep the original.

## If something is unclear

Mark open choices as open, with your recommendation. If the budget cannot support the
claim, say so and offer a smaller claim. If the design needs the locked evaluation, stop
and use the rule in the shared context.
