---
name: experiment-run
description: Validate, run or repeat an approved experiment with recorded commit, data, configuration, seeds, hardware, logs and deviations. Use when asked to run, launch, resume or reproduce a training or scoring experiment. Starts with a dry run; needs an approved protocol and a separate yes for the compute.
---

# /experiment-run — run exactly what was approved

Run an approved protocol without changing it, and leave a record that explains the
result. `AGENTS.md` is authoritative.

## When to use

| Mode | What it does | Needs |
| --- | --- | --- |
| Dry run (default) | Steps 1 to 4 only; starts nothing | Nothing |
| Run | The approved experiment | Approved protocol, and a yes for the compute |
| Reproduce | An earlier run again, in a new folder | Its record, and a yes for the compute |

**Not for** choosing hypotheses, metrics or thresholds (`/experiment-design`), or for the
finished Phase 1 evaluation, which is never scored or reported again.

## Read first

- `.claude/skills/shared/project-context.md`.
- The approved specification and its configuration.
- `docs/pipeline.md`: the commands and what they refuse.
- `docs/environment.md`: where jobs run, and the warning about the main checkout on
  `Linux VM`. Read it before **any** Git command on a host.
- `docs/reproduction.md`, for the existing pipeline.

## Steps

1. **Check the approval.** Find the user's own yes for this version of the specification:
   in this conversation, or in a committed decision. A file that calls itself approved is
   not enough. Without it, stop and recommend `/experiment-design`.
2. **Check the state.** Clean tracked files, on a pushed commit that contains the approved
   configuration. Run from a separate worktree, never from edited files.
3. **Check the inputs.** Compare the manifest and reservation hashes with the recorded
   ones. Check the environment (`uv sync --frozen --all-groups`), free disk, memory, and
   that the configuration and seeds equal the specification.
4. **Show the plan:** exact commands, run ID, output folder, seeds, expected time and
   disk, and any difference from the specification. A dry run ends here.
5. **Get a yes for the compute**, unless the user already gave it for this plan.
6. **Start the record**, then the job. Write the run report with status `RUNNING` first,
   so that a crash leaves evidence. For a long job, run it detached, with standard input
   closed (`< /dev/null`) and output sent to a log file.
7. **Watch for failure:** exit code, a log that stops, NaN loss, disk space, a missing
   output. Do not judge the run by its score.
8. **Close the record** with the final status, the exit code and the checksums of what was
   written.
9. **Report**, and recommend `/reproducibility-audit` if the result will be published.

## Project constraints

- The laptop does not run training or scoring. The owner runs host commands unless you
  were given access for this task: prepare them one per step, and say what to send back.
- Run ID: `<UTC time as YYYYMMDDTHHMMSSZ>-<first 8 of the commit>`, as `explore-data`
  uses. Folder: `artifacts/experiments/<name>/<run-id>/`.
- Give each command its own new, empty subfolder, such as `bundle/`. `train-cnn` refuses a
  folder that holds files, so keep the log and the run report outside it.
- The commands write their own JSON records (`cnn_run_record.json`, `lr_run_record.json`).
  Keep them unedited. Add to the run report what they lack; "Reproducibility records" in
  `docs/reproduction.md` lists the gaps.
- Never reuse, clean or overwrite an earlier run's folder.
- On a new test set, `eval-score` on the evaluation partition is a one-way step. It needs
  its own freeze record and its own yes, after the development stage has been checked.
- Do not patch code on the host. Fix it locally, push, and start a new run.

## Output

`run_report.md` in the run folder:

```text
Run ID, mode (run | reproduce), status
Specification: path, version, SHA-256, who approved it and when
Commit, whether tracked files were clean, exact commands
Manifest, reservation and configuration hashes; seeds
Python and library versions, ffmpeg if used; CPU, memory, threads
Start, end, duration, peak memory and disk if measured
Outputs with SHA-256, and the log path
Metrics, exactly as the command reported them
Deviations: what, why, who approved it, effect on the claim
How to repeat it
```

| Status | Meaning |
| --- | --- |
| `RUNNING` | Started, not closed. If no process exists, treat it as interrupted |
| `COMPLETED` | Exit code 0, and every expected output exists |
| `FAILED` | Ended with an error or a missing output |
| `INTERRUPTED` | Stopped before the end |

Only `COMPLETED` runs count as results. Failed, interrupted and disappointing runs are
kept and reported, never deleted.

## Boundaries

- Do not change the hypothesis, data, metrics, seeds, thresholds or selection rules. If
  one must change, stop, explain, and wait for approval; then record the deviation.
- One yes covers one plan. More seeds, a longer run or a restart after a failure needs
  another, unless the protocol already allows it.
- Do not commit or upload outputs. Do not open locked evaluation predictions.

## If something fails

Keep the output, set the status, and report the first error, not the last. Do not retry
with other settings. If a command refuses, its `reason` is a finding: explain it, and never
use `--force` or `--rerun-reason` to get past it without approval. In Reproduce mode,
report every difference from the original, including small ones, and do not explain a
difference that you have not tested.
