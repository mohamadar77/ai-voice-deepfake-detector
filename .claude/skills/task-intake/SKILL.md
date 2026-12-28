---
name: task-intake
description: Understand, classify and scope a new engineering or research task before work starts, and say which skills it needs. Use when a request is unclear, spans several parts, or may touch data, training, evaluation, scoring or frozen Phase 1 evidence. Not for small, clear changes or questions.
---

# /task-intake — scope and route a task

Turn a request into a clear task: what it is, what it touches, how risky it is, and the
smallest process that is enough. `AGENTS.md` is authoritative.

## When to use

- The goal, the scope or the acceptance criteria are not clear.
- The task crosses several parts, or may touch data, models, evaluation or a release.
- The user asks where to start or which skill to use.

**Not for** small, clear changes, questions, or a task that is already scoped. If you
find that the task is trivial, say so in one or two lines and skip the full output.

## Read first

- `.claude/skills/shared/project-context.md`.
- `git status --short` and the current branch.
- `docs/README.md`, then only the documents that own the subject.
- `TODO-Plan.md` and the open issues, for work that already exists.
- For Phase 2 work, `docs/research-backlog.md`. Its gates are proposed, not approved.

## Steps

1. **Restate the goal** in one sentence, and what the user will be able to do or know.
2. **Find what it touches:** files, interfaces, records, and who reads them. Use the graph
   for callers. Preprocessing and scoring are shared by training, evaluation and serving.
3. **Check the boundary.** If it could affect frozen Phase 1 evidence, follow the stop
   rule in the shared context before going on.
4. **Name the type:** software, data, ML, research, infrastructure or documentation. More
   than one is fine.
5. **Set the level** from step 1 of `/consult`: Skip, Standard or Governed. If `/consult`
   is not installed: Skip for isolated low-risk work; Governed for anything that touches
   data, features, training, evaluation, scoring, bundles or privacy; Standard otherwise.
6. **Choose the route** from the table. Leave out every step the task does not need.
7. **Write acceptance criteria** that someone can check, and what is out of scope.
8. **Ask only what blocks the work.** State an assumption for everything else.

| Task | Usual route |
| --- | --- |
| Small fix, message, doc edit | Implement, run focused checks |
| New module, command or interface | `/consult` → implement → `/code-review` → `/pr-prepare` |
| Bug with an unknown cause | `/debug-investigate` → fix → focused checks |
| CI failure | `/ci-triage` |
| New dataset, or doubt about the data | `/dataset-audit` |
| New model, feature or training method | `/dataset-audit` if the data is in question → `/experiment-design` → `/consult` → implement → `/code-review` → `/experiment-run` |
| Run an approved experiment | `/experiment-run` |
| "Can we repeat this result?" | `/reproducibility-audit` |
| Documents disagree or are out of date | `/docs-reconcile` |
| "Is this ready to release?" | `/release-readiness` |

The route is a proposal. The user chooses the review: `/consult`, `/code-review` or none.

## Output

1. Task summary and type.
2. Level, with the reason.
3. What it touches, and what depends on that.
4. Risks and dependencies, including any effect on frozen evidence.
5. Acceptance criteria, and what is out of scope.
6. Route, and the review you recommend.
7. One next action, or the one question that blocks it.

## Boundaries

- Read-only. Intake is not permission to change files, and not design approval.
- Do not design the solution. Name open design questions and leave them to `/consult`.
- Do not create an issue or edit `TODO-Plan.md`, unless the user asked for it.

## If something is unclear

If the request has two reasonable meanings, show both and say which you would choose. If
the level is in doubt, take the higher one. If later work shows more risk than you saw
here, stop and classify it again.
