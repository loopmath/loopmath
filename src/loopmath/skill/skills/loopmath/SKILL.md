---
name: loopmath
description: Use whenever the user mentions loopmath.
allowed-tools: Bash(loopmath:*), Bash(git rev-parse:*), Bash(git remote get-url:*), Bash(open:*), Bash(xdg-open:*)
---

# loopmath

## What loopmath is

loopmath decides, from as few runs as it can, whether one config of an agent or a pipeline is better than another, for the user's goal and budget. A config is anything that is run on tasks and scored: a prompt, a model and its effort, a workflow, a tool set.

- **It says what to run next.** For an experiment, it lists the runs worth making: which config, on which task.
- **It takes what happened.** The user's runner makes the runs and records them, with what each scored and cost. Scores may come late, from several judges.
- **It says when to stop, with a verdict.** Adopt the new config, keep the old one, or the best of many, and how sure it is. The user decides; loopmath records the decision.

loopmath never runs an agent, calls a model or calls a judge. The user's runner makes every run, and you start one only when the user asked for it.

Four words come up everywhere:

- A **candidate** is one config, with a name and its parts, such as `{"model": "M", "effort": "high"}`. The **base** is the one the user runs today.
- An **experiment** is a set of tasks, candidates, a goal and a budget, defined from one input file.
- A **run** is one candidate on one task. Its **row** is one JSON line: what ran, what it scored, what it cost.
- The **log** is a folder of JSON lines files: every run, score, decision and experiment. Every answer is made from it.

## How to learn each job

The step by step instructions come from the command line: `loopmath guide <topic>`. A guide call only prints instructions; it never runs anything or changes anything. The guides ship inside the installed loopmath, so they always match its commands and JSON, even after an upgrade. Read a guide in full before running the commands it names, then follow it. `loopmath guide` alone lists the topics.

Do not run loopmath commands with `--help`: the help is written for people at a terminal. Add `--json` to any command to read its answer as JSON. If a guide seems to miss something, run `loopmath self doctor --json` and tell the user.

## What to do first

1. Run `loopmath self status --json`. If `loopmath` is not found, tell the user to install it with `uv tool install --python 3.12 loopmath`, and stop. If status shows update.available, tell the user in one line and offer the update.command; run it only if they agree.
2. Pick the guide from what the user asked for:

| When | Run and follow |
|---|---|
| is a new config better than the current one, or as good and cheaper | `loopmath guide check` |
| many configs, such as models by efforts: which is best | `loopmath guide frontier` |
| let a loop propose and keep edits to a config | `loopmath guide improve` |
| scores that come hours or days later, several judges, corrections | `loopmath guide late-scores` |
| which judge to trust, judge studies, forms for a person to score | `loopmath guide judges` |
| a real task to do now: which workflow, model or effort to use | `loopmath guide live` |
| the verdict as a step in a build pipeline or CI job | `loopmath guide pipeline` |
| the candidates have earlier scores, or someone knows how they compare | `loopmath guide from-scores` |
| the user has used loopmath 0.4 | `loopmath guide upgrade` |
| a file, line, member or exit code you need | `loopmath guide files` |

   For example, to check a change, run `loopmath guide check` and follow its output.

3. If the user named no job, decide from the status:
   - `log.lines.run` is 0: ask whether they used loopmath 0.4 before. If so, upgrade; else say in one line what loopmath does and offer to check a change;
   - an experiment has `waiting_for_a_score` above 0: say so, and offer to record its scores (late-scores);
   - otherwise name each experiment with its runs and its decision, and offer to go on with one (`loopmath next --experiment ID --json`).

## Rules that always hold

- Never make a run, call a model or start an agent the user did not ask for. A verdict is advice, not a decision.
- Never edit or delete a line of the log by hand. A correction is a new line, written by a loopmath command.
- Never write 0 for a cost or a score that is not known; write null.
- Record every run that was made, the failed ones too. Do not leave out runs that went badly.
