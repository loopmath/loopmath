# Check a change

Is a new config better than the one the user runs today, or as good and cheaper? This topic is the whole loop. The other topics build on it, so read it first.

loopmath never runs an agent, never calls a model and never calls a judge. The user's runner makes every run and gives every score. loopmath says which run to make next, and when to stop, with a verdict.

The members of every file and line named here are in `loopmath guide files`. Do not run `--help`: it is written for people at a terminal.

## What you need first

- A task set: the ids of the tasks a run can be made on, such as `t1` to `t24`.
- The config the user runs today (the base) and the new one (the candidate). Each has a name. It may list its parts, such as `{"prompt": "v2"}` or `{"model": "M", "effort": "high"}`, and then a part it does not list is the base's. A candidate that lists no parts is a config of its own, known by its name, and nothing of the base's goes into it.
- A way to make one run of a config on a task, and to learn what it scored and what it cost in dollars.
- What counts as better: a score (a fraction from 0 to 1, or a range such as 1 to 5) and a goal.

## 1. Define the experiment

Write the input file, for example `experiment.json`:

```json
{"id": "prompt-v2",
 "tasks": {"ids": ["t1", "t2", "t3", "t4", "t5", "t6"]},
 "candidates": [{"name": "old", "base": true, "parts": {"prompt": "v1"}},
                {"name": "new", "parts": {"prompt": "v2"}}],
 "goal": {"kind": "best_under_cost", "score": "quality"},
 "scoring": [{"name": "quality", "scale": "fraction"}],
 "budget": {"runs": 24}}
```

```sh
loopmath experiment define --file experiment.json
```

The goal says what better means. There are three:

| `goal.kind` | Asks |
|---|---|
| `best_under_cost` | the highest score; with `cost_cap_usd`, among those whose run costs at most that |
| `cheapest_within_margin` | the cheapest whose score is within `margin` of the base or better, in the units of the score |
| `cost_per_accepted` | the lowest dollars for each accepted result; a run is accepted at `accept_at` or better: at or above it when higher is better, at or below it when the score says `"better": "lower"` |

Defining the same file again changes nothing. Another file under the same id is refused: give it an id of its own.

### How many runs it needs

Before the user picks a budget, or to check the one a defined experiment states, ask how many runs find a gain:

```sh
loopmath experiment size --goal best_under_cost --candidates 2 --gain 0.1 --json
loopmath experiment size --experiment prompt-v2 --json
```

It answers with the fewest blocks, one run of each candidate on one task, that found the gain in at least 80% of simulated experiments (`--power` sets that share), the runs they make (`runs`), and the measured rows it read (`rows`). `--candidates` counts the base. What `--gain` means depends on the goal (0.1 when not given): under `best_under_cost` it is the gain in quality to find, on 0 to 1; under `cost_per_accepted` it is the rise in the share of runs accepted; under `cheapest_within_margin` it is not read: the command sizes the one case measured, a candidate as good as the base and 30% cheaper, and `gain` is null. Under the other two goals, `gain_read` is the gain of the measured row it read. With `--experiment` it reads the goal, the candidates and the budget from the log: `budget_runs` is the budget the experiment states. For the file above that is 30 blocks, 60 runs, and `budget_runs` is 24, so 24 runs are too few to find a gain of 0.1 that often. The budget is set when the experiment is defined: for more runs, define a file with a larger budget under an id of its own. Where nothing measured found the gain that often, `blocks` and `runs` are null and `why` says what was found. The command writes nothing to the log.

What the numbers rest on:

- They are measured on simulated experiments, for the settings in `docs/error-rates.md`: the goals, the numbers of candidates, the gains and the budgets measured there. Between them it reads the rows of the fewest candidates at or above the experiment's and, under the two goals that read a gain, of the largest gain at or below the one asked, so it errs toward more runs.
- `error_rate` (0.05) is the share of experiments in which the line aims to adopt a candidate when none is truly better. 5% is a target, not a bound: `docs/error-rates.md` gives the rates measured setting by setting, and some were above it.
- An experiment that states its own `sure` gets that line for its verdicts and no measured promise: `error_rate`, `blocks` and `runs` are null, and `why` says its error rate and the runs it needs are not measured. Leave `sure` out unless the user asks for a line of their own.

## 2. Ask what to run, make the runs, record them

```sh
loopmath next --experiment prompt-v2 --json
```

Read `action`. It is `run`, `wait` or `stop`.

With `run`, the answer lists `runs`. Make each one: the candidate named in `arm`, on the task `task_id`. `parts` holds only the parts the candidate lists. When it holds some, run the base's parts with those in their place, since a part the candidate does not list is the base's. When it is `{}`, the candidate lists none: run the config named in `arm` as it is, with nothing of the base's. Then write one row for each run, as JSON lines in a file, and record them:

```json
{"schema": "loopmath.harness-runs/0.1", "id": "run_4f0097dadf1d", "experiment": "prompt-v2", "task_id": "t1", "arm": "old", "pair": "t1#1", "chosen": {"by": "plan", "p": null, "predicted": null}, "status": "done", "outcome": {"score": 0.62, "scale": "fraction"}, "cost": {"usd": 0.11}, "started_at": "2026-11-25T10:00:00-08:00", "ended_at": "2026-11-25T10:02:00-08:00"}
```

```sh
loopmath record add rows.jsonl
```

- Copy `id`, `experiment`, `task_id`, `arm`, `pair` and `chosen` from the run in the answer. The id is how a score finds its run.
- Put the score in `outcome` when the run itself gives it. A judge that scores later writes a score line instead (`loopmath guide late-scores`).
- `cost.usd` is the dollars the run spent. When it is not known, write `null`. Never write 0 for a cost you do not know.
- `"status": "failed"` is for a run that gave no result. A failed run gives no quality, its dollars count as spent, and `next` hands its key out again, at most 3 times, with `replaces` set to the failed run's id. Copy `replaces` into the new row. So a config is judged only on its runs that did not fail. This version sets no rule for a run that hits a limit of turns, time or money: recorded as `failed` it does not count against the config, recorded as `done` with its score it does. Ask the user which they want.
- `record add` prints `written`, `unchanged` and `refused` counts. Exit 1 means a line was refused; it names the line and why. The other lines are written. Recording the same file again changes nothing.

Then ask again. Keep going until `action` is `stop`. The loop can stop and start at any point: everything it needs is in the log.

With `wait`, the answer says what for in `wait.reason`, and which runs it waits on in `wait.blocking`. Usually a score has not come yet. Record what is there and ask again later.

## 3. The verdict

With `stop`, read `stop.verdict`, `stop.candidate`, `stop.sure`, `stop.line` and `stop.grounds`.

| `stop.verdict` | Means |
|---|---|
| `adopt` | the candidate meets the goal against the base, sure at least as `stop.line` asks |
| `keep` | no candidate meets the goal; keep the base |
| `best` | the experiment has no base, and this candidate is the best under the goal |
| `undecided` | the budget or the planned size is used up before the belief was sure either way |

Tell the user the verdict in one line, with `stop.grounds`. `stop.claim` says which tasks the claim holds for. `stop.not_checked` says what the verdict does not rest on.

## 4. Act on it

A verdict is advice. The user decides. When they do, write the decision, with the answer it acts on:

```sh
loopmath next --experiment prompt-v2 --json > answer.json
loopmath next act --did adopt --by ana --answer answer.json
```

Use `--did keep` to keep the base, or `--did adopt --candidate NAME` to adopt another candidate than the answer named. A decision stays: later scores never change it, and `next` answers `stop` with it. To open the experiment again, overrule it:

```sh
loopmath next act --did overrule --by ana --experiment prompt-v2 --target DECISION_ID --why "the new prompt was withdrawn"
```

## 5. Report

```sh
loopmath describe --experiment prompt-v2
```

It shows each candidate's quality and cost with ranges, each task, each part's effect, and the decision. It never changes anything.

## Several runners at once

Two runners that ask `next` at the same time get the same runs. To share the work, each runner takes its runs:

```sh
loopmath next --experiment prompt-v2 --take --by runner-1 --json
```

Use the ids it prints. A run that was taken is not handed out to anyone else. When others hold every run there is to hand out, the answer is `wait`, with the runs they took in `wait.blocking`. Takes keep each other out only among runners that write to one log folder, so every runner puts the same writable folder first in `--log`; more `--log` folders only add history. Runners that write to different folders can be handed the same runs, even when each reads the others' folders.

## Rules that always hold

- Never edit or delete a line of the log by hand. A correction is a new line.
- A run nobody asked for is recorded all the same, and counted as not asked for. Do not hide runs.
- Under a goal with cost in it, a candidate whose runs have no dollars gets no verdict. A goal with no cost in it decides on quality alone.
- `loopmath record check` says what is wrong in the log and what waits, and changes nothing.
- Every answer names the log it was made from in `as_of`. The same log gives the same answer.
