# Connecting your own agent runner

You have a system that runs agents on tasks. It takes a task and a config, works for a while, and ends with a
result and a bill. This guide calls it your runner. loopmath tells your runner which runs to make, takes one row
for each run it made, and says when the runs are enough for a verdict: adopt the new config, or keep the old.

loopmath runs nothing itself. Your runner talks to it through five commands, each with `--json`:

| Command | Does |
|---|---|
| `loopmath experiment define --file FILE` | starts an experiment: tasks, candidates, goal, budget |
| `loopmath next --experiment ID --json` | says what to do: the runs to make, or wait, or stop with a verdict |
| `loopmath record add FILE` | takes rows, one JSON line for each run that was made |
| `loopmath score add FILE` | takes scores that come after the run, from judges or people |
| `loopmath next act --did adopt --by NAME --answer FILE` | writes what you decided |

Nothing here depends on a framework or a language: the commands read and print JSON. An agent can follow the
same steps with `loopmath guide check`.

1. [The short version](#the-short-version)
2. [The example, start to end](#the-example-start-to-end)
3. [The row](#the-row)
4. [Six rules](#six-rules)
5. [Scores that come later](#scores-that-come-later)
6. [Several runners](#several-runners)
7. [What your runner must provide](#what-your-runner-must-provide)
8. [Three questions to settle first](#three-questions-to-settle-first)
9. [What `record add` refuses](#what-record-add-refuses)
10. [The verdict in a build pipeline](#the-verdict-in-a-build-pipeline)

## The short version

1. Write the experiment's input file: the task ids, the config you run today (the base) and the new one, the
   score that says which is better, and a budget. The example's is
   [`experiment.json`](examples/integration/experiment.json).
2. Write an adapter: a function from one finished run of your runner to one row. The example's is
   [`adapter.py`](examples/integration/adapter.py), about 20 lines.
3. Write the loop: record the results saved before a restart, then ask `next`, make the runs it lists, record
   their rows, ask again, until it says stop. The example's is [`loop.py`](examples/integration/loop.py), about
   30 lines.
4. Read the verdict, and write what you decided with `next act`.

## The example, start to end

The folder [`examples/integration/`](examples/integration/) holds a made-up runner,
[`runner.py`](examples/integration/runner.py). It runs no agent: a run's tests, cost and failures come from a
hash, so the example gives the same files on every machine. It compares two prompts, `plain` (the base) and
`plan-first`, on the eight tasks of [`tasks.jsonl`](examples/integration/tasks.jsonl). A run's score is the
share of its task's tests that pass. To follow along, copy the folder and run these in it, with `loopmath` on
your PATH. Set `LOOPMATH` to run another command in its place, such as `python -m loopmath.cmd`.

Define the experiment:

```sh
loopmath experiment define --file experiment.json
```

<!-- output -->
```text
plan-first is defined; ask what to run with: next --experiment plan-first
```

Run the loop. Each lap asks `next`, makes the runs it lists with the runner, and records their rows:

```sh
python loop.py plan-first out/results
```

<!-- output -->
```text
ran 8: written 8, unchanged 0, refused 0
ran 8: written 8, unchanged 0, refused 0
ran 8: written 8, unchanged 0, refused 0
ran 2: written 2, unchanged 0, refused 0
ran 8: written 8, unchanged 0, refused 0
stop: adopt cand
```

Two runs crashed on the way. Their rows say `failed`, and `next` handed out each of their keys again, with
`replaces` naming the run that failed. One run lost its usage record, so its dollars are null. The loop stops
after 34 of the 40 runs the budget allows, because the answer is sure enough. Ask `next` what it says now:

```sh
loopmath next --experiment plan-first
```

<!-- output -->
```text
experiment  plan-first
action      stop
verdict     adopt
candidate   cand
goal        a higher quality than base
sure        0.997 (needed: 0.968)
holds for   the 8 search tasks of the experiment
grounds     the chance that cand has a higher quality than base is 0.997, and 0.9684 is needed
checked     quality
not checked cost: the goal does not read it, fit: the engine does not check whether its model fits
rests on
  base: 16 runs of its own (15 with dollars)
  cand: 16 runs of its own (16 with dollars)
  other runs: 2 replaced
spent       4.647 USD on runs, 0 USD on judging, and 1 runs with unknown dollars
left        6 of 40 runs
fit         frontier, quick
answer      ans_...
as of       log sha256:..., prices ..., loopmath ...
```

`sure` is how sure the belief is, and the line it had to reach. The line is not one fixed number. It is read from a
table by the goal, the number of candidates and the looks the experiment plans, the points at which it checks for a
verdict. More looks give a candidate that is no better more chances to cross the line once, so the line rises with
them. The table aims to adopt such a candidate in at most 5% of experiments. 5% is a target, not a bound:
[the error rates page](error-rates.md) gives the rates measured, setting by setting.

The last two lines name the answer and the log it was made from, and differ on your machine. With `--json` the
same answer is one object, schema `loopmath.next/1`; its members are in `loopmath guide files`.

The adapter can also turn a whole folder of results into rows, for runs that were made before the loop or by
another tool. Recording rows that are in the log already changes nothing:

```sh
python adapter.py out/results > runs.jsonl
loopmath record add runs.jsonl
```

<!-- output -->
```text
written 0, unchanged 34, refused 0
```

The verdict is advice. Write what you decided, with the answer you acted on:

```sh
loopmath next --experiment plan-first --json > answer.json
loopmath next act --did adopt --by ana --answer answer.json
```

<!-- output -->
```text
adopt is written: d_...
next says: stop, adopt cand
```

From then on `next` answers `stop` with that decision. `loopmath describe --experiment plan-first` shows each
candidate's quality and cost with ranges, each task, and the decision.

## The row

One row is one run, written once, when the run has ended. This is the first row of the example's
[`runs.jsonl`](examples/integration/runs.jsonl):

```json
{"schema": "loopmath.harness-runs/0.1", "id": "run_12baa7f7da96", "experiment": "plan-first", "task_id": "merge-configs", "arm": "cand", "pair": "merge-configs#2", "chosen": {"by": "plan", "p": null, "predicted": null}, "status": "done", "outcome": {"score": 0.8125, "scale": "fraction"}, "cost": {"usd": 0.1923}, "started_at": "2026-11-02T16:17:25+00:00", "ended_at": "2026-11-02T16:21:51+00:00"}
```

- `id`, `experiment`, `task_id`, `arm`, `pair` and `chosen` are copied from the run that `next` handed out, and so
  is `replaces` when it is not null. The example's runner keeps the handed out run in its result, as a ticket,
  and the adapter copies from it. The id is how a later score finds its run.
- `status` is `done`, or `failed` for a run that gave no result.
- `outcome` is the score, when the run gives one: here the share of tests that pass, on the scale `fraction`.
- `cost.usd` is what the run paid, or null when that is not known.

Every member, and the other forms of `outcome`, are in `loopmath guide files`. The full row is the one of
[spec/harness-runs.md](../spec/harness-runs.md), and the log it goes into is [spec/log.md](../spec/log.md).

## Six rules

The format cannot tell a careful runner from a careless one. These rules can.

1. **A run is one job, from the request to its final outcome.** Every pause, resume, sub-agent and retry is
   inside it. Its row is written once, when the run has ended. A row written at each pause counts one run
   several times.
2. **Dollars are what was paid, or null.** Never write 0 for unknown: a run that looks free makes its config
   look cheap. A goal with cost in it gives no verdict on a candidate whose runs have no dollars.
3. **Test equipment is not the run's cost.** A simulated user and the judges exist only because this is a
   test. Their dollars go on their score lines, so `cost` is what the run would cost in production. List a
   simulated user in the input file as a judge with a score of its own, such as `accepted`, so its lines are read
   and not reported as readings of an unknown judge.
4. **A candidate names one config.** Its parts cover everything that changes what a run does: models, prompts,
   tool lists, the build. A changed config is a new candidate, with a name of its own. A name never changes its
   parts.
5. **Know what `failed` does.** A run with `status: failed` gives no quality: it is left out of the scores,
   its dollars count as spent, and `next` hands its key out again, at most 3 times. So a config is judged only
   on its runs that did not fail. Record as `failed` only a run that broke for a reason outside the config, such
   as an outage or a crashed worker. A run the config sank, such as one a quality gate stopped, is `done`, with
   the score it earned, often 0: recorded as `failed`, it would be left out and tried again, and the config would
   look better than it is. This version sets no rule for a run that hits a limit of turns, time or
   money: recorded as `failed` it does not count against the config, recorded as `done` with its score it
   does. Settle it with the user before the first run, and record every such run the same way.
6. **Record every run that was made.** A run nobody asked for is kept and counted as not asked for. Leaving out
   runs that went badly hides what the config does.

`loopmath record check` says what is wrong in the log and what waits, and changes nothing. Its `notes` list the
stages that ran another model or effort than their run's config names for their role or piece, such as a `worker`
stage on `o4-mini` when the config says `"worker.model": "o3"`. A note leaves the log as it is and `record check`
exits 0: check the runner that ran it.

## Scores that come later

When a judge scores a run after it ended, record the row with no `outcome`, and the score when it comes, as a
score line that names the run:

```json
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-j1-run_16110ba45751", "run": "run_16110ba45751", "judge": "j1", "by": "model", "name": "quality", "value": 0.7, "scale": "fraction", "at": "2026-11-02T12:00:00+00:00", "cost": {"usd": 0.004}}
```

Name the judges in the input file (`"judges": [{"id": "j1", "by": "model", "score": "quality"}]`), and record
score lines with `loopmath score add FILE`. While scores are out, `next` may hand out more runs, or answer
`wait` with the runs it waits on. `loopmath guide late-scores` says the rest.

For a script that scores a run, use `"by": "program"` on its score line and in the experiment's judge list.
The input alias `command` writes the same `program` line. In a separate judge study, give the script the
same judge ID and use `kind` in `judges.json`:

<!-- judges.json -->
```json
{"schema": "loopmath.eval-judges/1", "judges": [{"id": "checks", "kind": "program"}]}
```

The study accepts either spelling and exports the scripted judge as `"kind": "command"`.

A correction is a score line on the same run, with `replaces` naming the reading it corrects, and with that
reading's `call`, `rubric` and `criterion` when it has them. A score that came on the row has none of them, and
has the id `RUN#outcome/JUDGE/NAME`. This corrects the score of the base run on `dedupe-rows` in pair `dedupe-rows#1` from 0.625 to 0.75:

```json
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-fix-run_16110ba45751", "run": "run_16110ba45751", "judge": "outcome", "name": "quality", "value": 0.75, "scale": "fraction", "at": "2026-11-03T09:00:00+00:00", "replaces": "run_16110ba45751#outcome/outcome/quality"}
```

The run then counts once, with 0.75, and its dollars once. `loopmath score show --experiment ID --json` lists
the id of every reading. Never record a second row to correct a score: a row with a new id is another run, and
counts the run and its dollars twice.

## What an earlier step is worth in a judge study

In a judge study's `value.json`, each weight names a component scored on the `final` step. To see whether
draft coverage helps the final answer, weight final answer quality and keep the coverage readings on `draft`.
Leave coverage out of `weights`. `loopmath score steps` can still use those readings to show how draft
quality relates to the result. If coverage also matters in the delivered answer, score it on `final` as well.
A weight on that shared name uses the final reading.

Use a gate when an output is unacceptable unless the draft meets a minimum. Suppose `quality` on `final` and
`coverage` on `draft` both use a fraction scale. This value file requires draft coverage of at least 0.8:

<!-- value.json -->
```json
{
  "schema": "loopmath.eval-value/1",
  "weights": {"quality": 1},
  "gates": [{"step": "draft", "component": "coverage", "at_least": 0.8}],
  "gated_value": 0
}
```

For a final quality of 0.9, draft coverage of 0.75 gives value 0. At coverage 0.8 the same answer is worth
0.9. `loopmath score trust` reports each arm's value and chance of passing. With this gate,
`loopmath score steps` can credit a draft change for raising value even when final answers are equally good.

### One recording for both

A runner that records its rows with `stages` and its judges' readings as score lines has what a judge study needs.
`loopmath score study from-experiment EXPERIMENT --study ID --rubric rubric.json --judges judges.json` makes the
study from those lines, so `score fit`, `score steps` and `score trust` read the same runs as `next`. A rubric step
takes its setting from the stage piece of the same name, and `final` from the piece most runs of the arm end on;
`--step final=classifier` names the piece, which is clearer when runs can stop early. A reading of an earlier step
is a score line with `step` and a score name of its own, such as `"name": "first_try", "step": "work"`, so the
experiment's goal never reads it. List that judge and score in the experiment's input file too. Run the command
again as runs come in: it writes only what is new. Afterwards `next` and `describe` say that the study's readings
were not used, as they belong to a judge study: that is expected, and the experiment's own readings are read as
before. Simulated runs are refused unless `--allow-simulated` is given.

## Several runners

Two runners that ask `next` at the same time get the same runs. To share the work, each takes its runs:

```sh
loopmath next --experiment plan-first --take --by runner-1 --json
```

A run that was taken is not handed out to another runner. When others hold every run there is to hand out, the
answer is a `wait` (schema `loopmath.next/1`), with the runs they took in `wait.blocking`. Takes keep each
other out only among runners that write to one log folder, so every runner puts the same writable folder first,
with `--log DIR`: each runner writes only to its first folder, and more `--log` folders only add history.
Runners that write to different folders can be handed the same runs, even when each reads the others'
folders.

## What your runner must provide

- **A launch call that waits.** One call starts one run of one task under one config and returns when the run
  has ended, or there is a way to wait for it.
- **Fixed task ids.** The same id is the same task, with the same inputs, on every run.
- **Config as data.** A candidate's parts say everything that changes what a run does. Nothing that changes it
  lives outside them. A candidate that lists parts takes the base's for a part it does not list: the `parts` of
  a handed out run list only the candidate's own, so the runner runs the base's parts with those in their place.
  A candidate that lists none is a config of its own: its `parts` are `{}`, and the runner runs the config named
  in `arm` as it is, with nothing of the base's. Each handed out run also has `config`, the base's parts with the
  candidate's in their place, so the runner can read that alone.
- **A cost.** The dollars of each run, or "not known".
- **A score.** For each run, from its tests, from judges or from a person, now or later.
- **A place to keep the ticket.** The run that `next` handed out, or at least its id, travels with the run to
  the adapter.

## Three questions to settle first

1. **Can one build be held for a whole comparison?** When the runner is redeployed between the base's runs and
   the candidate's, the two differ by more than the change you are testing. Hold one build for both, or make
   the build a part.
2. **Do production runs use the same launch path?** When test runs are launched another way than production
   runs, with another entry point or other defaults, the comparison answers a question about the test path.
3. **What does better mean, and what is it worth?** Pick the goal before the first run: the highest score, the
   cheapest within a margin of the base, or the lowest cost for each accepted result. `loopmath guide check`
   lists the three. Their goal kinds are `best_under_cost` (the highest score; with `cost_cap_usd`, the highest
   under a cost cap), `cheapest_within_margin` and `cost_per_accepted`.

## What `record add` refuses

`record add` checks each line, writes the good ones, and names each line it refused with the reason. It then
exits 1. Common refusals:

| Refused, for example | Fix |
|---|---|
| `outcome.score: a fraction lies in [0, 1], got 7` | put the score on the experiment's scale, or name the scale and its `range` |
| `run 'run_16110ba45751' is in the log with different content` | a new run gets an id of its own; a score correction is a score line with `replaces` |
| `chosen.by: one of plan, draw, person, got 'me'` | copy `chosen` from the handed out run as it is |
| `status: one of done, failed, got 'weird'` | `done`, or `failed` for a run that gave no result |
| `cost.usd: a number >= 0 or null` | the dollars paid, or null |

Three kinds of row are written with a note, and `record check` lists them:

- **A candidate the experiment does not list:** the run counts at once. It tells the belief about the tasks,
  under a key of its own, and `next` counts it in `rests_on.undeclared`. It is never handed out and can never
  win.
- **A task the experiment does not list:** the run is kept and not used. The tasks are fixed for the life of an
  experiment.
- **An experiment the log does not hold:** the run waits, and counts once the experiment is defined.

## The verdict in a build pipeline

`next --check` says the answer in its exit status: 0 when a candidate is adopted or is the best, 10 when the base
is kept, 11 when nothing is sure enough, and 12 while there are runs to make or scores to wait for. Any other
status is an error: 2 when the command line does not parse or the experiment or candidate is not there, 1 when
it parsed but cannot be done:

```sh
loopmath next --experiment plan-first --check --candidate cand
```

For one experiment per change, `loopmath experiment define --from OLD --id NEW --file changes.json` copies an
experiment and replaces the members the file holds. `loopmath guide pipeline` says the rest.
