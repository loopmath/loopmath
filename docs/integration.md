# Connecting your own agent runner (experimental)

You have a system that runs agents on tasks. It takes a task and a config, works for a while, and ends with a
result and a bill. This guide calls it your runner. To let loopmath read its runs, your runner writes one line
per finished run into a file, the run log. `loopmath rows check` says whether the log is one a decision can
rest on, and `loopmath gate` and the store read the same file.

Nothing here depends on a framework. The line is the row of [spec/harness-runs.md](../spec/harness-runs.md), as
it ships. `rows check` is experimental, as the gate is: its output may change.

1. [The short version](#the-short-version)
2. [The example, start to end](#the-example-start-to-end)
3. [The row: the fields to fill](#the-row-the-fields-to-fill)
4. [Seven rules](#seven-rules)
5. [Two ways to make a row](#two-ways-to-make-a-row)
6. [What your runner must provide](#what-your-runner-must-provide)
7. [Three questions to settle first](#three-questions-to-settle-first)
8. [What `rows check` refuses, and the fix](#what-rows-check-refuses-and-the-fix)
9. [Where the rows go next](#where-the-rows-go-next)

## The short version

1. Write an adapter: a function from one finished run of your runner to one row. The example's is
   [`adapter.py`](examples/integration/adapter.py), about 30 lines.
2. Append one row per run to `runs.jsonl`, once, when the run has ended.
3. Run `loopmath rows check runs.jsonl` and fix what it names.
4. Give the file to a reader, for example `loopmath gate --runs runs.jsonl --base arm:base --cand arm:cand`.

## The example, start to end

[`docs/examples/integration/`](examples/integration/) holds the whole way with made-up data. Nothing in it calls
a model or costs money.

| File | What it is |
|---|---|
| `runner.py` | A made-up runner that stands in for yours. It writes one result file per run, in its own words (`job`, `state`, `spend`). Its scores, costs and failures come from a fixed seed. |
| `adapter.py` | The adapter: a result file in, a row out. |
| `tasks.jsonl` | Four made-up tasks. |
| `runs.jsonl` | The run log the commands below write: 16 rows. |

From that folder, run every task twice under each of two configs, turn the results into rows, and check the log:

```sh
python runner.py base tasks.jsonl out/results --repeats 2
python runner.py cand tasks.jsonl out/results --repeats 2
python adapter.py out/results out/runs.jsonl
loopmath rows check out/runs.jsonl
```

<!-- output -->
```text
out/runs.jsonl: 16 rows, no problem
  arm base of experiment example-1: 8 runs, 7 scored, 2 failed (1 unscored), 6 priced (mean $0.12), spread 0.247 within 3 tasks scored twice or more, harness sha256:bf6ff3c2c15d
  arm cand of experiment example-1: 8 runs, 7 scored, 0 failed, 8 priced (mean $0.14), spread 0.0388 within 3 tasks scored twice or more, harness sha256:5102de44bab6
```

`out/runs.jsonl` is then the same file as `runs.jsonl`, byte for byte. Running the adapter again adds nothing: a
run that is already in the log is skipped.

The check exits 0 when the log has no problem and 1 when it has one. Below the first line there is one line
per arm. Read it before any comparison:

| Figure | What it tells you |
|---|---|
| `8 runs, 7 scored` | A run without a score cannot be compared. Here one base run crashed, and one judge gave no score to one candidate run. |
| `2 failed (1 unscored)` | Failed runs, and those of them left without a score. An unscored failure should be an outage ([rule 6](#seven-rules)). An arm that leaves the failures its config caused unscored looks better than it is. |
| `6 priced (mean $0.12)` | Runs with a complete dollar total, and their mean. When this is below the runs, the gate decides on the outcomes alone and says so. |
| `spread 0.247 within 3 tasks scored twice or more` | How far the score moves between repeats of one task (the standard deviation within tasks). When it is large beside the gain you hope for, plan more repeats. |
| `harness sha256:bf6ff3c2c15d` | The start of the arm's one config digest ([rule 5](#seven-rules)). |

`loopmath rows check out/runs.jsonl --json` prints the same as one object, `loopmath.rows.check/1`, with `file`,
`rows`, `problems` and `arms`. The members of an arm are listed in
[spec/harness-runs.md](../spec/harness-runs.md#5-python-api), and `harness_runs.check_log(rows)` gives the same in
Python.

```sh
loopmath rows check out/runs.jsonl --json
```

## The row: the fields to fill

One row of the example, as the adapter wrote it:

```json
{"schema": "loopmath.harness-runs/0.1",
 "task_id": "invoice-match",
 "id": "invoice-match.cand.1",
 "experiment": "example-1",
 "arm": "cand",
 "pair": "invoice-match#1",
 "status": "done",
 "harness": {"schema": "loopmath.harness/0.1",
             "digest": "sha256:5102de44bab6d574d2ef34bcb2a5c3e5fe439d2492601ca69c2908522992f81e",
             "source": "example-runner", "factors": []},
 "agent": "example-runner",
 "model": "example-model-1",
 "outcome": {"name": "judge", "score": 0.595, "judge": "mean of judge_a and judge_b", "scale": "fraction",
             "scores": {"judge_a": 0.61, "judge_b": 0.58}},
 "cost": {"usd": 0.1378},
 "started_at": "2026-01-15T09:17:30+00:00",
 "ended_at": "2026-01-15T09:22:15+00:00",
 "tool": {"name": "example-runner", "run_id": "invoice-match.cand.1"},
 "ext": {"org.example.runner": {"state": "finished", "judges_usd": 0.02}}}
```

The format requires only `schema` and `task_id`. A comparison needs more:

| Field | What to put in it |
|---|---|
| `task_id` | Your id of the task. It must be fixed: the same id is the same task next month. |
| `id` | Your run id: one per run, the same across pauses and resumes. |
| `experiment` | The comparison these runs belong to. A stable name, never a path. |
| `arm` | The name of the config the run used, for example `base` or `cand`. |
| `pair` | Which repeat of the task this is: `<task_id>#<j>`. The base run and the candidate run with one key are compared with each other. |
| `status` | `done`, or `failed` when the run did not reach its end. |
| `harness` | The config's identity. loopmath calls a config a harness. Give an object with `schema`, a `digest` and `factors`. The digest is any stable `sha256:` id you compute over the whole config ([rule 5](#seven-rules)); `factors` may stay an empty list. |
| `agent`, `model` | Your runner's name, and the model id as it reports it. |
| `outcome` | The score or the verdict ([rules 4 and 6](#seven-rules)). `null` when the run has none. |
| `cost` | The run's dollars ([rules 2 and 3](#seven-rules)). |
| `started_at`, `ended_at` | Times as your runner recorded them, with an offset. Leave them out when it recorded none. |
| `tool` | Your runner's name and its own id of the run. |
| `stages` | For a run made of several role sessions: one item per session that ran ([rule 7](#seven-rules)). The example has none. |
| `ext` | Anything else you want kept, under your own reverse-domain name. loopmath keeps it and does not read it. |

`harness_runs.row(task_id, **fields)` builds a row and raises `ValueError` naming each bad field, so a wrong row
never reaches the file. The full list of fields, with every member of `outcome`, `cost` and `stages`, is the
[spec](../spec/harness-runs.md).

## Seven rules

The format cannot tell a careful log from a careless one. These rules can. Each has a line in `adapter.py`.

1. **A run is one job, from the request to its final outcome.** Every pause, resume, sub-agent and retry is
   inside it. Its row is written once, when the run has ended. A row written at each pause counts one run
   several times.
2. **Dollars are a complete total or null.** When part of the spend is unknown, write
   `{"complete": false, "partial_usd": 0.0869}` with the known part, and no `usd`. Never write 0 for unknown:
   a run that looks free makes its arm look cheap.
3. **Test equipment is not the run's cost.** A simulated user and the judges exist only because this is a
   test. Their dollars go in `ext`, so `cost` is what the run would cost in production.
4. **The outcome is one score or one verdict.** Each judge's score sits beside it in `outcome.scores`. There is
   no score until every judge has scored: `score` is null, and the scores that exist stay in `scores`. A mean
   over the judges that happened to answer is a different measure on each run.
5. **An arm names one config.** `harness.digest` covers everything that changes what a run does: models,
   prompts, tool lists, the flow, the build revision. An arm never changes digest. A changed config is a new
   arm.
6. **A failed run is still a row.** A failure the config caused scores the floor from every judge, and
   running out of a fixed allowance of turns, time or money is such a failure. An outage, which the config did
   not cause, stays unscored. Leaving failures out, or leaving the config's own failures unscored, hides what
   the config does.
7. **Configured is not ran.** `stages` lists only the roles that ran in this run, not the roles the config
   allows. A reviewer that was never called has no stage and no cost.

`rows check` catches a break of rule 1 or 5 ([below](#what-rows-check-refuses-and-the-fix)), and its summary shows
rules 2 and 6 at work (`priced`, and `failed` with its `unscored`). When `scores` repeats the outcome's own name,
`harness_runs.row` refuses a value that differs from `score`. Rules 3 and 7, and the rest of rule 4, no check can
see: they are yours to keep.

The example holds one run of each kind an adapter must get right:

| Run | What happened | The row |
|---|---|---|
| `refund-policy.base.1` | The runner crashed: an outage. | `status` `failed`, `outcome` null, and the cost is partial. |
| `ledger-reconcile.base.2` | The config used up its turns. | `status` `failed`, score 0 from both judges, and the cost is complete. |
| `ledger-reconcile.base.1` | A usage record was lost on the way. | The score stands. The cost is `{"complete": false, "partial_usd": 0.1274}`. |
| `payroll-audit.cand.1` | One judge gave no score. | `score` null, with `scores` `{"judge_a": 0.85, "judge_b": null}`. |

## Two ways to make a row

**From your runner's own records.** Prefer this when your runner already stores each finished run, as a file,
a table or behind an API. The adapter is then a small job that reads those records after the run has ended, as
`adapter.py` does. It does not touch the path that launches runs, it can run again at any time, and a pause or a
resume cannot produce a second row, because the record it reads is of the whole run.

**From a wrapper round the launch call.** When your runner keeps no record you can use, wrap the call that
launches a run. The wrapper keeps one run id across pauses, sums the usage across resumes, and writes the row
once, at the end. A sketch, with a made-up `my_runner`:

```python
from loopmath import harness_runs


def run_and_log(my_runner, task_id, config, pair, log="runs.jsonl"):
    run_id = my_runner.new_id()                     # one id for the whole run
    usd, complete = 0.0, True
    state = my_runner.launch(task_id, config, run_id)
    while True:
        spent = my_runner.usage(state)              # None when the usage was lost
        usd, complete = usd + (spent or 0.0), complete and spent is not None
        if not state.paused:
            break
        state = my_runner.resume(run_id)            # the same run, not a new one
    row = harness_runs.row(
        task_id, id=run_id, arm=config["name"], pair=pair, status="done" if state.ok else "failed",
        outcome=state.outcome, cost={"usd": usd} if complete else {"complete": False, "partial_usd": usd})
    harness_runs.append(log, row)                   # once, when the run has ended
```

`harness_runs.append` writes one whole line under a lock, so several workers may append to one file.

## What your runner must provide

- **A launch call that waits.** One call starts one run of one task under one config and returns when the run
  has ended, or there is a way to wait for it. A loop that asks for one run at a time needs no more.
- **Fixed task ids.** The same id is the same task, with the same inputs, on every run.
- **Config as data.** The whole config can be written down and hashed. Nothing that changes what a run does
  lives outside it.
- **A cost.** Dollars per run, or token counts with the model id (loopmath prices them, see `cost.tokens` in the
  spec), or a plain "not known".
- **An outcome.** A score or a verdict for each run: from judges, from a test suite, or from a person.

## Three questions to settle first

1. **Can one build be held for a whole comparison?** When the runner is redeployed between the base's runs and
   the candidate's, the two arms differ by more than the change you are testing. Hold one build, and put the
   build revision in the digest, so that a comparison across two builds is refused instead of read.
2. **Do production runs use the same launch path?** When test runs are launched another way than production
   runs, with another entry point or other defaults, the comparison answers a question about the test path.
3. **How many runs will the change serve?** Count the runs your runner does in the time you would keep the
   change, a month for example. That number is the gate's `--horizon-runs` (default 50). A change that serves
   many runs is worth more test runs than one that serves few.

## What `rows check` refuses, and the fix

First each line is read as a row. The first bad line is named with its line number and what is wrong, and
nothing else is checked. Then the rows are checked together. A problem names its rows by their line in the
log:

| The problem ends with | Usual cause | Fix |
|---|---|---|
| `a run is written once, as one row` | Two rows have one id: a row was written at a pause and again at the end, or the adapter appended a run twice. | Rule 1. Keep one id for the run, write at the end, and skip ids already in the log. |
| `an arm is one config and keeps one harness` | The config, or the build under it, changed while the arm kept its name. | Rule 5. Give the changed config its own arm name, or run the comparison again on one build. |
| `an arm states its harness on every row or on none` | Some rows of the arm have a `harness` and some have none. | State it on every row. |
| `a pair holds one run of each arm` | One arm has two rows on one pair key: a retry was written as a second run, or the repeat counter started again. | Rule 1 for a retry. A new repeat takes the next number. |
| `a pair is one task` | One pair key is used with two tasks. | Key a pair by the task and the repeat: `<task_id>#<j>`. |

For example, when one base run of the example is made on a build `r42` instead of `r41`:

<!-- stderr: a build that changed -->
```text
error: out/runs.jsonl: 1 problem in 16 rows
  arm 'base' of experiment 'example-1': 2 harness identities, 'sha256:bf6ff3c2c15d1867fe8c13d58171d6fd407d7c30d2edf4a5694b1b1cddf6af0c' (rows 1, 2, 5, 6, 9 and 2 more), 'sha256:f26366fdf98a02fea60b2c20e958fb09c52912f44aae6f56638af13a1cedf20d' (row 10); an arm is one config and keeps one harness
```

## Where the rows go next

**The gate** (experimental) compares two arms of the file and says adopt or reject:

```sh
loopmath gate --runs out/runs.jsonl --base arm:base --cand arm:cand
loopmath gate --runs out/runs.jsonl --base arm:base --cand arm:cand --rule score:judge_a
```

On the example the first command prints `gate: reject the candidate, keep the base`. A pair needs a score on
both sides, so the crash and the missing judge each cost one, and the 6 pairs left do not decide it. It also
says `2 of 16 runs have no dollar cost, so the gate decides on the outcomes alone`: rule 2 at work. The second
command compares on one judge's score, read from `outcome.scores`. That judge scored 7 pairs.

**The store** keeps the runs for `loopmath recommend`, `fit` and `report`:

```sh
loopmath adapt harness-runs out/runs.jsonl --out out/ocp
loopmath run import out/ocp --finish
```

Importing the same rows again changes nothing. The named scores are kept with the run, but a rule that names
one finds it only in the rows file.

Two more readers take rows with more in them. Their own guides say what:

| You want | Command | The rows need |
|---|---|---|
| to record runs of a flow, stage by stage | `loopmath flow record FLOW --rows runs.jsonl` | `stages` and `flow` ([spec](../spec/harness-runs.md#10-rows-that-name-a-flow)) |
| to study how far the judges can be trusted | `loopmath eval scores import --rows runs.jsonl --rubric rubric.json --out DIR` | `outcome.judges` ([docs/eval-recording.md](eval-recording.md#importing-from-other-tools)) |
