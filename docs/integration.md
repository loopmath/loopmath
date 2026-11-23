# Connecting your own agent runner (experimental)

You have a system that runs agents on tasks. It takes a task and a config, works for a while, and ends with a
result and a bill. This guide calls it your runner. To let loopmath read its runs, your runner writes one line
per finished run into a file, the run log. `loopmath rows check` says whether the log is one a decision can
rest on, `loopmath rows next` tells your loop which runs to launch next, and `loopmath gate` and the store read
the same file.

Nothing here depends on a framework. The line is the row of [spec/harness-runs.md](../spec/harness-runs.md), as
it ships. `rows check` and `rows next` are experimental, as the gate is: their output may change.

1. [The short version](#the-short-version)
2. [The example, start to end](#the-example-start-to-end)
3. [The row: the fields to fill](#the-row-the-fields-to-fill)
4. [Seven rules](#seven-rules)
5. [Two ways to make a row](#two-ways-to-make-a-row)
6. [What your runner must provide](#what-your-runner-must-provide)
7. [Three questions to settle first](#three-questions-to-settle-first)
8. [What `rows check` refuses, and the fix](#what-rows-check-refuses-and-the-fix)
9. [The loop: what to run next](#the-loop-what-to-run-next)
10. [A cheaper candidate](#a-cheaper-candidate)
11. [Judges](#judges)
12. [Before you read a gain](#before-you-read-a-gain)
13. [Where the rows go next](#where-the-rows-go-next)

## The short version

1. Write an adapter: a function from one finished run of your runner to one row. The example's is
   [`adapter.py`](examples/integration/adapter.py), about 30 lines.
2. Append one row per run to `runs.jsonl`, once, when the run has ended.
3. Run `loopmath rows check runs.jsonl` and fix what it names.
4. Give the file to a reader, for example `loopmath gate --runs runs.jsonl --base arm:base --cand arm:cand`.
5. To let loopmath plan a comparison, ask `loopmath rows next` before each batch of runs, as
   [`loop.py`](examples/integration/loop.py) does in about 20 lines.

## The example, start to end

[`docs/examples/integration/`](examples/integration/) holds the whole way with made-up data. Nothing in it calls
a model or costs money.

| File | What it is |
|---|---|
| `runner.py` | A made-up runner that stands in for yours. It writes one result file per run, in its own words (`job`, `state`, `spend`). Its scores, costs and failures come from a fixed seed. |
| `adapter.py` | The adapter: a result file in, a row out. |
| `loop.py` | The loop: it asks what to run next, launches the runs and logs them ([below](#the-loop-what-to-run-next)). |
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
  arm cand of experiment example-1: 8 runs, 7 scored, 0 failed, 7 priced (mean $0.13), spread 0.0147 within 3 tasks scored twice or more, harness sha256:5102de44bab6
  arm base of experiment example-1: 8 runs, 7 scored, 2 failed (1 unscored), 7 priced (mean $0.12), spread 0.188 within 3 tasks scored twice or more, harness sha256:bf6ff3c2c15d
```

`out/runs.jsonl` is then the same file as `runs.jsonl`, byte for byte. Running the adapter again adds nothing: a
run that is already in the log is skipped.

The check exits 0 when the log has no problem and 1 when it has one. Below the first line there is one line
per arm, in the order the arms first appear in the log. Read it before any comparison. The figures here are the
base's:

| Figure | What it tells you |
|---|---|
| `8 runs, 7 scored` | A run without a score cannot be compared. Here one base run crashed, and one judge gave no score to one candidate run. |
| `2 failed (1 unscored)` | Failed runs, and those of them left without a score. An unscored failure should be an outage ([rule 6](#seven-rules)). An arm that leaves the failures its config caused unscored looks better than it is. |
| `7 priced (mean $0.12)` | Runs with a complete dollar total, and their mean. When this is below the runs, the gate decides on the outcomes alone and says so. |
| `spread 0.188 within 3 tasks scored twice or more` | How far the score moves between repeats of one task (the standard deviation within tasks). When it is large beside the gain you hope for, plan more repeats. When an arm's rows hold more than one kind of score, the line says `no one spread`: they do not pool. |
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
 "id": "run-0007c6a1f6bda06d",
 "experiment": "example-1",
 "arm": "cand",
 "pair": "invoice-match#1",
 "status": "done",
 "harness": {"schema": "loopmath.harness/0.1",
             "digest": "sha256:5102de44bab6d574d2ef34bcb2a5c3e5fe439d2492601ca69c2908522992f81e",
             "source": "example-runner", "factors": []},
 "agent": "example-runner",
 "model": "example-model-1",
 "outcome": {"name": "judge", "score": 0.86, "judge": "mean of judge_a and judge_b", "scale": "fraction",
             "scores": {"judge_a": 0.84, "judge_b": 0.88}},
 "cost": {"usd": 0.1236},
 "started_at": "2026-01-15T09:47:34+00:00",
 "ended_at": "2026-01-15T09:52:04+00:00",
 "tool": {"name": "example-runner", "run_id": "run-0007c6a1f6bda06d"},
 "ext": {"org.example.runner": {"state": "finished", "judges_usd": 0.02}}}
```

The format requires only `schema` and `task_id`. A comparison needs more:

| Field | What to put in it |
|---|---|
| `task_id` | Your id of the task. It must be fixed: the same id is the same task next month. |
| `id` | Your run id: one per run, the same across pauses and resumes, and never used again by another batch. |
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
   `{"complete": false, "partial_usd": 0.1288}` with the known part, and no `usd`. Never write 0 for unknown:
   a run that looks free makes its arm look cheap.
3. **Test equipment is not the run's cost.** A simulated user and the judges exist only because this is a
   test. Their dollars go in `ext`, so `cost` is what the run would cost in production.
4. **The outcome is one score or one verdict.** Each judge's score sits beside it in `outcome.scores`. There is
   no score until every judge has scored: `score` is null, and the scores that exist stay in `scores`. A judge
   that sent nothing counts as one that gave no score. A mean over the judges that happened to answer is a
   different measure on each run.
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
| `base` on `ledger-reconcile#1` | The runner crashed: an outage. | `status` `failed`, `outcome` null, and the cost is partial. |
| `base` on `payroll-audit#1` | The config used up its turns. | `status` `failed`, score 0 from both judges, and the cost is complete. |
| `cand` on `refund-policy#1` | A usage record was lost on the way. | The score stands. The cost is `{"complete": false, "partial_usd": 0.1196}`. |
| `cand` on `refund-policy#2` | One judge gave no score. | `score` null, with `scores` `{"judge_a": 0.67, "judge_b": null}`. |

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
   the candidate's, the two arms differ by more than the change you are testing. Holding one build for both
   arms is yours to do: the two arms have two digests anyway, so no check can see that they also ran on two
   builds. Put the build revision in the digest all the same. `rows check` then catches a build that changes
   within an arm.
2. **Do production runs use the same launch path?** When test runs are launched another way than production
   runs, with another entry point or other defaults, the comparison answers a question about the test path.
3. **How many runs will the change serve?** Count the runs your runner does in the time you would keep the
   change, a month for example. That number is the gate's `--horizon-runs` (default 50). A change that serves
   many runs is worth more test runs than one that serves few.

## What `rows check` refuses, and the fix

First each line is read as a row. The first bad line is named with its line number and what is wrong, and
nothing else is checked. Then the rows are checked together. A problem names its rows by their place among the
log's rows, from 1. Blank lines are not counted, so in a file that has them a row's place is not its line number:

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
  arm 'base' of experiment 'example-1': 2 harness identities, 'sha256:bf6ff3c2c15d1867fe8c13d58171d6fd407d7c30d2edf4a5694b1b1cddf6af0c' (rows 7, 8, 9, 10, 11 and 2 more), 'sha256:f26366fdf98a02fea60b2c20e958fb09c52912f44aae6f56638af13a1cedf20d' (row 15); an arm is one config and keeps one harness
```

## The loop: what to run next

`rows check` reads a log that is already there. `loopmath rows next` plans one. You name two arms and your
tasks, and it says which runs to launch now, or that the comparison is over. Your loop is four steps: ask,
launch each run the answer lists, append a row for each, ask again. In Python:

```python
from loopmath import harness_runs
from loopmath.integrations.runner import ask

while True:
    answer = ask(harness_runs.read(log), tasks, "base", "cand", veto=("judge_a", "judge_b"))
    if answer["action"] != "run":                # adopt, reject or hold: the comparison is over
        break
    for run in answer["runs"]:                   # each {"task_id": ..., "arm": ..., "pair": ...}
        result = launch(run["task_id"], run["arm"])                  # your runner: it returns when the run ends
        harness_runs.append(log, to_row(result, pair=run["pair"]))   # your adapter, with the pair key as given
```

[`loop.py`](examples/integration/loop.py) is this loop round the made-up runner. It starts from an empty log:

```sh
python loop.py tasks.jsonl out/loop-results out/loop.jsonl
```

<!-- output -->
```text
run: base on ledger-reconcile#1, cand on ledger-reconcile#1
run: base on invoice-match#1, cand on invoice-match#1
run: base on refund-policy#1, cand on refund-policy#1, base on payroll-audit#1, cand on payroll-audit#1
run: base on ledger-reconcile#2, cand on ledger-reconcile#2, base on invoice-match#2, cand on invoice-match#2, base on refund-policy#2, cand on refund-policy#2, base on payroll-audit#2, cand on payroll-audit#2
adopt, after 8 pairs
```

It asked for one pair, one more, two more and then four more. Those are the gate's looks, at 1, 2, 4 and 8
pairs: between two looks nothing is decided, so the runs up to the next look come as one batch. The same
question from the command line, on the log the loop left:

```sh
loopmath rows next out/loop.jsonl --base base --cand cand --tasks tasks.jsonl --veto judge_a --veto judge_b
```

<!-- output -->
```text
rows next: adopt cand
pairs: 8 planned, 8 complete, 8 scored on both sides
why: adopt: gain +0.199, 95% band +0.138 to +0.256 above the floor +0.000, P(better) 1.000 at least 0.99671, after 8 pairs
  threshold: P(better) 0.99671, compare's, calibrated for looks up to 8 pairs (false adopts at most 0.025 on its null families)
```

| Action | What it means | What your loop does |
|---|---|---|
| `run` | The comparison needs more runs. `runs` lists them, each with its `task_id`, its `arm` and the `pair` key to write on its row. | Launch each, append its row, ask again. |
| `adopt` | The candidate is better, by the gate's rule. With `--margin` ([below](#a-cheaper-candidate)): it is cheaper and no worse. | Stop, and switch to the candidate. |
| `reject` | The candidate is not shown to be so within the planned pairs. | Stop, and keep the base. |
| `hold` | Nothing is decided and no run is left to launch: the judges split ([below](#judges)), or every planned pair is run and none is scored. | Stop. A person looks. |

A loop in another language needs only this command and its JSON. `--json` prints one object,
`loopmath.rows.next/1`, with `action`, `runs`, `why`, `pairs`, `arms` (the summaries of `rows check`, over the
comparison's rows), `gate` (the gate's whole answer, or null before the first scored pair), `veto` and `margin`.
It is strict JSON: a total past what a number holds is null, never `Infinity`.

```sh
loopmath rows next out/loop.jsonl --base base --cand cand --tasks tasks.jsonl --json
```

How it plans, and what follows from it:

- **The plan is fixed by the tasks.** Pair `i`, from 0, is on task `i mod T` of your `T` tasks, and its key is
  `<task_id>#<i // T + 1>`. So every task is run once before any is run twice, up to `--r-max` pairs (default
  8). `--tasks` is a file of JSON lines, each a task id or an object with an `id`. Keep its order: it is the
  plan's.
- **The comparison's rows are those of the two arms on a planned key.** Every other row is left out: a third
  arm's, another experiment's, a run off the plan. One log can hold everything your runner does. `--experiment NAME`
  names the comparison's experiment. Without it the two arms' rows must all be in one, and that one is read.
- **A stored row is never asked for again.** When the base already has rows on the planned keys, from an
  earlier candidate in the same experiment, only the candidate's side is listed.
- **Stopping and starting is safe.** The answer comes from the log alone, so the loop keeps no state. When a
  run ends before its row is written, the next answer lists it once more. No pair gets a second row.
- **An unscored pair is not run again.** It counts toward the cap, as in the gate, and the gate decides on the
  pairs that are scored. A config that often leaves runs unscored reaches the cap with fewer of them, so a gain
  that eight scored pairs would show can end in `reject`. With no scored pair at all the answer is `hold`.
- **An outage is not a rejection.** Under a rule that reads a verdict (`--rule accept`), a failed run counts as
  rejected only when its row says so, with `outcome.accepted` false. A failed run with no verdict is unscored
  ([rule 6](#seven-rules)).
- **The decision is the gate's.** `rows next` adds no statistics. On the pairs with a row from both arms it asks
  [the gate](#where-the-rows-go-next), under `--rule` (default `score:judge`), and passes its answer on.
- **Exit codes.** 0 for every action. 1 when the file does not read, when the comparison's own rows have a
  problem, which is named as `rows check` names it, and when the comparison cannot be asked. A rule that does
  not parse, and an arm, an experiment or a `--veto` name that no row could carry, are refused before the first
  run is bought. A rule the scored rows cannot be read under is refused as `loopmath gate` refuses it, and a
  score the rows declare with a null value is waited for. A file that does not exist is not read as an empty
  log: start from an empty file.

## A cheaper candidate

The gate asks whether the candidate is better. A candidate meant to cost less (a smaller model, fewer turns, a
shorter prompt) needs another question: is it cheaper, and no worse? `--margin M` asks that one, where `M` is
the score loss you accept, above 0 and in the score's units. On the loop's log:

```sh
loopmath rows next out/loop.jsonl --base base --cand cand --tasks tasks.jsonl --margin 0.05
```

<!-- output -->
```text
rows next: reject cand, keep base
pairs: 8 planned, 8 complete, 8 scored on both sides
why: P(the score loss is under 0.05) is 1.000 and P(cheaper) is 0.036, on 8 of 8 pairs; one is at most 0.05, a reject at any look
```

The example's candidate scores higher and costs more per run, so it fails this question. The plan, the batches
and your loop stay as they are (in Python, `ask(..., margin=0.05)`). What differs:

- **Two probabilities, one rule.** It reads `compare`'s P(the candidate's score is less than `M` below the
  base's), on the scored pairs, and P(its mean cost per run is lower), on every pair with a row from both arms.
  It rejects at any look where one of them is at most 0.05. It adopts only when both are at least 0.95 at the
  final look: all `--r-max` pairs run, scored and priced. A final look that does not adopt rejects. This is the
  rule `loopmath flow check` decides with by default, and `rows next` adds no statistics here either.
- **The dollars do not wait for the scores.** A candidate that clearly costs more is rejected while its scores
  are still out. A cheaper one is not adopted on dollars: with no pair scored yet the loop asks for one more
  pair at a time, and at the cap the answer is `hold`.
- **No adopt without dollars.** When a run of either arm has no complete cost, P(cheaper) is not known. The
  loop runs to the cap and the answer is `reject` ([rule 2](#seven-rules) at work). A row with `stages` is priced
  when every stage is. The same holds when every run is priced and `compare` states no cost range for the
  dollars, as for one free run among paid ones: `why` then gives its reason.
- **A pair unscored at the cap.** It can still reject. Otherwise the answer is `hold`.
- **It needs a score, and takes no veto.** `--rule` must be `score:NAME`. `--veto` is on the gate's adopt, so
  the two together are refused.
- **The answer** has `gate` null and `margin` set: `loss`, `p_no_worse`, `p_cheaper`, `threshold` and `stop`
  (`decided`, `cap`, `cost unknown`, or null while it runs).

## Judges

The gate decides on the score, so the score must be worth deciding on.

- **Freeze the protocol before the first run.** The judges' prompts, their models, what they check and how
  their scores combine are fixed before the comparison's first run and stay fixed until its last. A judge that
  changes halfway makes the early pairs and the late pairs two measures. Name the protocol and its version in
  `outcome.judge`.
- **Score in code, from true or false statements.** Ask a judge for statements it can answer with true or
  false ("the total equals the ledger's", "every refund names a policy clause"), and compute the score in
  code, for example as the share that is true. A judge asked for a number from 1 to 10 uses the scale
  differently from run to run.
- **Use two judges from two model families, with `--veto`.** Write each judge's score in `outcome.scores` and
  their mean as the `score` (rule 4). With `--veto judge_a --veto judge_b` the answer is `adopt` only when the
  mean gains and neither judge's own mean gain is below 0. When they split, the answer is `hold`, `why` gives
  each judge's gain, and a person reads some runs.
- **Keep the first candidate in the base's model family.** A judge can favour writing from its own model
  family. When a candidate swaps the model for one of a judge's family, some of the gain can be the judge's
  taste. Start with changes that keep the family: a prompt, a tool, a flow. When you do test another family,
  read each judge's gain on its own.

## Before you read a gain

- **Failures per arm.** `rows check` gives each arm's failed runs and the unscored among them, and so does `arms`
  in the answer of `rows next`. Read them before any gain. A candidate that fails more often, and leaves those
  failures unscored, is compared only on the runs it survived (rule 6).
- **The base's spread, measured first.** Before the first candidate, run the base twice or more on each task
  and read `spread` from `rows check`. It is the noise a gain must stand out from: the larger it is beside the
  gain you hope for, the more pairs the comparison needs. In the loop above the base's spread is 0.055 and the
  candidate gains 0.199, and it took all 8 pairs to adopt. Those runs are not lost, since stored base rows on
  the planned keys are reused.
- **Both arms of a pair close in time.** Models, tools and the data behind a task drift. Run the two sides of
  a pair together or one after the other, as the loop does. A base row from last month paired with a candidate
  row from today also compares last month with today, so reuse stored base rows only while they are recent
  and from the same build.

## Where the rows go next

**The gate** (experimental) compares two arms of the file and says adopt or reject:

```sh
loopmath gate --runs out/runs.jsonl --base arm:base --cand arm:cand
loopmath gate --runs out/runs.jsonl --base arm:base --cand arm:cand --rule score:judge_a
```

On the example the first command prints `gate: reject the candidate, keep the base`. A pair needs a score on
both sides, so the crash and the missing judge each cost one, and the 6 pairs left do not decide it. It also
says `2 of 16 runs have no dollar cost, so the gate decides on the outcomes alone`: rule 2 at work. The second
command compares on one judge's score, read from `outcome.scores`. That judge scored 7 pairs. The gate reads a
batch that is already run. [`rows next`](#the-loop-what-to-run-next) asks it before each batch instead.

The two read a failed run differently under a rule that reads a verdict (`--rule accept`). The gate on its
own counts a failed run with no `outcome.accepted` as rejected, so an outage in one arm reads as that arm
doing worse. `rows next` leaves such a run unscored ([rule 6](#seven-rules)). Where outages must not move a
comparison of verdicts, ask `rows next`.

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
