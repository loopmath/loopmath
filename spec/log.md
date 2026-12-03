# The log `loopmath.log/0.1`

The log is the record of what happened: the runs, the scores, the decisions and the experiments. Everything else loopmath holds is made from it and can be deleted. This page says what a log is, what its lines hold, and how lines are appended, read and linked. The code is `src/loopmath/contracts/lines.py`; where the two differ, that is a fault.

## 1. A log

- **A log is a folder.** Every `*.jsonl` file directly in it is a file of the log. Its sub folder `docs/` holds attached files, each named by the sha256 of its bytes: `docs/<sha256>.json` when the bytes are JSON, else `docs/<sha256>.bin`.
- A file holds JSON lines in UTF-8, one object per line. Blank lines are skipped. A line ends at `\n` only.
- **Nobody edits or deletes a line.** A correction is a new line.
- **loopmath writes to one file per machine,** `<writer id>.jsonl`. The writer id is `writer` under `[log]` in `config.toml` of the root folder, else the machine's name. A customer's runner appends to files of its own in the same folder.
- **Where it is.** `--log DIR`, which can be given more than once; else the folders under `[log]` in `config.toml` of the root folder; else `log` under the root folder (`LOOPMATH_HOME`). Several folders are read as one log. loopmath writes only to the first one named and only reads the others. A check of whether an id is already there looks at all of them.

```toml
[log]
folders = ["log", "/mnt/team/other-machine"]
writer = "build-3"
```

- **Order does not matter.** The same lines in other files, or in another order, mean the same. Where "earlier" or "newest" decides, the line's time does, as an instant, and then its id. A run line's time is its `ended_at`, else its `started_at`; every other line's is `at`. A line with no time comes first.
- **An id names one line in the whole log,** whatever its kind: a run and its score have two ids.
- **The stamp** names one snapshot of the files: a digest over each file's name and content, and over each attached file a line names. The same lines split over other files give another stamp and the same answers.
- **`as_of`**, in every answer, is `{log, prices, software}`: the stamp, the sha256 of the price table's file, and the version. An answer also lists each file with the number of its lines, under `files`.

## 2. The run line

A run line is a row of [`harness-runs.md`](harness-runs.md), `schema` `loopmath.harness-runs/0.1`, with the three optional members of its section 11. A row with no `experiment` is an old row: the rules of that page hold for it and no others.

```json
{"schema": "loopmath.harness-runs/0.1", "id": "run_5f0c1b2a9d3e", "experiment": "tone-1", "task_id": "t1", "arm": "new", "pair": "t1#1", "chosen": {"by": "plan", "p": null, "predicted": 0.62}, "status": "done", "model": "gpt-5.4", "cost": {"usd": 0.0231}, "started_at": "2026-11-24T09:58:00+00:00", "ended_at": "2026-11-24T09:59:10+00:00"}
```

For a row that names an `experiment`:

- `task_id` and `arm` are required. `arm` is the name of the candidate that ran.
- `pair` is the block: one task and at most one run of each candidate. `next` names it `<task>#<j>`, where j counts repeats.
- **The id of a run is the id of its line:** the row's `id`, else the one `row_id` derives from the row. `next` hands out an id, and a runner copies it. A score names it. The OCP document made from the row has an id of its own, which nobody outside the store uses.
- `chosen`, `document` and `replaces` have the shapes of `harness-runs.md` section 11, or the line is refused. A run with `document` has the same id as the document's `run.id`, or it is refused. So is one whose document is no OCP run document, or holds a `dev.loopmath.reading` that is not of its form.
- It has no `flow` member.
- **The key of a run** is (experiment, arm, task_id, pair). A key can hold several runs.
- **A run was asked for** when its `chosen.by` is `plan` or `draw`, or its key is in a decision line of kind `take`. Every other run is not asked for.
- A cost that is not known stays null. An amount above 1e15 dollars or minutes is none: on a run it is not known, and a score with it is refused. A stated `cost.usd` is what was paid; it is kept as stated and never worked out again. A row with `document` and no cost of its own has the document's dollars: what the document says was paid stays exactly that, and what it says was worked out is worked out again with the price table of now, or stays when that cannot be done.
- `outcome` holds one of the forms below. A row may name several judges, or hold its scores by judge alone.
- `status: failed` is a run that gave no result. Its key is handed out again, with `replaces` set. A key is tried at most 3 times; after that its block goes on without it.
- **`replaces` holds for a failed run only.** When the run it names did not fail, the link does not hold: both runs count as if there were no `replaces`, and a warning names it (`replaces_not_failed`).

### Which runs count, and as what

`contracts.state.loop_state` applies this table, and no other code decides it.

| Run | Used by the belief | Counted as |
|---|---|---|
| Asked for, the first on its key | yes | `own` |
| Not asked for, on a key no other run fills | yes | `own`, `not asked` |
| A further run on a key that is filled | yes, with no block | `extra`, `not asked` |
| Of a candidate the experiment does not list | yes, under a key of its own. It is never handed out and cannot win | `undeclared`, `not asked` |
| On a task the experiment does not list | no | `unknown task` |
| Failed, and named by another run's `replaces` | no | `replaced` |
| With `status: failed` | not for quality; its dollars are spent | `failed` |
| Of an experiment that is not in the log | not yet | it waits |

The words of several rows can hold at once: a failed run of a candidate that is not listed is `failed`, `undeclared` and `not asked`.

The run that fills a key is, among its runs that are neither replaced nor failed: one that was handed out by the take that holds the key; then one that was asked for; then the earliest, then the smaller id.

### A row's `outcome`

It is read as readings, by `contracts.readings.from_outcome` alone.

| In `outcome` | Reading |
|---|---|
| `accepted`, `by` | the score the goal reads; value 1 or 0; scale `fraction`; the judge is `by`, else `outcome` |
| `score`, with `name`, `judge`, `scale`, `better` | the name is `name`, else the score the goal reads; the judge is `judge`, else `outcome`; the scale is `scale`, else the experiment's for that name |
| `scores: {name: value}` | one reading per name, by the same judge |
| `judges: [{id, score, observed_at}]` | one reading per item; the judge is `id`; the name is the score the goal reads |

The id of such a reading is `<run id>#outcome/<judge>/<name>`. When one judge gives one name more than once, each is a reading: the first has that id, and a further one has its number after it, as `<run id>#outcome/<judge>/<name>/0002`. Its time is `observed_at`, else the run's.

The score signals of an attached document are readings too, when their source is a `judge` or a `user` that has a name. A signal that states no scale, range or direction has the experiment's. Its run is the run of the line, whatever the document's own ids are. Of signals that share an id, the first keeps it and the others have `/0002` and so on after it. Signals of another kind, a verdict among them, are not read.

## 3. The score line

One line is one reading: one judge, one run, one score, one call. It may come at any time, before its run too.

```json
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-9", "run": "run_5f0c1b2a9d3e", "judge": "j1", "by": "model", "name": "quality", "criterion": "tone", "value": 0.8, "sd": 0.1, "scale": "fraction", "better": "higher", "rubric": "r@2", "call": "1", "at": "2026-11-24T10:00:00+00:00", "cost": {"usd": 0.004}}
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-10", "run": "run_5f0c1b2a9d3e", "judge": "ana", "by": "person", "name": "quality", "value": 4, "scale": "linear", "range": [1, 5], "at": "2026-11-25T08:30:00+00:00", "cost": {"minutes": 3}}
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-11", "run": "run_5f0c1b2a9d3e", "judge": "ana", "by": "person", "name": "quality", "value": 3, "scale": "linear", "range": [1, 5], "replaces": "s-10", "at": "2026-11-25T09:00:00+00:00"}
```

| Member | Rule |
|---|---|
| `id`, `run`, `judge`, `name`, `value`, `scale`, `at` | required. `run` is the id of a run line. `value` null: the judge ran and gave no score. It is never 0 |
| `scale` | `fraction` (0 to 1), or `linear` with a `range`. A value outside the range is refused |
| `better` | `higher` (default) or `lower` |
| `criterion` | one criterion under that score. With none, the reading is the total |
| `sd` | the reading's own uncertainty, on its own scale, when the judge states one |
| `by` | `model`, `person` or `program`. The input commands also accept `command` and store `program`. |
| `setup` | optional JSON object recording how the judge ran. Older lines retain the value originally stored. Resubmitting an identical line is unchanged. |
| `cost` | `usd` the reading cost, or `minutes` a person took |
| `call` | a second reading of the run by the same judge is a new line with another `call` |
| `replaces` | a correction: the id of an earlier reading of the same run, judge and name, on a score line, in the run's row or in its attached document. Anything else is refused |
| `study` | the id of a judge study. Such a reading belongs to the study and is never evidence for an experiment |
| `raw` | a study record that these members cannot hold, whole. A comparison of two runs names its first run in `run` |
| `rubric`, `step`, `item`, `assignment` | as in a judge study's records |

### Which readings are used

`contracts.readings.select(readings, experiment)` gives the ones used and the ones skipped, each with its reason.

1. Out: a reading with `study`; a judge, or a name, that the experiment does not list; a score the goal does not read; a scale or `better` that is not the experiment's; a reading that another one replaces; a null value. A reading of a study replaces none outside it.
2. A selected direct Boolean outcome (`outcome.accepted`) supplies the run quality and counts as one observed run with zero scoring error. A separate grade from the same judge and time still enters the judge fit. A valid `replaces` withdraws only the reading it names. If it withdraws the direct outcome, the remaining grades determine the run quality.
3. Keep the newest judged reading for each combination of `run`, `judge`, score `name`, `rubric`, `call` and `criterion`. Earlier judged readings of that combination are skipped as `repeat`.
4. Within each judge, rubric and call, criteria become a total from their mean by the experiment's weights, equal weights when it states none. When a judge gave only some of them, their weights are scaled to 1 and a note says so. When the experiment weighs none of those it gave, they are skipped and the judge gave the run no quality. A total the judge gave itself is used in place of its criteria.
5. The value is put on 0 to 1, higher is better: `(value - lo) / (hi - lo)`, and 1 less that when lower is better. The sd is divided by `hi - lo`.

A run is **scored** when at least one of the experiment's judges has a reading on it that is used. `next` waits only for runs that are not scored. A run on which every listed judge gave null has no score and is not waited for.

What judging cost is each reading's `cost.usd`, and its `cost.minutes` at the experiment's dollars per minute. Replaced readings and repeats were paid for and count. A reading of a study was paid for by the study.

## 4. The decision line

```json
{"schema": "loopmath.log/0.1", "kind": "decision", "id": "d-5", "experiment": "tone-1", "did": "overrule", "target": "d-4", "by": "ana", "why": "the new prompt was withdrawn", "at": "2026-11-26T12:00:00+00:00", "as_of": {"log": "sha256:0f3a", "prices": "9c1e", "software": "0.5.0"}}
```

| Member | Rule |
|---|---|
| `did` | `adopt`, `keep`, `take`, `overrule` or `pick`. A `pick` is a choice made in live work and may have no experiment |
| `by` | who acted; required |
| `as_of` | the state when the line was written; required |
| `answer` | required for `adopt`, `keep` and `take`: the answer of `next` that was acted on, whole. Its `id` is the digest of its own bytes; an answer whose bytes do not match its id is refused |
| `candidate` | required for `adopt`. A `keep` has none: it keeps the base, and is refused in an experiment with no base |
| `target` | required for `overrule`: the id of an earlier decision of the same experiment |
| `runs` | required for `take`: the runs handed out, each with `id`, `task_id`, `arm` and `pair`. From 0.5.2 the answer's runs also carry `config`, and a 0.5.1 reader refuses such a `take` line, so runners that share a log folder with `next --take` upgrade together |
| `why` | free text |

- `answer.as_of` is what the answer saw; the line's `as_of` is the log when the line was written. When they differ the line is written all the same: an answer that is older than the log is acted on. Both are true: the line is appended with the stamp it names, and when the log moved in between the stamp is read again. When the log moves through every try, nothing is written, and the command says to try again.
- A later score changes what `next` says. It never changes a decision line. After an `adopt` or a `keep`, `next` answers `stop` with that decision until an `overrule` names it. When the decision is not the one that the answer named, `stop` says what was decided and by whom, with `sure` null and nothing listed as checked.
- **A take** holds its keys: they are not handed out again. Two runners that write to one folder cannot take the same key, because a take is appended with the stamp it was made on (section 6). Logs that were apart may hold two takes of one key: the earlier one holds it, and the other runner's run is kept, used, and counted as `extra`. A take ends only by an `overrule`, which frees the keys that have no run yet.

## 5. The experiment line

```json
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "define", "experiment": "tone-1", "id": "e-1", "document": {"sha256": "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b"}, "at": "2026-11-24T09:00:00+00:00", "as_of": {"prices": "9c1e", "software": "0.5.0"}}
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "tone-1", "id": "e-2", "candidate": {"name": "new-2", "parts": {"prompt": "v4"}}, "at": "2026-11-24T11:00:00+00:00"}
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior", "experiment": "tone-1", "id": "e-3", "statement": {"about": "quality", "candidate": "new", "versus": "old", "value": 0, "sd": 0.05}, "at": "2026-11-24T11:05:00+00:00"}
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_remove", "experiment": "tone-1", "id": "e-4", "target": "e-3", "at": "2026-11-24T11:06:00+00:00"}
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_import", "experiment": null, "id": "e-5", "document": {"sha256": "d4735e3a265e16eee03f59718b9b5d03019c07d8b6c51f90da3a666eec13ab35"}, "at": "2026-11-24T11:07:00+00:00"}
{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "study", "experiment": null, "id": "e-6", "study": "judges-1", "document": {"sha256": "4e07408562bedb8b60ce05c1decfe3ad16b72230967de01f640b7e4729b49fce"}, "at": "2026-11-24T11:08:00+00:00"}
```

| `event` | Holds | Means |
|---|---|---|
| `define` | `document`, `as_of` | an experiment begins. The document is an OCP 0.4 flow, made by `contracts.experiment.from_input` from the customer's input file (section 7). A second `define` of the same id with another document is refused |
| `candidate` | `candidate` | a candidate joins. A name never changes its parts; a line that tries is refused |
| `prior` | `statement` | what is known before the first run: `about` (`quality` or `cost`), `candidate` or `part`, `versus`, `value`, `sd` |
| `prior_import` | `document` | a file of statements. With `experiment` null it holds for every experiment |
| `prior_remove` | `target` | the `prior` or `prior_import` line it removes |
| `study` | `study`, `document` | the definition of a judge study |

`as_of.prices` of the define line is the price table the experiment began with. The prices changed when the table of now has another digest.

## 6. Appending, reading and linking

**`append(lines, expect=None)`** says, per line, `written`, `unchanged`, or `refused` and why.

| Case | Result |
|---|---|
| Same id, same content, anywhere in the folders | unchanged; nothing is written |
| Same id, other content or another kind of line | refused, and both are named; the other lines are taken |
| It would undo a line that is in the log and is used, as an earlier `define` of an experiment would | refused alone, before any other line is judged |
| A line in the log waits for it, and cannot hold now that it is there | written; the line that waited is refused when the log is read, and named |
| A `define` whose attached flow is no experiment, or breaks a rule of the input (section 7) | refused, and what is wrong is named; the other lines are taken |
| The line fails its check | refused; the other lines are taken |
| It names an attached file that is not in `docs/` | refused. Attach first, then append |
| A score of a run, or a run of an experiment, that is not in the log | written; noted as waiting |
| A run of a candidate or on a task that the experiment does not list | written; noted |
| A run whose `replaces` names a run that did not fail; a score that is not on the experiment's scale | written; noted |
| A member that is not known | kept and counted |
| `expect` is given and the stamp is another one | nothing is written; the report says `moved` |

With `expect`, the stamp is checked and the lines are written under one lock on the folder, which every writer to that folder takes. **`attach` takes the same lock**, since an attached file that a line names is part of the snapshot. A snapshot looks at each attached file once, so its stamp is of exactly what was read.

**Reading** takes files that another program wrote, and reports what it found.

| Found | Result |
|---|---|
| The same id twice, same content | one line; counted |
| The same id twice, other content or another kind | the line with the earlier time holds; with equal or no time, the one whose canonical JSON has the smaller sha256. The other is named (`duplicate_id`) |
| A torn last line | the rest is read (`torn_line`); `repair()` cuts it |
| A broken line, or one that fails its check | that line is refused and named (`line_refused`); the rest is read |
| A line whose attached file is not there | kept, not used until it arrives (`waiting_document`) |

**Linking** is `contracts.lines.resolve(lines)`, and nothing else links lines: a score to its run, a run to its experiment, a `replaces` to its target, a decision to its experiment. What waits and what is refused is named, never dropped in silence. A line that waits is judged when what it points at is there, and a fault found then is its own: it never keeps out the line it waited for.

## 7. The experiment's input file

The customer writes this, and `experiment define` makes the flow document from it. A member that is not known is refused, with the nearest one that is.

```json
{"id": "tone-1", "tasks": {"ids": ["t1", "t2"], "held_back": []}, "candidates": [{"name": "old", "base": true}, {"name": "new", "parts": {"prompt": "v3"}}], "goal": {"kind": "cheapest_within_margin", "score": "quality", "margin": 0.1}, "scoring": [{"name": "quality", "scale": "linear", "range": [1, 5], "better": "higher"}], "judges": [{"id": "j1", "by": "model", "score": "quality"}], "budget": {"usd": 40}}
```

| Member | Meaning |
|---|---|
| `id` | the experiment's name, never a path |
| `tasks` | `ids`; `held_back`, tasks no candidate is tuned on; `ref`, what the set is called |
| `candidates` | each `{name, base, parts, cost_hint_usd}`. At most one is the base. With none, the answer is the best candidate |
| `goal` | `kind`: `best_under_cost` (with or without `cost_cap_usd`), `cheapest_within_margin` (with `margin`), or `cost_per_accepted` (with `accept_at`); and `score`, the score it reads. `margin` and `accept_at` are in the units of the score |
| `scoring` | each score: `name`, `scale`, `range`, `better` |
| `judges` | each `{id, by, score}`. With none there is one, `outcome`, for the score the goal reads: the score on the row |
| `budget` | `usd`, `runs` or both; the first that is reached ends the experiment. With no `runs`, 30 for each candidate |
| `usd_per_point` | what one point of the score is worth, in dollars; under `cost_per_accepted`, one accepted result |
| `usd_per_minute` | what a person's minute costs |
| `sure` | how sure the belief must be for a verdict; else the table of `contracts.goals` |
| `min_runs` | the least runs of its own a candidate needs for a verdict; 6 |
| `held_back_use` | `last`: the winner is checked on the held back tasks before it is adopted; `none`: it is not |
| `criteria` | a weight per criterion |
| `task_weights` | a weight per task; 1 where none is stated |
| `seed`, `note` | a seed for draws; free text |
