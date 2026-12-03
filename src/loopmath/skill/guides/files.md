# Files and lines

Every file and line the other guides name, member by member. Use these names exactly. Every command takes `--json`, and prints one JSON object whose `schema` names its shape.

## The log

The log is a folder of JSON lines files. loopmath writes one file per machine, named after the writer, and reads every `*.jsonl` file in the folder. A runner may append to files of its own in the same folder, or hand its lines to `loopmath record add` and `loopmath score add`, which check them first.

- **Where:** `--log DIR`, which may be given more than once; else `[log] folders` in `config.toml` of the root folder; else `log` under the root folder. The root folder is `--home DIR`, else `$LOOPMATH_HOME`, else `~/.loopmath`. Several folders read as one log. loopmath writes only to the first.
- **The writer:** `[log] writer` in `config.toml`, else the machine's name. Set it with `loopmath self config set log.writer build-3`.
- **Order does not matter.** Where newest decides, a line's time does: a run's `ended_at`, else its `started_at`; any other line's `at`.
- **An id names one line in the whole log.** The same line written twice is kept once. Another line under an id that is there is refused.
- Times are ISO 8601 with an offset, such as `2026-11-25T10:02:00-08:00`.

## Saved fits

Run `loopmath self fit` to save a fit of the finished run documents in the root folder's `runs/` directory. The fit also uses prior data. When there are no usable stored runs, the fit can use prior runs alone.

```sh
loopmath self fit --json
```

The result gives the fit id, its folder and the counts of stored and prior runs in `n_runs.user` and `n_runs.prior`. The files are in `fits/<fit>/` under the root folder. `fits/latest` points to the completed fit. To fit experiments from their log, use `loopmath self refit`.

## The input file of an experiment

For `loopmath experiment define --file FILE`. A member that is not known is refused, with the nearest one that is.

| Member | Meaning |
|---|---|
| `id` | the experiment's name, never a path |
| `tasks` | `ids`, the tasks a run can be made on; `held_back`, tasks no candidate is tuned on; `ref`, what the set is called |
| `candidates` | each `{name, base, parts, cost_hint_usd}`. At most one has `base` true. With none, the verdict is `best`. When a candidate lists parts, a part it does not list is the base's; a candidate that lists none is a config of its own |
| `goal` | `kind`: `best_under_cost` (with or without `cost_cap_usd`), `cheapest_within_margin` (with `margin`) or `cost_per_accepted` (with `accept_at`); and `score`, the score it reads. `margin` and `accept_at` are in the units of the score. A run is accepted at `accept_at` or better: at or above it when higher is better, at or below it when lower is better |
| `scoring` | each score: `name`, `scale` (`fraction`, 0 to 1, or `linear` with a `range`), `better` (`higher`, the default, or `lower`) |
| `judges` | Each judge has `{id, by, score}`. Use `model`, `person` or `program` for `by`. A scripted judge also accepts `command`. If you omit judges, `outcome` reads the score on the row. |
| `budget` | `usd`, `runs` or both; the first reached ends the experiment. With no `runs`, 30 for each candidate the file lists |
| `usd_per_point` | what one point of the score is worth in dollars; under `cost_per_accepted`, one accepted result |
| `usd_per_minute` | what a person's minute costs |
| `sure` | how sure the belief must be for a verdict |
| `min_runs` | the least runs of its own a candidate needs for a verdict; 6 |
| `held_back_use` | `last`: the winner is checked on the held back tasks before the verdict; `none`: it is not |
| `criteria` | a weight per criterion of a score |
| `task_weights` | a weight per task; 1 where none is stated |
| `seed`, `note` | a seed for draws; free text |

`loopmath experiment define --from OLD --id NEW --file FILE` copies the input of `OLD` and replaces each top level member that `FILE` holds.

## The answer of `next`

Schema `loopmath.next/1`.

| Member | Holds |
|---|---|
| `id` | the answer's id, a digest of the rest; `next act --answer` checks it |
| `experiment` | the experiment |
| `action` | `run`, `wait` or `stop` |
| `runs` | with `run`: the runs to make, below |
| `wait` | with `wait`: `reason`, and `blocking`, the runs it waits on |
| `stop` | with `stop`: `verdict`, `candidate`, `goal`, `sure`, `line` (how sure it had to be), `looks` (the looks its line was read with, `{nth, planned}`; null when the policy states none), `claim` (which tasks it holds for), `grounds`, `checked`, `not_checked` |
| `value`, `price_usd` | what the runs listed are worth, and what they cost, each `{usd, why}` |
| `rests_on` | for each candidate, `own_runs`, `priced_runs`, `not_asked_runs`, `pooled_with`, `prior_only`; and counts of runs that did not count |
| `spent` | `runs_usd`, `judging_usd`, and `unknown`, the runs with no dollars |
| `budget` | `runs`, `usd`, `runs_left`, `usd_left` |
| `warnings` | what the answer must be read with, such as prices that changed |
| `as_of` | `log` (the stamp of the log it read), `prices`, `software`, and `files` |
| `fit` | `engine` and `kind` of the belief |

Each run in `runs`:

| Member | Holds |
|---|---|
| `id` | the run's id. Write it as the row's `id` |
| `experiment`, `task_id`, `arm`, `pair` | copy each into the row. `arm` is the candidate |
| `parts` | the parts the candidate lists, and only those. When there are some, a part it does not list is the base's: run the base's parts with these in their place. `{}`: the candidate lists none, so run the config named in `arm` as it is, with nothing of the base's |
| `config` | every part to run with: the base's parts with the candidate's in their place, so a runner reads this alone. `{}` when the candidate lists no parts: run the config named in `arm` as it is |
| `purpose` | `search`, `sharpen` or `held_back` |
| `chosen` | `{by, p, predicted}`; copy it into the row |
| `replaces` | the failed run this one takes the place of, else null; copy it into the row |
| `judges` | the judges whose scores are wanted |
| `person` | true when a person is among them |

With `--take`, when it took runs, the schema is `loopmath.take/1`, and `runs` are the runs taken. When it took none, the answer is a plain one, schema `loopmath.next/1`: `wait` when others hold every run there is to hand out, with the runs they took in `wait.blocking`, or `stop`. A take is a decision line written to the first log folder, under that folder's lock, so takes keep each other out only among runners that write to one folder: every runner puts the same writable folder first in `--log`, and more folders only add history. Runners that write to different folders can be handed the same runs, even when each reads the others' folders.

## The row: one run

For `loopmath record add FILE`, with `-` for standard input. Schema `loopmath.harness-runs/0.1`.

| Member | Holds |
|---|---|
| `id` | the run's id from the answer. A run nobody asked for may have its own |
| `experiment`, `task_id`, `arm`, `pair`, `chosen`, `replaces` | from the answer |
| `status` | `done`, or `failed` for a run that gave no result. A failed run gives no quality, its dollars count as spent, and `next` hands its key out again, at most 3 times |
| `outcome` | the score, when the run gives it, in one of the forms below |
| `cost` | `{"usd": N}`, what the run paid; `null` when not known |
| `started_at`, `ended_at` | when it ran |
| `model` | the model, when one ran |
| `document` | an OCP run document attached to the run, `{"sha256": ...}` |

`outcome` is one of:

- `{"score": 0.62, "scale": "fraction"}`, with `name`, `judge` and `better` when they are not the goal's score, `outcome` and `higher`;
- `{"score": 0.62, "scale": "fraction", "scores": {"speed": 0.4}}`, other scores beside the main one. They are kept, and the goal reads only its own score. `scores` with no `score` is refused;
- `{"accepted": true}` or `{"accepted": false}` records a direct pass or fail. When selected, it counts as one observed run with zero scoring error. The experiment must list its source, which is `by` when given and `outcome` otherwise.
- `{"judges": [{"id": "j1", "score": 0.7, "observed_at": "..."}]}`, one reading per judge the experiment lists.

A judge reading can inform the judge fit even when a direct outcome supplies the run's quality. The two can name the same judge and time. An explicit correction withdraws the reading it names.

## The score line: one reading

For `loopmath score add FILE`, with `-` for standard input. Schema `loopmath.log/0.1`, `kind` `score`.

| Member | Holds |
|---|---|
| `id`, `run`, `judge`, `name`, `value`, `scale`, `at` | required. `run` is a run's id. `value` null: the judge gave no score; never 0 |
| `range` | with `scale` `linear`: `[lo, hi]`. A value outside it is refused |
| `better` | `higher` (default) or `lower` |
| `by` | `model`, `person` or `program`. On input, `command` records `program`. |
| `setup` | optional JSON object recording how the judge ran, for example `{"model":"reader","config":{"temperature":0}}` |
| `criterion` | one criterion of the score. With none, the reading is the total |
| `sd` | the judge's own uncertainty, on the value's scale |
| `call` | one request to the judge. A second request has another `call`; the readings of different calls are pooled |
| `replaces` | the id of the reading this one corrects. Copy that reading's `call`, `rubric` and `criterion` beside it, when it has them |
| `cost` | `usd` the reading cost, or `minutes` a person took |
| `rubric` | the rubric and its version |
| `study` | a judge study's id. Such a reading is never evidence for an experiment |

Readings of different calls of a judge are pooled: each counts. Within one call, rubric and criterion, the newest reading is used. A reading named by another's `replaces` is not used, so a correction is a score line with `replaces` and the `call`, `rubric` and `criterion` of the reading it corrects; without them, it also takes the place of the newest reading of its own call, rubric and criterion. A score on a row has the id `RUN#outcome/JUDGE/NAME`, such as `run_4f0097dadf1d#outcome/outcome/quality`; `loopmath score show --experiment ID --json` lists the id of every reading. A judge's criteria make its total, weighted by `criteria`.

## The decision line

Written by `loopmath next act`. Schema `loopmath.log/0.1`, `kind` `decision`.

| Member | Holds |
|---|---|
| `did` | `adopt`, `keep`, `take`, `overrule` or `pick` |
| `by` | who acted; required |
| `answer` | the answer of `next` that was acted on, whole; required for `adopt`, `keep` and `take` |
| `candidate` | for `adopt`: what was adopted |
| `target` | for `overrule`: the decision it overrules |
| `runs` | for `take`: the runs taken |
| `why` | free text |
| `as_of` | the log when the line was written |

After `adopt` or `keep`, `next` answers `stop` with that decision until an `overrule` names it.

## Exit codes

Every command:

| Exit | Means |
|---|---|
| 0 | done |
| 1 | the command line parsed, but what it asks cannot be done, or a line was refused; it says what. Lines that were not refused are written |
| 2 | the command line does not parse (an unknown command or option, a missing value, two options that exclude each other), or there is no such experiment, candidate, topic or file |
| 3 | not built in this version |
| 4 | the log or the store kept changing; try again |
| 5 | no fit can be made yet |

`next --check` adds 10 (the base is kept), 11 (nothing is sure enough) and 12 (runs to make or wait for), and 0 means a candidate is adopted or the best (`loopmath guide pipeline`).

An error is printed on standard error as `error: ...`, often with a `hint: ...` line after it.
