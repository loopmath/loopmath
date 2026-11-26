# The run log `loopmath.harness-runs/0.1`

> **Commands in loopmath 0.5.** A row is a run line of the 0.5 log ([`log.md`](log.md), section 2), and `loopmath record add FILE` appends rows to it. It takes each line on its own: a row that names an `experiment` needs an `arm`, and the lines it takes are written even when it refuses others and exits 1, so read `written` and `refused` in its answer (a second try counts the lines already written as `unchanged`). The importer that turns rows into OCP v0.3 runs is `loopmath adapters adapt harness-runs`, from the adapters plugin (`plugins/adapters/`, which needs `plugins/research/` too; from a clone of loopmath with loopmath in its `.venv`, as its README installs it, `.venv/bin/python -m pip install -e plugins/research -e plugins/adapters`). The other commands this page names (`run import`, `run start`, `rows check`, `rows next`, `gate`, `flow record`, `flow plan`) are 0.4's; `loopmath guide upgrade` gives the 0.5 command for each one that has one.

A plain format for "this harness ran this task, and here is what came out and what it cost". An auto-research loop, a plugin eval suite or a hand A/B writes one JSON line per rollout; `loopmath adapters adapt harness-runs FILE` turns each line into an OCP v0.3 run, and `loopmath run import` stores them. loopmath's own harness2 importer writes the same rows, so a new tool joins without new code.

The JSON Schema is [`harness-runs-0.1.schema.json`](harness-runs-0.1.schema.json) (draft 2020-12). Worked examples are in [`examples/harness-runs/`](examples/harness-runs/).

## 1. The file

- JSON lines in UTF-8 without a byte order mark, one object per rollout. Lines end at a newline (`\n`) only: U+2028, U+2029 and U+0085 inside a string are text. Blank lines are skipped.
- `harness_runs.read`, the reader that `loopmath adapters adapt harness-runs` uses, refuses the whole file on its first bad line and names the line number (`runs.jsonl:4: task_id: a non-empty string is required`). It never imports part of a file. `loopmath record add` checks each line on its own instead (the note under the title).
- Rows are independent: order does not matter, and appending is safe. `harness_runs.append` writes each line with one `os.write` on an `O_APPEND` file, so concurrent writers do not interleave. A write that stops short is cut back and raised, and a file whose last line has no newline is refused, so a torn line is never left or joined to. Every append holds the file's exclusive `flock` across the write, the fsync and any cut, so a cut never takes another writer's row; `harness_runs.locked(path)` holds that lock for a caller that reads, checks and appends as one step.

## 2. One row

```json
{"schema": "loopmath.harness-runs/0.1",
 "task_id": "ledger-1",
 "experiment": "ledger-loop-h2-5d0c7e21a9b34f68",
 "arm": "adopted",
 "status": "done",
 "harness": "auto-research/c1",
 "agent": "opencode",
 "model": "gpt-5.4",
 "outcome": {"name": "judge", "score": 1.0, "judge": "judge-model-x", "scale": "fraction"},
 "cost": {"usd": 0.0231, "tokens": {"input": 2000, "cache_read": 600, "cache_write": 10, "output": 160},
          "recovered": true, "usd_source": "opencode"},
 "started_at": "2026-01-15T09:10:00-08:00",
 "ended_at": "2026-01-15T09:12:44-08:00",
 "tool": {"name": "my-loop", "version": "0.3.0", "run_id": "loop-1/ledger-1/c1", "task_id": "ledger-1", "stage": "c1"},
 "ext": {"org.example.loop": {"editor_usd": 0.035, "selector_usd": 0.012}}}
```

| field | required | type | meaning |
|---|---|---|---|
| `schema` | yes | string | `loopmath.harness-runs/0.1`. Any other value, including `loopmath.harness-runs/0.2`, is refused by name. |
| `task_id` | yes | non-empty string | The task the rollout ran. |
| `id` | no | string | A stable row id. Default: `<tool.name>:<experiment>:<tool.run_id>` when `tool.name` and `tool.run_id` exist (`<tool.name>:<tool.run_id>` without an experiment), else SHA-256 of the row's canonical JSON. The imported run id derives from it, so importing the same row again changes nothing (section 6). A row with `flow` whose `id` starts with `run_` keeps it as its run id (section 10). |
| `task` | no | object | `type`, `repo`, `title`, `base_commit` and `source`, as OCP `run.task` has them. `type` is a loopmath task type (`loopmath task-types`: `bug_fix`, `feature`, `refactor`, `tests`, `docs`, `research`, `infra` or `data`); any other value is refused, naming the closest. A missing `type` is `research` unless `--type` says otherwise. |
| `arm` | no | string | Which side of a comparison: `base`, `candidate`, `adopted`, or any label. It is imported as `run.labels.arm`. |
| `pair` | no | string | The replicate pair key: `<task_id>#<j>`, or any stable id. Two rows with the same `pair` and different arms are one pair. |
| `experiment` | no | string | The experiment the row came from. It must be stable and **never a path**, so moving a folder keeps it: a value with `/` or `\`, one that starts with `~`, and `.` or `..` are refused. Native run ids are often unique only within one experiment, so the experiment is part of the row id. A pair is `(experiment, pair)`; a missing experiment is the null namespace. |
| `status` | no | `done` or `failed` | Whether the rollout ran to its end. Default `done`. A `failed` rollout was started and did not finish; it imports as a failed attempt, and its score and cost stay unknown unless measured. A rollout whose files are gone is not a row. |
| `harness` | no | object, string or null | The harness tree. An object is a `loopmath.harness/0.1` record, kept as given. A string is a tree path relative to the rows file, recorded at import with `harness.record_from_tree`; a path that leaves the rows file's folder is refused. Null or absent means no record. |
| `agent` | no | string or null | The agent CLI that ran the rollout: `opencode`, `codex`, `claude-code`, or any name. It becomes the OCP setting's harness. Absent means `unknown`. |
| `model` | no | string or null | The model id as the tool reported it. Absent means `unknown`, and tokens then stay unpriced. |
| `effort` | no | string or null | Reasoning effort as the tool reported it. Null means not recorded. |
| `outcome` | no | object or null | Section 3. Null or absent means unscored. |
| `cost` | no | object or null | Section 4. Null or absent means not known. |
| `started_at`, `ended_at` | no | RFC 3339 time with an offset, or null | Times as the source recorded them. Never invented. |
| `tool` | no | object | The producing tool's ids, all strings, each optional: `name`, `version`, `run_id`, `task_id`, `stage`. |
| `ext` | no | object | Producer data, keyed by reverse-domain namespace. Kept whole. |
| `stages` | no | non-empty array or null | The rollout's role sessions in time order (a planner, a developer, a reviewer), each with its own setting and cost. Section 9. A row with stages has no top-level `cost`. |
| `workflow` | no | workflow id or null | The id of the shape the stages ran, for example `plan-dev-review`. Needs `stages`. Section 9. |
| `flow` | no | object or null | The flow the rollout is a run of: `id` and `version`, and optionally `arm`, `plan` and `split`. Needs `stages`. Only an object names a flow; any other value is an unknown field (section 10). |
| `slate` | no | object or null | On a row with `flow`, the slate the rollout ran in, as OCP's `run.slate`: `id`, `members` (run ids, this row's among them), and optionally `base_commit`, `isolated`, `blinded` and `ext`. Section 10. On any other row it is an unknown field. |
| `chosen` | no | object or null | On a row with `experiment`, how the run was chosen: `by`, `p` and `predicted`. Section 11. |
| `document` | no | object or null | On a row with `experiment`, a full OCP run document of this run: `sha256`. Section 11. |
| `replaces` | no | string or null | On a row with `experiment`, the id of the failed run that this run retries. Section 11. |

Unknown top-level fields are kept, not refused: they land in the run's ext with the rest of the row.

## 3. `outcome`

Exactly one of these shapes, or null. A row with `flow`, or with `experiment` (section 11), may add `judges` to a score or a verdict, or give it alone; on any other row `judges` is an unknown member of the outcome:

- **A score:** `{"name": "judge", "score": <number or null>, "judge": "<who scored>", "scale": "linear" | "log" | "fraction", "better": "higher" | "lower", "observed_at": "<RFC 3339>", ...}`.
  - `score` is required as a key. **null means the judge ran but gave no score.** It is never 0, and it imports as a declared signal with value null.
  - `name` defaults to `judge`, `scale` to `linear` and `better` to `higher`. Name the `judge`: the model or program that scored.
  - A `fraction` score lies in [0, 1]; a reader refuses one outside it.
  - `scores` (optional) holds named scores beside the score: `{"<name>": <number or null>, ...}`, for example each judge's score beside their mean. null means that scorer gave no score. A named score has no `scale` or `better` of its own: it is read as linear, and the rule gives the direction. The map need not repeat the outcome's own `name`; when it does, the value equals `score`, and a reader refuses a row where the two differ, at `outcome.scores.<name>`. A name that a rule is to address has no colon in it: the rule `score:<name>` ends the name at the next colon.
  - Other members (`n_passed`, `n_criteria`, `all_pass`) are kept in the signal's ext.
- **A verdict:** `{"accepted": true | false, "by": "<who decided>", "observed_at": "<RFC 3339>"}`.
- **Judges' scores** (a row with `flow`, section 10): `{"judges": [{"id": "<a judge of the flow>", "score": <number or null>, "observed_at": "<RFC 3339>"}, ...], "observed_at": "<RFC 3339>"}`, one item per score. Each item needs `id` and `score`; its other members are kept in its signal's ext.
- **Unscored:** null or absent. A rollout nobody judged has no signal.

`observed_at` defaults to `ended_at`, then `started_at`, then the rows file's modification time, so the same file always gives the same documents. These fallbacks set only when the score was observed: a run's `started_at` and `ended_at` come only from the row, and a row without them imports with none.

In the store a score is an OCP score signal named `name`, with `source {kind: "judge", ref: <judge>}` and tier `reported`; compare reads it with the rule `score:<name>` (`score:<name>:lower` when lower is better). A verdict is the signal `accepted` with value `accept` or `reject`, under an acceptance rule that requires it. `--accept-at X` turns a score into an acceptance rule: accepted when the score reaches X.

The named scores are read from the rows file: `loopmath gate --runs FILE --rule score:<name>` compares one of them (`score:<name>:lower` when lower is better). Under the outcome's own `name` the rule reads `score`, with its `better`, whether or not `scores` repeats it, so a rule whose direction disagrees with `better` is refused either way. On import the `scores` map is kept in the score signal's ext, not as signals of its own, so a rule that names one finds no score in the store's runs.

## 4. `cost`

`{"usd": <number or null>, "tokens": {"input": n, "cache_read": n, "cache_write": n, "output": n} | null, "recovered": true | false, "usd_source": "...", "unpriced": "<reason>", "complete": true | false, "incomplete": "<reason>", "partial_usd": <number>, "files": n, "skipped_lines": n}`

- `usd`: dollars the rollout itself spent, or null when not known. Spend on editing or judging between rollouts is not the rollout's; put it in `ext`.
- `tokens`: the four streams that `loopmath.price` prices: `input`, `cache_read`, `cache_write` and `output`. `input` excludes cached reads and `output` includes reasoning. A missing stream counts as 0; an absent `tokens` means not known.
- A row with tokens and a null `usd` is priced at import from loopmath's price table (`usd_source: loopmath-prices`). A model with no price row keeps its tokens, gets no dollars and keeps the reason in `unpriced`. **It is never priced at 0.**
- `recovered` is true when the numbers were read back from a trajectory or stream after the fact. It is a flag, not a quality mark.
- `usd_source`: `opencode` (OpenCode's own step cost), `loopmath-prices`, `reported`, or any name.
- **Coverage:**
  - `usd` is a complete total or null, never a partial sum.
  - `complete` (default true) is false when the stream shows spend its counts miss: a step or turn that started with no usage after it. Then `usd` must be null. The importer keeps the tokens and `partial_usd` in the attempt's ext only, never as its cost.
  - `partial_usd` is the dollars a tool reported for only some billable steps. When the tokens can be priced in full, `usd` is that priced total and `partial_usd` stays as a note.
  - `incomplete` names what is missing; `unpriced` names why `usd` is null.
- **A reported zero is not an absent cost.** A step whose `cost` is the number 0 reported 0; a step with no `cost` reported nothing. OpenCode writes 0 for a model it has no price for, so a rollout whose billable steps all report 0 is priced from tokens.

### Reading costs from streams

`harness_runs.rollout_cost(paths, kind, *, model=None)` returns the `cost` object for one rollout's stream files (a list sums retries). `harness_runs.rollout_usage(paths, kind)` is the same without pricing.

- `kind="opencode"` (`opencode run --format json` lines): each `step_finish` part's `tokens {input, output, reasoning, cache {read, write}}` and `cost`. A step is billable when its tokens or cost are above 0. `usd` is OpenCode's own total only when every billable step reports a number and the total is above 0; otherwise the whole token total is priced and a reported subtotal is kept as `partial_usd`. A `step_start` with no `step_finish` after it, or a `step_finish` whose `input`, `output` or `cache {read, write}` is missing or not a whole number, makes the counts incomplete (an absent `reasoning` adds 0).
- `kind="codex"` (`codex exec --json` lines): the sum of `turn.completed.usage`, with `input = input_tokens - cached_input_tokens`, `cache_read = cached_input_tokens` and `output = output_tokens`, priced. A `turn.started` with no `turn.completed` after it, a `turn.failed`, or a `turn.completed` whose `input_tokens`, `cached_input_tokens` or `output_tokens` is missing or not a whole number, makes the counts incomplete. A missing count is never read as 0.
- Lines that do not parse are counted in `skipped_lines`, never fatal. A named stream file that cannot be read makes the counts incomplete.

## 5. Python API

```python
from loopmath import harness_runs
harness_runs.SCHEMA                          # "loopmath.harness-runs/0.1"
harness_runs.row(task_id, **fields)          # a checked row with schema set; ValueError names each bad field
harness_runs.check_row(row)                  # list of problems, empty when valid
harness_runs.append(path, row)               # one line, one checked os.write on an O_APPEND file, then fsync, under the lock
with harness_runs.locked(path) as log:       # the file's exclusive flock; other appends wait until the block ends
    log.read(); log.append(row)              # appends in the block (and append(path, row) in this thread) reuse it
harness_runs.read(path)                      # every row, checked; ValueError("<path>:<line>: ...")
harness_runs.check_log(rows, places=None)    # what rows must meet together, and each arm's summary (below)
harness_runs.usd_of(row)                     # the row's dollars, or None when unknown (below)
harness_runs.rollout_cost(paths, kind, *, model=None)
harness_runs.rollout_usage(paths, kind)
harness_runs.to_ocp(row, *, base_dir=None, accept_at=None, observed_default=None, task_type=None, repo=None,
                    unscored_rule=None, flow=None)   # flow: a loaded flow, for a row naming one (section 10)
harness_runs.to_ocp_rows(rows, **kw)       # to_ocp of each row in one conversion; ValueError("row N: ...")
harness_runs.run_id_for(row)               # the run id to_ocp gives the row
harness_runs.flow_row_findings(row, flow)  # stage check ids the flow's arm lacks, one line each (section 10)
```

`check_log(rows)` gives `{"rows": N, "problems": [...], "arms": [...]}`, and `loopmath rows check FILE` (experimental) prints it for a file. `check_row` sees one row; these four rules need the others. Each problem is a sentence naming its rows by their place in the log, from 1 (a blank line is no row, so a place is not always a line number). When `rows` is a selection from a longer log, `places` gives each row's place in that log, and the problems use those.

- two rows with one row id: a run is written once, as one row;
- an arm of one experiment with two harness identities (a record's `digest`, else the string), or with one on only some of its rows;
- two rows of one arm on one `(experiment, pair)`;
- one pair key on two tasks.

A row's arm is its `arm`. A row with `flow` has its flow's arm (section 10): `flow.arm`, else its `arm`, else `base`. So the rules and the summaries above and below group such a row with its flow's arm.

`arms` has one summary per experiment and arm, in the order they first appear (rows without an arm, and without a flow, are the arm null):

| member | meaning |
|---|---|
| `experiment`, `arm` | Which rows: the experiment, or null, and the arm, or null. |
| `runs`, `failed` | The rows, and those with `status` `failed`. |
| `scored` | Rows with a score that is not null or a verdict. A row with `flow` also counts by one judge's score. |
| `failed_unscored` | Failed rows with no score, as an outage leaves them. A failure the configuration caused has a score. |
| `priced`, `mean_usd` | Rows whose dollars are known (`usd_of`, below), and their mean (null when there is none). An unknown cost is never 0. |
| `harness` | The arm's harness identity, or null when its rows state none or differ. |
| `repeated_tasks` | The tasks scored twice or more on one measure. A measure is the verdict, or the score of one `name` on one `scale`: a verdict and a score, two scores of two names, or one name on two scales, are never one measure, whatever they are called. |
| `spread` | The score's standard deviation within those tasks, pooled. A verdict counts as 1 or 0. Null when no task was scored twice, when the arm's scores are not all one measure (they do not pool), and when the value is past what a float holds. |

`usd_of(row)` is the one reading of a row's dollars, which `check_log`, the gate, `compare` and `eval scores import --rows` share: `cost.usd` when the cost is a complete total; else, for a row with `stages`, the sum of its stages' `usd` when every stage has a complete one; else None. One stage without dollars leaves the whole row unknown, never smaller. A stage with tokens and no `usd` is priced at import (section 9), not here.

`loopmath rows next FILE --base A --cand B --tasks T` (experimental) plans one comparison of two arms over such a file: which runs to launch next, or adopt, reject or hold. With `--margin M` it asks whether the candidate is cheaper and worse by less than M, in place of the gate's question. It is `loopmath.integrations.runner.ask(rows, tasks, base, cand)` in Python, and [docs/integration.md](../docs/integration.md#the-loop-what-to-run-next) describes its answer.

## 6. Import

```
loopmath adapters adapt harness-runs runs.jsonl --out ocp/     # one <run id>.ocp.json per row
loopmath run import ocp/ --finish                      # store them; the same documents again change nothing
```

- Without `--out` or `--json`, the documents go to stdout as JSON lines and the summary to stderr; with `--out`, the summary goes to stdout. `--json` prints the import summary as one `loopmath.adapt.runs/1` object on stdout; without `--out` the documents are inside it, under `documents`, so stdout holds that one object.
  - The summary has `ok`, the counts, `experiments` (each named experiment with its number of runs) and `unpriced_models` (each model with runs left unpriced, the number and the reason).
  - A refusal under `--json` prints one object on stdout, `{"schema": "loopmath.adapt.runs/1", "ok": false, "importer": ..., "error": ..., "exit": n}`, and the error line on stderr.
- `--experiment ID` fills the `experiment` of rows that have none. `--type` and `--repo` fill missing task fields. A `--type` that is not a loopmath task type, or an `--experiment` that is a path, exits 2.
- Nothing is written until every row has made a valid run. A bad file exits 1 and writes nothing; a bad row is named by `<file>:<line>`, a harness tree error too. An empty or blank file exits 1. A missing input exits 2.
- Importing a run again: `run import` keeps a record of the content it stored (`run.ext["dev.loopmath.import"].content`).
  - The same content again changes nothing: the run, its finish state and the outcomes added since all stay, and the summary counts it `unchanged`. `--finish` still finishes such a run if it is open, as `run finish` would.
  - Different content under a stored run id is refused by name, with the fields that differ, and the command exits 1. The other runs import as usual.
  - An open run that `loopmath run start` made and `run import` never stored takes its first import as it is (an orchestrator writing the document for a run loopmath started). That import records its content even when the document is the one the run holds. From then on it holds imported content like any other.
  - A second harness2 runs folder with the same config makes the same run ids: adapt it with `--experiment` to keep both.
  - `--replace` takes the new copy and keeps the outcomes added after the import. It never overwrites one: a new copy that holds an outcome's id with another value is refused, naming the id. The record keeps the ids of the outcomes added after the import (`later`), so each stays kept through every later replace, even after a copy that carried it equal. A run stored before loopmath kept that record cannot tell them from imported ones; the outcomes it drops are counted.
- Each row becomes one OCP v0.3 run with one attempt, configured as the catalog `solo` workflow with the row's `agent`, `model` and `effort`, so the run lands in the same configuration a `loopmath run start` with those settings would. A row with `stages` becomes one attempt per stage instead (section 9). A row with `flow` is refused, by line: it converts only with its flow (section 10).
  - The harness record goes to `run.ext["dev.loopmath.harness"]`.
  - `arm` goes to `run.labels.arm`.
  - `pair` and `experiment` go to `run.ext["dev.loopmath.pair"]` as `{"pair": <pair or null>, "arm": <arm or null>, "experiment": <experiment or null>}`, written when the row has either. A null `pair` there means no pair key: runs pair on the task within the experiment.
  - `status: failed` gives a failed attempt.
  - The rest of the row is kept at `run.ext["dev.loopmath.adapter.harness-runs"]`.
  - The document's `privacy.profile` is `metadata_only` unless the run keeps text the row's writer chose: a string in an unknown row or stage field, in an `ext` namespace (the row's or a stage's) not under `dev.loopmath.`, or in an `outcome` field this spec does not define. Then it is `full`, and `retained_text` in the kept row lists where. loopmath cannot tell a label from a prompt, so it never promises that such text is not one.

`loopmath adapters adapt harness2 RUNS --out DIR` reads a harness2 runs folder into these rows first (`--rows FILE` keeps them), then imports them the same way; see `docs/adapters.md`.

## 7. Worked examples

Each file in [`examples/harness-runs/`](examples/harness-runs/) imports with `loopmath adapters adapt harness-runs`.

1. **`auto-research-loop.jsonl`: an auto-research loop.** One task, one experiment. Two base rollouts on the base tree, a candidate edit that was not adopted (its OpenCode cost covered only one step, so the tokens are priced and the reported subtotal kept as `partial_usd`), a candidate that died mid-step (`status: failed`, `complete: false`), and the adopted compose with its judge score. Trees are paths under `auto-research/`. The loop's own editing and selection spend is in `ext`, not in `cost`.
2. **`plugin-evals.jsonl`: plugin evals.** Three tasks, each run once without a plugin and once with `lint@acme`, as replicate pairs `<task>#1` in one experiment. The harness records are inline, naming the factor `plugin:lint@acme`. Outcomes are `accepted` verdicts from the test suite, costs as the tool reported them.
3. **`hand-ab.jsonl`: a hand A/B.** Two CLAUDE.md variants under `hand-ab/` on three tasks, with no experiment and no pair, so compare pairs the runs by task. Outcomes are the person's own accept or reject; costs are dollars only.

## 8. Versions

- A reader refuses any `schema` other than `loopmath.harness-runs/0.1`, by name.
- Changes inside 0.1 are additive only: a new optional field or a new value. Readers keep unknown fields.
- One exception: `outcome.scores` beside a `score`. Readers once kept anything there as an unknown member. It is now the map of section 3, and a row with any other value there (a list, or a map with a value that is no number or null) is refused. A producer that kept other data under that name keeps it under `ext` instead, where readers leave it alone.

## 9. Stages

A rollout that ran as several role sessions (a planner, then a developer, then a reviewer that sent the diff back once) can say so. Each stage is one session:

```json
"stages": [
  {"role": "planner", "agent": "codex", "model": "gpt-6-astra", "effort": "xhigh",
   "cost": {"tokens": {"input": 1000, "cache_read": 800, "output": 200}}},
  {"role": "developer", "model": "gpt-6-sol", "effort": "high", "cost": {"usd": 0.31}},
  {"role": "reviewer", "model": "gpt-6-luna", "effort": "low", "round": 1, "cost": {"usd": 0.01}},
  {"role": "developer", "model": "gpt-6-sol", "effort": "high", "round": 2, "cost": {"usd": 0.05}},
  {"role": "reviewer", "model": "gpt-6-luna", "effort": "low", "round": 2, "cost": {"usd": 0.02}}],
"workflow": "plan-dev-review"
```

| stage field | required | type | meaning |
|---|---|---|---|
| `role` | yes | non-empty string | The session's role, folded onto loopmath's roles: `developer` and `implement` are `implementer`, `review` is `reviewer`, and so on. Any other word is kept as given, lowercased. |
| `piece` | no | piece id or null | The workflow piece the stage ran. Default: `plan`, `implement`, `review`, `test`, `select` or `work` for a planner, implementer, reviewer, tester, referee or worker, else the folded role word. One piece runs one role: a second role on the same piece is refused by name. |
| `agent`, `model`, `effort` | no | string or null | The stage's setting. Each defaults to the row's. |
| `round` | no | integer from 1, or null | The repair round: a developer's second pass after a review is round 2, and so is the review of it. Default 1. |
| `cost` | no | object or null | Section 4, for this stage alone. Tokens without dollars are priced with the stage's model. |
| `started_at`, `ended_at` | no | RFC 3339 time with an offset, or null | The stage's own times. |
| `status` | no | `done` or `failed` | Default `done`, except the last stage, which takes the row's `status`. |
| `ext` | no | object | Producer data for the stage, as the row's `ext`. |
| `checks` | no | list of `{"id", "verdict"}` objects, or null | On a row with `flow`, the verdicts of the flow's checks this stage reports (section 10). On any other row it is an unknown field. |

- **The run.** One piece per piece id, in the order the stages first reach it, with its role. A piece is as wide as its most stages in one round (two reviewers in round 1 make a `review` piece of width 2). Its setting is its first stage's.
- **The workflow.** When the pieces and roles are those of a catalog workflow (`solo`, `plan_implement`, `implement_review`, `plan_implement_review`, `best_of_n`, `swarm`), the run uses that workflow's artifacts, edges and gates, with the stages' widths and a round budget of at least the stages' rounds. Otherwise the pieces form a chain: the issue and the repo feed every piece, each piece's output feeds the next, and a reviewer gates the nearest developer before it. The budget is the stages' rounds, and at least 3 when a reviewer gates. The workflow id is `workflow` when given, else the catalog id, else a derived id: `stages-` and the piece ids joined by `-` (for example `stages-plan-split-implement-review`), or, when that would pass 200 characters or a piece id has a `-`, the joined piece ids cut to fit, then `--` and the first 12 hex digits of the SHA-256 of the JSON list of piece ids (a plain join never has `--`, so it cannot spell a hashed id). A derived id is at most 200 characters, and two different lists of pieces get different ids. It names the pieces, not their roles: give `workflow` to tell apart shapes whose pieces share names. The topology level of `posterior` reads the workflow id. The chain's own artifacts (`issue`, `repo` and `<piece>.out`) and gates never take a piece's id: a name that a piece already has, or that would pass 200 characters, is cut to fit and takes `-` and 12 hex digits of its SHA-256, so any valid piece id converts.
- **The attempts.** One per stage, in stage order, each with its piece, round, setting, status, times and cost. The outcome signal sits on the last stage's attempt. The attempt's ext keeps the stage's index, its role word as given, its `ext` (`stage_ext`) and its unknown fields (`extra`).
- **Cost.** Each stage's cost is its own attempt's cost. A stage whose cost is unknown or incomplete leaves the run's cost unknown, never smaller. A top-level `cost` with `stages` is refused: it would count the stages twice or hide which stage spent it.
- **Unchanged.** A row without `stages` gives the same document as before stages existed, byte for byte.

## 10. Rows that name a flow

A flow (an OCP 0.4 flow document) fixes the configuration a study runs, its judges and its acceptance rule. A
rollout of one of its arms names the flow, and its stages say what ran. A row names a flow when its `flow` is an
object. A row without `flow` is one whose `flow` is absent, null or not an object: its `flow`, `slate`,
`outcome.judges` and stage `checks` are unknown members, kept as before rows could name a flow. This row ran the base arm of
`examples/v0.4/lit-brief.flow.ocp.json`, with one send-back from the critic to synthesize:

```json
{"schema": "loopmath.harness-runs/0.1", "id": "q07-r2", "task_id": "q07", "arm": "base", "status": "done",
 "workflow": "lit-brief", "flow": {"id": "lit-brief", "version": 1},
 "stages": [
  {"role": "worker", "piece": "scout", "model": "claude-sonnet-5-5", "cost": {"usd": 0.3}},
  {"role": "worker", "piece": "extract", "model": "claude-opus-5-5", "effort": "high", "cost": {"usd": 1.0}},
  {"role": "worker", "piece": "synthesize", "model": "gpt-6-astra", "effort": "high", "cost": {"usd": 0.6}},
  {"role": "reviewer", "piece": "critic", "model": "claude-haiku-5-5", "cost": {"usd": 0.05}},
  {"role": "worker", "piece": "synthesize", "model": "gpt-6-astra", "effort": "high", "round": 2, "cost": {"usd": 0.4}},
  {"role": "reviewer", "piece": "critic", "model": "claude-haiku-5-5", "round": 2, "cost": {"usd": 0.05}}],
 "outcome": {"judges": [{"id": "j-claude", "score": 0.80, "observed_at": "2026-11-03T11:07:00-08:00"},
                        {"id": "j-astra", "score": 0.70, "observed_at": "2026-11-03T11:08:00-08:00"}]},
 "started_at": "2026-11-03T11:00:00-08:00", "ended_at": "2026-11-03T11:06:00-08:00"}
```

| flow field | required | type | meaning |
|---|---|---|---|
| `id` | yes | string of 1 to 200 characters | The flow's id. |
| `version` | yes | integer from 1 | The flow's version. As in JSON Schema, `1.0` is the integer 1. |
| `arm` | no | string of at most 200 characters, or null | The arm the rollout ran: `base`, or an arm of the flow's `plan.json`. Default: the row's `arm`, else `base`. When the row gives both, they agree. |
| `plan` | no | string of at most 200 characters, or null | The id of the plan that chose the arm. |
| `split` | no | string of at most 100 characters, or null | The part of the flow's inputs the task came from, for example `train` or `holdout`. |
| `digest` | no | `flw_` and 12 hex digits, or null | The digest of the flow the row was made for, as `flow next` gives it. When not null, it is the flow's digest, else the row is refused. |

Unknown members of `flow` are kept.

- **Converting.** `harness_runs.to_ocp(row, flow=loopmath.flows.load(PATH))`, or `to_ocp_rows` for several, gives
  an OCP 0.4 run (`loopmath flow record FLOW --rows FILE` from the command line). Without the flow, or with a flow
  of another id or version, the row is refused, naming the flow. `adapt harness-runs` takes no flow, so it
  refuses such rows. A row whose `digest` is not null and not the flow's was made for another revision of the
  flow, and is refused, with `--allow-unplanned` too. `accept_at` and `unscored_rule` are refused too: the
  flow's acceptance rule applies.
- **The configuration.** The run's configuration is the arm's, copied whole, and its id is the arm's: a rollout
  with a send-back and one without are runs of one configuration. The acceptance rule is the flow's.
  - Every stage's piece is a piece of that configuration; a stage without `piece` takes its role's piece
    (section 9). Any other piece is refused by name, with the configuration's pieces listed.
  - A `workflow`, when given, is the configuration's workflow id.
  - Stage widths and rounds are not checked against the configuration. Rounds are kept as given, and the round
    budget is the configuration's.
- **The end.** A run of a flow is stored finished at its own end: `run.ended_at` is the row's `ended_at`, else its
  last stage's. A row that gives neither converts with no `run.ended_at`, and `loopmath flow record` refuses it
  by name.
- **Unplanned rows.** With `to_ocp(row, flow=..., unplanned=True)` (`loopmath flow record --allow-unplanned`), a
  row whose arm is `unplanned`, not an arm of the flow's current plan, or any arm but `base` when there is no plan
  gives a run of arm `unplanned`. Its configuration is the row's own, built as for a row without `flow`, and the
  arm the row named is kept in `run.flow.ext["dev.loopmath.flow"].named_arm`. A row whose own configuration is that
  of `base` or a plan arm is refused, naming that arm. Under a stale `plan.json`, one made for another digest of
  the flow, a row naming any arm but `base` is refused, with the flag or without: the refusal says the plan is
  stale and asks for `loopmath flow plan`.
- **Settings.** A stage's `agent`, `model` and `effort` default to the row's, then to the configuration's setting
  for the stage's piece. Its tokens are priced with that model.
- **`run.flow`** is `{"id", "version", "digest", "arm"}`, with `plan` and `split` when the row gives them; `digest`
  is the flow's (`flw_` and 12 hex digits). `run.labels.arm` is the arm. The document says `"ocp": "0.4"` and
  `producer.capabilities.flow` is true. The kept row in the run's ext has the row's `flow`.
- **Judges.** On a row with `flow`, `outcome.judges` holds at most 9999 items. Each item becomes one score signal,
  in order, at the last stage's attempt, with id `sig_<run id>_judge_<i>` (`i` from 0).
  - When the score beside the judges already has that id (its name is `judge_<i>`), the judge's id is that id
    followed by `-` and the first 12 hex digits of its SHA-256, the id cut so the whole stays within 200
    characters. No two signals of a run share an id.
  - Its name is the judge's score name, else the flow objective's score; its scale is the judge's.
  - Its value is the score as given. For a `linear` judge, which has a range (E214), the signal also has
    `ext["dev.loopmath.judge"].range`, the judge's `[lo, hi]` from the flow, so a reader takes the value
    as a fraction of it. No other judge's signal has that member.
  - Its source is `user` for a person judge, else `judge`, with `ref` the judge's id.
  - Its `observed_at` is the item's, else the outcome's, else as in section 3.
  - A `fraction` score outside [0, 1] is refused.
  - An id that is not a judge of the flow still converts; checked with its flow, the run then warns W219.
- **A score or a verdict beside the judges** converts as in section 3, as the run's first signal. Its `judge` or
  `by` names a judge of the flow, or the run warns W219 when checked with its flow.
- **Check verdicts.** On a row with `flow`, each item of a stage's `checks` is `{"id": "<1 to 200 characters>",
  "verdict": "pass" or "fail"}`; its other members are kept in its signal's ext. A stage reports an id once: a
  repeat is refused at `stages.N.checks.M.id`. The row reports at most 9999 items over all its stages; more are
  refused at `stages`, naming the run id, the count and the bound. No member, null or an empty list gives no
  verdict: a stage that reports no check says nothing about it, not that it passed.
  - Each item becomes one verdict signal at its stage's attempt, in stage order and then item order, with id
    `sig_<run id>_check_<k>` (`k` counting the run's items from 0). Like a judge's, it never takes the id of a
    signal before it.
  - The id names a check of the arm's configuration (`control.checks[].id`), else a piece a gate follows
    (`control.gates[].after`). It is the signal's `source.ref`, with source kind `orchestrator`.
  - Its name is the id when the flow's acceptance rule `requires` it. Otherwise it is the first of `<c>` (when
    the check's rule is `command:<c>`) and the id that is not the name of a score of the flow: the acceptance
    rule's score, the objective's or a judge's. When both are, it is `check:<id>`; cut to fit and followed by `-`
    and the first 12 hex digits of its SHA-256 when that passes 200 characters or a score has that name too.
    - So a verdict the rule does not require never takes the name of a score of the flow, and the rule's score
      never names a verdict (E195).
    - On `lit-brief` the extract gate (`command:claims-check`) gives `claims-check` and the critic gate gives
      `critic`. A check `quality` with a non-command rule gives `check:quality`, since `quality` is the flow's
      score; a check `quality-review` with rule `command:quality` gives `quality-review`.
  - Its `observed_at` is the stage's `ended_at`, else as in section 3.
  - The acceptance rule reads the last verdict of each name it requires by `observed_at`, and verdicts observed
    at one time (or with none) in the order the stages give them. A check that failed in round 1 and passed in
    round 2 is passed when round 2 ended later, or when the stages give no `ended_at`.
  - An id that names neither still converts, named as a check with no rule (the id, else `check:<id>`);
    `harness_runs.flow_row_findings(row, flow)` gives one line for each such item, and one line for a row whose
    `flow` is not an object, which converts as a row without `flow`.
- **The run id.** A row whose `id` starts with `run_` keeps it as its run id: `run_` and then letters, digits,
  `.`, `_`, `:` or `-`, at most 185 characters in all (`harness_runs.MAX_KEPT_RUN_ID`). Any other id starting
  with `run_` is refused by name, a longer one with its length and the cap; it is never replaced by a derived id.
  Every other row gets the run id of section 6.
  - Attempt and signal ids follow from the run id, whole: `att_`, the run id after `run_` and `_<i>` (`i` from
    1); `sig_<run id>` and `_accepted`, `_<score name>`, `_judge_<i>` or `_check_<k>`.
  - The cap is 200 less the longest addition: `sig_` and `_judge_9998` or `_check_9998`, 15 characters, since a
    row holds at most 9999 judge scores and 9999 check verdicts (`harness_runs.MAX_ITEMS`). Stages have no
    bound: at the cap an attempt id has room for a 14-digit `i`.
  - A score name that would make `sig_<run id>_<name>` pass 200 characters is refused at `outcome.name`.
  - `to_ocp_rows` refuses two rows that keep one run id, naming both.
- **`slate`**, on a row with `flow`, is OCP's `run.slate`: `id` (1 to 200 characters), `members` (distinct run ids of at
  most 200 characters, this row's among them), and optionally `base_commit` (equal to `task.base_commit` when
  both are given), `isolated`, `blinded` and `ext`. Other members are kept. It is written to `run.slate` as given,
  and `producer.capabilities.slate` is true.
- **Simulated rows.** A row whose `ext` holds the object `dev.loopmath.simulate` (a rollout a simulator drew, not
  billed) writes that object to `run.ext["dev.loopmath.simulate"]`, and `basis: simulated` on every attempt
  cost. OCP 0.4 allows that basis from loopmath beside the mark (E171).
- **Examples.** Converted with the flow, the row above gives `examples/v0.4/lit-brief.run-2.ocp.json` (its
  agents and efforts are the configuration's). `lit-brief.run-1.ocp.json` is its twin without the send-back,
  scored by the person too. Checked together with the flow, the three give no finding.
- **Unchanged.** A row without `flow` gives the same document as before rows could name a flow, byte for byte.

## 11. Rows in a log

A row that names an `experiment` may be a line of a log ([`log.md`](log.md)). Three optional members are for it:

- **`chosen`**: `{"by": "plan" | "draw" | "person", "p": <number or null>, "predicted": <number or null>}`. `by` is `plan` for a run chosen by its value, `draw` for one drawn by chance as a probe, and `person`. `p` is the chance of that draw. `predicted` is the quality that was expected of the run when it was handed out. A runner copies the whole object from the answer that handed the run out.
- **`document`**: `{"sha256": "<64 hex characters>"}`, the digest of an OCP run document in the log's `docs/` folder. The document's `run.id` equals the row's `id`.
- **`replaces`**: the id of an earlier run with the same `experiment`, `arm`, `task_id` and `pair` that gave no result (`status: failed`). When that run did not fail, the link does not hold.

Such a row may hold its scores by judge, as `outcome.judges`, alone or beside a score or a verdict, with no stages. One judge may be there more than once: the newest of its scores is the one that is used.

The log refuses a row of an experiment where one of them has another shape. A reader of 0.4.6 keeps them as unknown fields, and so does every reader on a row with no `experiment`.

```json
{"schema": "loopmath.harness-runs/0.1", "id": "run_c41d7e0b6a52", "experiment": "tone-1", "task_id": "t1", "arm": "new", "pair": "t1#1", "chosen": {"by": "plan", "p": null, "predicted": 0.62}, "replaces": "run_5f0c1b2a9d3e", "cost": {"usd": 0.0231}}
```
