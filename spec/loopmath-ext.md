# loopmath's metadata in OCP documents

OCP ignores an `ext` key that it does not know (`spec/OCP.md` section 4), so a misspelled key passes in silence. This page lists every `dev.loopmath.*` key that loopmath writes or reads: where it sits, what it holds, who writes it and who reads it. The list in code, with a JSON Schema per key, is `KEYS` in `src/loopmath/contracts/ext.py`; a test holds the two together.

`contracts.ext.check_ext(document)` gives a list of warnings: `unknown_ext_key` for a key under `dev.loopmath.` that is not listed, with the nearest one that is, and `bad_ext_value` for a value that does not fit the key's schema. It never refuses a document. A key of another namespace is not ours and is not read.

## 1. Keys of the log

They are written when a line of the log becomes a document (`contracts.project.project_run`), or an input file becomes a flow (`contracts.experiment.from_input`).

| Key | On | Holds | Written by | Read by |
|---|---|---|---|---|
| `dev.loopmath.experiment` | flow | the experiment: its goal in our form, its candidates at the start, its scoring and its settings | contracts.experiment.from_input | contracts.experiment.read |
| `dev.loopmath.log` | run | the run's line: its id, the ids of every line folded in, its key, time and status, the run it replaces, and a harness given as text | contracts.project | contracts.state |
| `dev.loopmath.chosen` | run | how the run was chosen: `by`, the chance `p` of a draw, the quality `predicted` | contracts.project | the engine's misfit check |
| `dev.loopmath.asked` | run | how the run counts in its experiment | contracts.fold | people and pages; no rule reads it |
| `dev.loopmath.cost` | run | the run's dollars, exactly: `paid`, or `worked_out` from tokens with the digest of the price table | contracts.project | contracts.cost.run_usd |
| `dev.loopmath.reading` | signal | the members of a reading that a signal has no place for | contracts.readings.to_signal | contracts.readings.from_signal |

### `dev.loopmath.experiment`

Made from the customer's input file (`spec/log.md` section 7). The numbers are in our units: `margin` and `accept_at` on 0 to 1, higher is better; `usd_per_point` in dollars for a gain of 1 in quality, or for one accepted result under `cost_per_accepted`. `input` is the file as it was written.

```json
{"dev.loopmath.experiment": {"goal": {"kind": "cheapest_within_margin", "score": "quality", "cost_cap_usd": null, "margin": 0.025, "accept_at": null, "base": "old"}, "candidates": [{"name": "old", "base": true, "parts": {}, "cost_hint_usd": null}, {"name": "new", "base": false, "parts": {"prompt": "v3"}, "cost_hint_usd": null}], "scoring": [{"name": "quality", "scale": "linear", "range": [1, 5], "better": "higher"}], "usd_per_point": null, "usd_per_minute": null, "budget": {"usd": 40, "runs": 60}, "sure": null, "min_runs": 6, "held_back_use": "none", "criteria": [], "task_weights": {}, "seed": 0, "input": {"id": "tone-1"}}}
```

### `dev.loopmath.log`

`run` is the id of the run's line, which is the run's id everywhere but inside the document. `lines` are the ids of every line folded in. `experiment`, `arm`, `task` and `pair` are its key; `replaces` the run it retries; `harness` a harness that the row gave as text.

```json
{"dev.loopmath.log": {"run": "run_5f0c1b2a9d3e", "lines": ["run_5f0c1b2a9d3e", "s-9"], "at": "2026-11-24T09:59:10+00:00", "status": "done", "experiment": "tone-1", "arm": "new", "task": "t1", "pair": "t1#1"}}
```

### `dev.loopmath.chosen`

The row's `chosen`. `by` is `plan`, `draw` or `person`; `p` the chance of a draw; `predicted` the quality the belief expected when the run was handed out.

```json
{"dev.loopmath.chosen": {"by": "draw", "p": 0.125, "predicted": 0.62}}
```

### `dev.loopmath.asked`

How the run counts (`spec/log.md` section 2). It is shown to people. The rules read the log again and never this key.

```json
{"dev.loopmath.asked": {"used": true, "counts": ["own", "not asked"]}}
```

### `dev.loopmath.cost`

The run's dollars, exactly. `source` is `paid` for a stated amount and `worked_out` for one priced from tokens, with the sha256 of the price table in `prices`; all three are null when the dollars are not known. `contracts.cost.run_usd` is the only way to read them back. On an attached document it is honored: a paid amount stays exactly as it is, and one that was worked out is worked out again with the price table of now when the document's tokens and models allow it.

```json
{"dev.loopmath.cost": {"usd": 0.0000004, "source": "paid", "prices": null}}
```

### `dev.loopmath.reading`

On a signal: the members of a reading that a signal has no place for. Its name, value, scale, direction, time and judge are in the signal, and its range in `dev.loopmath.judge`. `contracts.readings.to_signal` and `from_signal` are the only code for it.

```json
{"dev.loopmath.reading": {"run": "run_5f0c1b2a9d3e", "by": "model", "criterion": "tone", "sd": 0.1, "call": "1", "rubric": "r@2", "cost": {"usd": 0.004}}}
```

## 2. Keys in use before the log

They keep their meaning. Their schemas are loose: an object, or anything. One more kind of key, `dev.loopmath.adapter.<name>`, is written by the importer of that name and not checked.

| Key | On | Holds | Written by | Read by |
|---|---|---|---|---|
| `dev.loopmath.pair` | run | pair, arm and experiment of the run | harness_runs.ocp, compare, screen | compare, gate, screen |
| `dev.loopmath.harness` | run | the harness record (spec/harness.md) | harness_runs.ocp, store | belief |
| `dev.loopmath.judge` | signal | the range of a linear score | contracts.readings.to_signal, harness_runs.ocp, flows | flows.judges, ocp.conformance |
| `dev.loopmath.flow` | flow | the arm a row of an old flow named | harness_runs.ocp, flows | flows |
| `dev.loopmath.simulate` | run | the mark of a simulated run | flows.simulate, harness_runs.ocp | ocp.conformance |
| `dev.loopmath.store` | run | state and revision in the old store | store | store |
| `dev.loopmath.match` | attempt | where an attempt's session came from | store | logmatch |
| `dev.loopmath.import` | run | what an import kept and who stored it | store | store |
| `dev.loopmath.rule_change` | run | the acceptance rule before it moved | store | store |
| `dev.loopmath.rule` | acceptance_rule | how a rule is read | belief | belief |
| `dev.loopmath.check` | run | check, arm and pair | compare | compare |
| `dev.loopmath.screen` | run | screen, arm and pair | screen | screen |
| `dev.loopmath.frontier` | run, row | frontier, trial, setting and task | frontier | frontier |
| `dev.loopmath.gate` | run | arm and pair of an old gate | none found | compare, gate |
| `dev.loopmath.onboard` | document, run | how an onboarded run was grouped | onboard | onboard |
| `dev.loopmath.logmatch` | cost | how sure a match of logs to an attempt is | logmatch, onboard | ocp.conformance, store |
| `dev.loopmath.model_tokens` | cost | tokens by model | logmatch, onboard | belief, store |
| `dev.loopmath.share` | run | what a shared run's sender said | share | share |
| `dev.loopmath.gate_rules` | control | the rules of a workflow's gates | ocp.emit, flows, priors | workflows, ocp |
| `dev.loopmath.hypothesis_edits` | flow | the edits a hypothesis names | flows | flows |
| `dev.loopmath.prefill` | flow | where prefilled values came from | flows | flows |
| `dev.loopmath.plan_conditioning` | run, slate, receipt | how backlog picks were conditioned | recommend | recommend |
| `dev.loopmath.migration` | run | the version a document was migrated from | ocp.migrate | ocp |
| `dev.loopmath.inferred` | edge, attempt, run | how sure an inferred value is | ocp.migrate | ocp |
| `dev.loopmath.prior` | run | details of a run of the shipped prior | priors | priors |
| `dev.loopmath.subagent` | attempt | a sub agent's attempt | priors | priors |
| `dev.loopmath.multi_effort` | attempt | an attempt with several efforts | priors | priors |
| `dev.loopmath.infra_error` | run, attempt | a crash that was not the agent's | priors | priors |
| `dev.loopmath.shared_across_runs` | attempt | a plan several runs share | priors | priors |
| `dev.loopmath.tokens_unknown` | cost, attempt | why tokens are missing | priors | priors |
| `dev.loopmath.eval` | run, document | judge study ids | eval.adapters.ocp | eval |
| `dev.loopmath.eval.ocp` | run, document | what an import kept of a document | eval.adapters.ocp | eval |
| `dev.loopmath.graph` | run, node, attempt, edge, document | session graph data | graph | graph |
| `dev.loopmath.artifact` | artifact | session graph data of an artifact | graph | graph |
| `dev.loopmath.rq1` | run, task | an older experiment's horizon | none found | belief, priors |
| `dev.loopmath` | run | an earlier state key | none found | store |
