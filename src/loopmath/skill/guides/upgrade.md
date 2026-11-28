# Moving from loopmath 0.4

loopmath 0.5 keeps everything in one log: a folder of JSON lines files, one for each machine that writes. The root folder of 0.4 is read once, and what it holds is written to the log. Nothing of 0.4 is changed.

## 1. Import the old root folder

```sh
loopmath self import --from ~/.loopmath
```

- Every finished run becomes a run line, with its document. A frontier, a check, a screen and a flow each become an experiment, with their runs in it.
- What is not imported is listed with the reason, such as a run that is still open: finish it with 0.4 and import again. Settings are not copied; set what is still wanted with `loopmath self config set`.
- Importing the same folder again writes nothing new.
- A flow whose runs are in that folder is named with `--flow DIR`, once for each flow folder:

```sh
loopmath self import --from ~/.loopmath --flow ~/work/flows/support
```

Then check what came in:

```sh
loopmath self status
loopmath experiment list
loopmath record check
```

## 2. Install the skill again

The skill of 0.4 names the old commands. Install the new one:

```sh
loopmath self skill install
```

## 3. The old commands, and the new ones

| In 0.4 | In 0.5 |
|---|---|
| `status`, `doctor`, `update`, `config` | `self status`, `self doctor`, `self update`, `self config` |
| `skill install`, `skill uninstall` | `self skill install`, `self skill uninstall` |
| `prices`, `validate-prices` | `self prices` |
| `check-change start`, `frontier init`, `screen start`, `flow init` | `experiment define` |
| `check-change status`, `frontier next`, `screen next`, `rows next`, `flow next`, `gate` | `next` |
| `frontier record`, `flow record`, `rows check` | `record add`, `record check` |
| `outcome`, `flow score`, `eval scores add` | `score add` |
| `frontier report`, `posterior`, `report` | `describe` |
| `runs` | `ui runs`, a page of the runs in the log; `describe` for what loopmath believes |
| `eval scores import`, `eval scores export`, `eval scores check` | `score study import`, `score study export`, `score study check` |
| `eval fit`, `eval judges`, `eval rubric check`, `eval steps`, `eval simulate` | `score fit`, `score judges`, `score rubric check`, `score steps`, `score simulate` |
| `eval value` | `score trust` |
| `prior show`, `prior import-shared`, `prior remove-shared`, `share` | `prior show`, `prior import`, `prior remove`, `prior export` |
| `recommend`, `run start`, `run finish`, `budget`, `workflows list`, `task-types` | `route pick`, `route start`, `route finish`, `route budget`, `route workflows`, `route task-types` |
| `run record` | `record add`, with the finished run as a row: `route finish` only closes a run that `route start` opened |
| `recommend --role` | none yet: 0.5 has no command that prices the models of one role |
| `fit` | `self fit` saves a fit of the store's finished runs. `self refit` fits experiments from the log. |
| `guide` | `guide`, with new topics |
| `run import` | `record add`, which takes the runs as rows; for a run importer, `adapters adapt NAME PATH --rows FILE` writes them, with `--type` and `--repo` in each row; the rows have no field for `--accept-at`, so `--rows` refuses it: keep the OCP output (`--out DIR`) for that. `adapters adapt plugin-eval` takes both, since it applies the threshold to each grade, and writes the experiment of its rows beside them. The rows of `adapters adapt openevolve` and `adapters adapt shinkaevolve` name no arm, the candidate that ran, so `record add` refuses them: they are an export only |
| `ocp validate` | `python3 -m loopmath.ocp.conformance FILE` |
| `analyze`, `graph`, `adapt`, `onboard` | the adapters plugin: `adapters analyze`, `adapters graph`, `adapters adapt`, `adapters onboard` |
| `ocp migrate` | the ocp-old plugin: `ocp-old migrate` |
| `analyze-e0`, `prior build`, `verify-receipts` | the research plugin: `research analyze-e0`, `research prior-build`, `research verify-receipts` |
| `harness` | the harness plugin, with the same verbs: `harness <verb>`; `loopmath self plugins list` lists them |

## What is new

- **One log.** Rows, scores, decisions and experiments are lines in it. A line is never changed; a correction is a new line. The log is the record, and the store is made from it again with `loopmath self rebuild`.
- **Several machines.** Each machine writes a file of its own; folders from other machines are read with `--log DIR` (`loopmath guide files`).
- **One loop for every kind of experiment**: `experiment define`, `next`, `record add`, `score add`, `next act`, `describe` (`loopmath guide check`).
- **The verdict as an exit status**: `next --check` (`loopmath guide pipeline`).
- **Earlier scores**: `prior from-scores` (`loopmath guide from-scores`).
