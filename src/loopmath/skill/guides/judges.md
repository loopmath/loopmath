# Judge tools

Which judge to trust, how many times to ask it, and which runs a person should score. Two ways in: the judges of an experiment, and a judge study on its own.

The members of every line named here are in `loopmath guide files`. Do not run `--help`.

## 1. The judges of an experiment

When the experiment names several judges (`loopmath guide late-scores`), every reading goes to the log with `score add`, and loopmath learns each judge's bias and noise from the runs they share:

```sh
loopmath score show --experiment tone-1
```

It shows each run's readings and its quality, and each judge's bias and noise. A noisy judge counts for less. A numeric score on a row or from a judge carries scoring uncertainty even when it is 0 or 1. When a selected row records `outcome.accepted`, that pass or fail supplies the run's quality once, with zero scoring error.

To record how the judge ran, include a `setup` object on its score line or pass the object with the reading's options. For example, add `--setup '{"model":"reader","config":{"temperature":0}}'` to `loopmath score add`. The log keeps these settings for later inspection. They have no effect on the fit.

## 2. A judge study

A judge study is a set of runs scored by several judges, often more than once, to learn how good each judge is. It is kept apart from every experiment: its readings are never evidence for a verdict.

A study comes into the log from a folder:

| File | Holds |
|---|---|
| `rubric.json` | the rubric: its criteria, their scales, and how they make a total |
| `judges.json` | each judge: model, person or program, its family and its cost |
| `runs.jsonl` | the runs that were scored: their input and their arm |
| `scores.jsonl` | one reading per line: run, judge, criterion, value, call |
| `pairs.jsonl` | comparisons of two runs, when judges compared |
| `items.jsonl` | check items per case, when the rubric has them |
| `value.json` | weights on final components and gates on scored steps, for `score trust` and `score steps` |

For a script, use `"kind": "program"` in `judges.json` and `"by": "program"` on a score line. Both inputs accept `command` as an alias. Exported study files use `"kind": "command"`, and the log records `"by": "program"`.

To see a complete folder, write a made up one with a known truth, and take it in:

```sh
loopmath score simulate --list
loopmath score simulate gated --out study1
loopmath score study import study1 --study judges-1 --allow-simulated
```

`--allow-simulated` is only for made up studies. A real study's folder holds the user's own runs and readings, member by member as the made up one does. `loopmath score study export --out FOLDER` writes a study of the log back as a folder.

When the runs are already in an experiment, recorded with their `stages` and with score lines from the judges, there is no folder to write: `loopmath score study from-experiment EXPERIMENT --study ID --rubric rubric.json --judges judges.json` makes the study from those lines. A reading of an earlier step is a score line with `step` and a score name the experiment's goal does not read. Run it again as runs come in.

## 3. Check, fit and read

```sh
loopmath score study check judges-1
loopmath score fit judges-1 --allow-simulated
loopmath score judges judges-1
```

`judges-1` is made up, so its fit needs `--allow-simulated`. Leave it out for a real study.

- `score study check` says what the study can tell, and what is missing before a fit can tell it.
- `score fit` fits the quality and judge model. It can take minutes; `--engine laplace` is faster and rougher. It prints whether the fit converged. Do not read a fit that did not.
- `score judges` gives each judge's bias, noise and cost, and how many repeats of each are worth paying for.

More reads of a fit:

```sh
loopmath score rubric health judges-1
loopmath score trust judges-1
loopmath score steps judges-1
```

- `score rubric health`: the spread, overlap and weights of the criteria, and what a judge cannot read.
- `score trust`: each arm's value and its chance to pass its gates, with intervals.
- `score steps`: which step of a pipeline drives the final value.

Both read the value file the study came with. Give another with `--value FILE`. Put weights on components scored at `final`. Keep earlier readings for `score steps` to relate to the final output. If a poor earlier result makes the output unacceptable, add a gate with that `step` and `component`. A failed gate gives the run `gated_value` (default 0), so a step can then raise value even when final quality stays the same.

## 4. What a person should score next

```sh
loopmath score labels judges-1 --mode active --n 20 --out plan.json
loopmath score sheet blank --study judges-1 plan.json --out form.csv
loopmath score sheet read --study judges-1 form.csv --plan plan.json
```

- `score labels --mode active` ranks what a person should score or compare next, for the most it teaches per minute, and gives that figure in `scores.per_minute`. It reads the fit, and refuses one that did not converge. A few assignments are drawn at random (`kind` `uniform`), and a few repeat an earlier one (`kind` `repeat`, with no figure).
- `--mode pilot`, the default, ranks nothing: it is a blind random sample, stratified by step, arm and judge score band, for the first labels. It too needs the fit.
- `score sheet blank` writes the form of that plan. The form never names the candidate, so the person scores blind.
- `score sheet read` takes the filled form back into the log.

## Rules

- A study's readings never decide an experiment, even when they are on the same runs.
- `score fit` refuses a made up study unless `--allow-simulated` is given. Never pass it for the user's own data.
- Report each judge's numbers with their intervals. Say "not measured" where the report shows a dash.
