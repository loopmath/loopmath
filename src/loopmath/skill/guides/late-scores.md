# Scores that come late

A judge may score a run hours or days after it ended: a model judge in a batch, a person in a review, a test that runs at night. loopmath takes each score whenever it comes. This topic adds to `loopmath guide check`; read that first.

The members of every line named here are in `loopmath guide files`. Do not run `--help`.

## 1. Name the judges in the input

```json
{"id": "tone-1",
 "tasks": {"ids": ["t1", "t2", "t3", "t4", "t5", "t6"]},
 "candidates": [{"name": "old", "base": true}, {"name": "new", "parts": {"prompt": "v3"}}],
 "goal": {"kind": "best_under_cost", "score": "quality"},
 "scoring": [{"name": "quality", "scale": "linear", "range": [1, 5]}],
 "judges": [{"id": "j1", "by": "model", "score": "quality"}, {"id": "ana", "by": "person", "score": "quality"}],
 "usd_per_minute": 1.5,
 "budget": {"runs": 24}}
```

With no `judges`, there is one judge, `outcome`: the score on the row.

## 2. Record the run first, the score when it comes

Record the row as soon as the run ends, with no `outcome`. When a judge scores it, write a score line that names the run by its id:

```json
{"schema": "loopmath.log/0.1", "kind": "score", "id": "s-j1-run_4f0097dadf1d", "run": "run_4f0097dadf1d", "judge": "j1", "by": "model", "name": "quality", "value": 4, "scale": "linear", "range": [1, 5], "at": "2026-11-25T18:00:00-08:00", "cost": {"usd": 0.004}}
```

```sh
loopmath score add scores.jsonl
```

One reading can also be given with options, with no file:

```sh
loopmath score add --run run_4f0097dadf1d --judge ana --by person --name quality --value 4 --range 1 5
```

- A score may come before its run is recorded. It waits, and is used when the run is there.
- `value` null means the judge ran and gave no score. It is never 0.
- `sd` is the judge's own uncertainty, when it states one, on the scale of the value.
- `cost.usd` is what the reading cost; `cost.minutes` is a person's time, priced at `usd_per_minute`.

## 3. What `next` does meanwhile

`next` may hand out more runs while scores are out. When it has nothing it would run before a score comes, it answers `wait`: `wait.reason` says why, and `wait.blocking` lists the runs it waits for. One judge's score is enough for a run to count; a second judge's score changes that run's quality when it comes.

## 4. Repeats and corrections

- **A second reading** of a run by the same judge, such as a second call of a model judge, is a new line with another `call`. The readings of different calls are pooled: each counts toward the run's quality. Within one call, rubric and criterion, a newer reading takes the place of the older.
- **A correction** is a new score line on the same run with `replaces` set to the id of the reading it corrects, and with that reading's `call`, `rubric` and `criterion` when it has them; the reading it names is no longer used. A correction that leaves them out is a reading of another call, and takes the place of that call's reading: of a reading 0.2 with no `call` and a reading 0.8 with `"call": "again"`, a correction of the 0.8 to 0.6 that leaves out `"call": "again"` drops the 0.2 too, and quality is 0.6, not 0.4. A score that came on the row has the id `RUN#outcome/JUDGE/NAME`, such as `run_4f0097dadf1d#outcome/outcome/quality`, and `loopmath score show --experiment ID --json` lists the id of every reading. Never record a second row to correct a score: it counts the run, and its dollars, twice. Nothing is ever edited.
- **Criteria:** a judge that scores criteria writes one line per criterion, with `criterion`. With no total from the judge, the total is the mean, weighted by `criteria` in the input.

```sh
loopmath score show --experiment tone-1
```

It shows each run's readings and quality, and each judge's bias and noise.

## 5. A late score and a decision

A late score changes what `next` says while nobody has decided. Once the user acted (`next act`), the decision stays: later scores never change it. `loopmath describe --experiment tone-1` says, under `was right`, whether the decision still holds on what came after.
