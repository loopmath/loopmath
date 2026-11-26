# Optimize a frontier

Many configs at once, such as three models by two efforts: which is best for the user's goal and budget? This is the loop of `loopmath guide check` with more candidates. Read that topic first; this one says what changes.

The members of every file and line named here are in `loopmath guide files`. Do not run `--help`.

## 1. Name the candidates by their parts

Give each candidate its parts. loopmath fits a term for each part and for each mix of parts, so a run of one candidate teaches it about the others that share a part.

```json
{"id": "models",
 "tasks": {"ids": ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"]},
 "candidates": [{"name": "small-low", "parts": {"model": "small", "effort": "low"}},
                {"name": "small-high", "parts": {"model": "small", "effort": "high"}},
                {"name": "large-low", "parts": {"model": "large", "effort": "low"}},
                {"name": "large-high", "parts": {"model": "large", "effort": "high"}}],
 "goal": {"kind": "best_under_cost", "score": "quality", "cost_cap_usd": 0.5},
 "scoring": [{"name": "quality", "scale": "fraction"}],
 "budget": {"usd": 40, "runs": 120}}
```

```sh
loopmath experiment define --file models.json
```

- **With a base** (`"base": true` on the config the user runs today), the verdict is `adopt` or `keep`, against it.
- **With no base**, the verdict is `best`: the best candidate under the goal. The answer says that no base was named.
- A part a candidate does not list is the same as the base's. A candidate that lists no parts is a config of its own, known by its name.
- Two candidates with other names and the same parts are one candidate to the belief. Every answer warns about it.
- Two parts that always change together cannot be told apart by the runs. When they are a `model` and an `effort`, each keeps a term of its own, since loopmath knows how far each can move quality. Other parts are fitted as one term, and every answer says so.

## 2. Or make the grid

Define the experiment with one candidate, then let loopmath make every mix of the values:

```sh
loopmath generate grid --experiment models --part model small large --part effort low high
loopmath generate grid --experiment models --part model small large --part effort low high --add
```

The first prints the candidates and adds nothing. The second adds them. State `budget.runs` in the input when candidates join later: with no `runs`, the planned size is counted from the candidates the input lists.

## 3. Run the loop

The loop is the one of `loopmath guide check`: ask `next`, make the runs it lists, record the rows and scores, ask again, until `stop`. With many candidates `next` chooses each run by what it is worth: each run in the answer has `purpose` and `chosen`. Copy `chosen` into the row.

## 4. Cost

- `cost.usd` on a row is what the run paid. Write `null` when it is not known. A free run is `0`, and only a free run.
- Under a goal with cost in it (`cost_cap_usd`, `cheapest_within_margin`, `cost_per_accepted`), a candidate needs runs of its own with dollars, and so does the base, before it gets a verdict.
- Before a candidate has runs, `next` plans with a guess of its price: from a part named `model` and the price table, or from `cost_hint_usd` in the candidate. A guess plans runs and never decides. `loopmath self prices` checks the price table.
- When the price table changes, nothing stops. Dollars already recorded stay as paid, and the answer says that prices changed.

## 5. Read the frontier

```sh
loopmath describe --experiment models
```

It gives each candidate's quality and cost with ranges, each part's effect, and the frontier: for each price, the best candidate, and in how many of the belief's draws it is on the frontier.

## Candidates that join later

A candidate may join a running experiment. The tasks, the goal and the scoring stay as they were.

```sh
loopmath experiment add --experiment models --file candidate.json
```

`candidate.json` holds one candidate as the input lists one: `{"name": "medium-high", "parts": {"model": "medium", "effort": "high"}}`.
