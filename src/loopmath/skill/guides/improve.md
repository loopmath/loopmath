# Let a loop improve a config

Propose edits to the config the user runs, run them, keep the edits that help, and go on from there. Each lap is one experiment of `loopmath guide check`, whose base is what was kept so far. Read that topic first.

The members of every file and line named here are in `loopmath guide files`. Do not run `--help`.

## 1. The first lap

Define an experiment whose base is the config the user runs today, with its parts. Each edit is a part with a value, such as `"tone": "warm"`. A part the base does not list is off.

```json
{"id": "lap-1",
 "tasks": {"ids": ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12"]},
 "candidates": [{"name": "base", "base": true, "parts": {"prompt": "v1"}}],
 "goal": {"kind": "best_under_cost", "score": "quality"},
 "scoring": [{"name": "quality", "scale": "fraction"}],
 "budget": {"runs": 96}}
```

```sh
loopmath experiment define --file lap-1.json
```

## 2. Propose candidates

Anyone may propose: the user, the user's own agent, or loopmath. loopmath has three ways:

```sh
loopmath generate edits --experiment lap-1 --part tone warm --part length short --part examples three
loopmath generate screen --experiment lap-1 --part tone warm --part length short --part examples three
loopmath generate grid --experiment lap-1 --part tone warm plain --part length short long
```

- `generate edits`: the base with one edit, for each edit.
- `generate screen`: candidates that each have about half of the edits on. Few candidates tell what each edit does. Use it with many edits.
- `generate grid`: every mix of the values.

Each prints its candidates and adds nothing. Add `--add` to add them to the experiment. A candidate proposed some other way joins with `loopmath experiment add --experiment lap-1 --file candidate.json`.

An agent that proposes edits itself can read a short report of what is known so far:

```sh
loopmath describe --experiment lap-1 --for proposer
```

## 3. Run the lap to its end

Run the loop of `loopmath guide check` until `next` says `stop`. Then show the user `stop.verdict`, `stop.candidate` and `stop.grounds`, and `loopmath describe --experiment lap-1`, which gives each part's effect with its range.

When the user adopts, write it:

```sh
loopmath next --experiment lap-1 --json > answer.json
loopmath next act --did adopt --by ana --answer answer.json
```

## 4. The next lap

Start the next lap from the last one. Its tasks, goal and scoring stay. Only the members in the file change: here the candidates, whose base is now what was adopted.

```json
{"candidates": [{"name": "base", "base": true, "parts": {"prompt": "v1", "tone": "warm"}}]}
```

```sh
loopmath experiment define --from lap-1 --id lap-2 --file lap-2.json
```

Then propose, run and act again. Stop when a lap ends with `keep` or `undecided`, or when the user says so.

## Rules

- A lap's verdict holds for that lap's base. Never carry a verdict of one lap into another.
- An edit that did not help is not tried again in the next lap unless the user asks.
- Keep the number of candidates in one lap small for the budget: each needs runs of its own before it can win.
