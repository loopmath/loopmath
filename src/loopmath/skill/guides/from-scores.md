# Starting from earlier scores

The candidates often have a history: scores from an evaluation last month, a leaderboard, a person's experience. loopmath can start from that, so the first runs go where they teach most. What is known before counts as no run: a verdict always rests on the experiment's own runs.

The members of every file named here are in `loopmath guide files`. Do not run `--help`.

## 1. From a file of earlier scores

Write one JSON line for each earlier score, with the candidate's name and the value, on the scale of the goal's score:

```json
{"candidate": "small-low", "value": 0.55}
{"candidate": "small-low", "value": 0.61}
{"candidate": "large-high", "value": 0.8}
```

```sh
loopmath prior from-scores --experiment models --file earlier.jsonl
```

- It writes one statement for each candidate: the mean of its scores, and how far off that may be.
- The scores of one candidate weigh as at most `min_runs` runs of the experiment (6 unless the input says). `--weight N` makes them weigh less. Use it when the earlier scores were made on other tasks or with another judge.
- Running it again with the same file writes nothing.
- Name the experiment's candidates as the input names them. A score of a name that is no candidate is refused.

## 2. From what someone knows

When there are no scores, but someone knows something, state it with how far off it may be, as one standard deviation:

```sh
loopmath prior state --experiment models --about quality --candidate large-low --versus small-low --value 0.1 --sd 0.05 --by ana --why "the eval of 2026-10"
loopmath prior state --experiment models --about cost --candidate large-low --value 0.3 --sd 0.05 --by ana --why "last month's invoice"
```

- `--about quality` with `--versus NAME`: how much higher the first candidate's quality is than the other's, in the units of the score. Without `--versus`: its quality.
- `--about cost`: the dollars of one run. A cost stated this way plans runs, and never takes the place of dollars recorded on rows.
- A small `--sd` is a strong statement. It weighs as many runs. State only what the user stands behind, and say in `--why` where it comes from.

## 3. See and take back

```sh
loopmath prior show --experiment models
loopmath prior remove STATEMENT_ID
```

`prior show` lists each statement with where it came from, and the data that ships with loopmath. `prior remove` takes a statement out by the id `prior show` prints. The line that stated it stays in the log, and a line that removes it is added.

## 4. Shared runs of another organization

A team can share what its runs say, and another can start from that. For each run the file holds its outcome, score values, dollars and status, and these labels: the names of its scores; the task's type, subtype and features; the workflow, its steps and their roles, artifacts, edges, gates and rescue; and for each setting its name, harness, model id, family and provider, effort and context policy. A label goes in as written when it is a short identifier (letters, digits and `_ . : + -`, at most 64 characters), and as a salted hash when it is not.

Preview and export both accept `--subtypes hash|guess|full`. With the default `hash`, the whole slash label becomes a salted code. The sender can match it to the original label using the same root folder. With `guess`, short identifier paths such as `configs/release.toml` and `tests/unit` travel as written. A path that looks private is hashed whole, and other unrecognized segments are hashed individually. With `full`, the complete slash label travels as written, including any private path or free text. Labels without a slash use the usual reduction in all three modes. The current importer accepts short identifier paths and can refuse a full slash label containing private text or an absolute path.

Run, task, repository and slate ids and the organization are always salted hashes, salted with a secret made in the root folder at the first preview or export; node and attempt ids are renumbered (`n1`, `a1`). Left out: experiment names, candidate names and parts, titles, options (which hold commands and flags), run times and any other free text. A private model, workflow or step name that looks like an identifier travels as written.

```sh
loopmath prior export --preview
loopmath prior export --out shared.json
loopmath prior import shared.json
```

Show the user the preview before writing the file. Sharing it is the user's decision.
