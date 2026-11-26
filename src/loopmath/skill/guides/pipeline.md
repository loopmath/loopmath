# The verdict as a step in a build pipeline

A build pipeline, such as a CI job on each change to a prompt, can let loopmath decide whether the change goes in. The job defines an experiment for the change, runs the loop of `loopmath guide check` to its end, and reads the verdict from the exit status. Read `loopmath guide check` first.

The members of every file named here are in `loopmath guide files`. Do not run `--help`.

## 1. One experiment for each change

Keep one experiment that was set up by hand, with the tasks, the goal, the scoring and the budget. For each change, define a new experiment from it. Only the members in the changes file are replaced; the rest is copied.

```json
{"candidates": [{"name": "main", "base": true, "parts": {"prompt": "v2"}},
                {"name": "change", "parts": {"prompt": "v3"}}]}
```

```sh
loopmath experiment define --from prompt-v2 --id prompt-v3 --file changes.json
```

- Give each change an id of its own, such as the commit it is about.
- Running the same step again changes nothing, so a job that is run twice is safe. Another changes file under an id that exists is refused.

## 2. Run the loop

The job asks `next`, makes the runs it lists, records their rows and scores, and asks again until `action` is `stop`. The loop is the one of `loopmath guide check`. With several runners in one job, each takes its runs with `--take`.

While scores are out, `next` may answer `wait`. The job may end there, and a later job goes on from the log.

## 3. The exit status

```sh
loopmath next --experiment prompt-v3 --check
```

It prints the answer as `next` does, and says it in the exit status:

| Exit | Means |
|---|---|
| 0 | a candidate is adopted, or is the best |
| 10 | the base is kept |
| 11 | the search ended, and nothing is sure enough |
| 12 | there are runs to make, or scores to wait for |
| 1 | the command parsed, but what it asks cannot be done |
| 2 | the command line does not parse, such as `--candidate` with no name, or there is no such experiment or candidate |
| 4 | the log kept changing while it read; try again |

To ask about one candidate, name it. Then 0 means that candidate is adopted or is the best, and 10 means the base is kept or another candidate won:

```sh
loopmath next --experiment prompt-v3 --check --candidate change
```

A pipeline step in a shell:

```sh
loopmath next --experiment prompt-v3 --check --candidate change --json > answer.json
```

Branch on its status: 0 takes the change, 10 and 11 leave it out, 12 runs the loop again or waits, and any other status fails the job. Keep `answer.json` with the build: it names the log it was made from in `as_of`, so the verdict can be checked later.

## 4. Write the decision

A pipeline that takes the change writes it, with the answer it acted on, under the name of the job:

```sh
loopmath next act --did adopt --by ci --answer answer.json
```

After that, `next` answers `stop` with the decision, and later scores never change it.

## Rules

- Never pass a verdict of one experiment on to another. Each change gets its own.
- An answer that is `wait` is not a verdict. Do not take or leave out a change on status 12.
