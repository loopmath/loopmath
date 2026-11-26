# Live work

The user has a real task to do now, and wants to know which config to do it with: which workflow, models and efforts. loopmath picks from what the log says, the agent does the work, and loopmath records what happened, so the next pick knows more. loopmath runs nothing.

Live work and experiments share one log. A live run belongs to no experiment, and `loopmath self status` counts it apart. The members of every line named here are in `loopmath guide files`. Do not run `--help`.

## 1. Pick

Describe the task in a few words: its type, its repo and a title.

```sh
loopmath route pick --type TYPE --repo REPO --title "TITLE" --json
```

The answer lists the choices, each with its chance to succeed, its cost per run and its cost per accepted result, and marks the one it recommends. Show them to the user, one line each, and ask one question: which one to start. The pick is written to the log as a decision line with `did` set to `pick` and the whole answer.

To see what can be picked from:

```sh
loopmath route workflows --json
loopmath route task-types --json
```

## 2. Start

```sh
loopmath route start --rec REC --choice KEY --json
```

`REC` is the id of the pick, and `KEY` the key of the choice the user made. The open run is kept under the root folder, outside the log, until it finishes. Tell the user its id. Then do the work with the settings it prints.

## 3. Finish

When the work is done:

```sh
loopmath route finish --run RUN --json
```

It writes one run line to the log, with the run's document. A result that is known only later, such as a review that accepts the change, is a score line on that run, written when it comes (`loopmath guide late-scores`).

## 4. Spend

```sh
loopmath route budget --json
```

It says what live work spent, and what is left of a budget the user set.

## Rules

- Never start a config the user did not choose.
- Record every finished run, the failed ones too. A pick learns only from what is recorded.
- A pick is advice for one task, not a verdict. To learn whether one config is better than another, define an experiment (`loopmath guide check`).
