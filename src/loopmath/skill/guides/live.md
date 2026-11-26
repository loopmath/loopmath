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
loopmath route start --pick PICK --choice KEY --json
```

`PICK` is the `id` of the pick's answer, and `KEY` the `key` of the choice the user made. The choice `pair` opens two runs; finish each. The open run is kept under the root folder, outside the log, until it finishes. Tell the user its id. Then do the work with the settings it prints.

## 3. Finish

When the work is done, say what it cost and how it ended:

```sh
loopmath route finish --run RUN --usd X --verified tests=pass --json
```

- `--usd X` is what the run cost, in dollars. Leave it out only when the cost is not known: the run is still recorded, with its cost unknown, never zero, and the pick learns nothing of its cost.
- `--status failed` when the agent failed to finish. The default is `done`.
- The outcome is read under the rule the pick was made for. The answer's `rule` lists in `requires` the verdicts it needs (`tests` by default), and in `score` a score target when it has one. Give each of them, with the one flag that fits:
  - `--verified NAME=VERDICT` when a program checked it, such as the tests: `--verified tests=pass` or `--verified tests=fail`.
  - `--reported NAME=VERDICT` when no program checked it and someone reports it, such as the user who ran the tests by hand: `--reported tests=pass`.
  - `--score NAME=VALUE` when the rule has a score target, such as `--score heldout_perf=2412`.

The verdicts that count are `pass` and `accept`, `fail` and `reject`. Under a rule that requires verdicts, such as the default `tests`, a run without one has an unknown outcome, and the pick learns nothing of its success. Under a rule that requires only a score target (`requires` is empty and `score` is set), the score alone decides: at the target or better the run is accepted, else rejected, and without the score its outcome is unknown. Either way a failed run needs them too, so give the verdict of the check, or the score, when it ran:

```sh
loopmath route finish --run RUN --usd X --status failed --verified tests=fail --json
```

It writes one run line to the log, with the run's document. A result that is known only later, such as a review that accepts the change, is a score line on that run, written when it comes (`loopmath guide late-scores`).

## 4. Spend

```sh
loopmath route budget --json
```

It adds up the known costs of every run in the log for the period of the budget (a month by default), experiment runs included, not live work alone, and says what is left of a budget the user set.

## Rules

- Never start a config the user did not choose.
- Record every finished run, the failed ones too, with its dollars and its outcome. A pick learns only from what is recorded.
- A pick is advice for one task, not a verdict. To learn whether one config is better than another, define an experiment (`loopmath guide check`).
