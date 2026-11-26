# Changes to the contracts

What changed in the shared code after a stage was tagged: `loopmath/contracts/`, the shared helpers of the commands
(`loopmath/cmd/common.py`) and the application (`loopmath/app.py`). One line for each change, the newest stage last.
A lane reads the lines after the tag it starts from. Each change has a test in `tests/contracts/`.

This file is not packaged.

## After `stage-1`, in `stage-2`

Asked for by the lanes of stage 2 in their reports, or found by their reviews. The commit is on `rewrite-05`.

### Interfaces

- `Store.rebuild(log, prices)` is new, and `FakeStore` has it: throw away what was folded and fold again, whatever
  the stamps say; the kept answers stay. `self rebuild` calls it. `StoreContract` tests it on every store. (`903a37e`)
- `Scorer.score`: the docstring says what the sd of a quality means. It is the judges' part alone. With one judge
  per run a scorer cannot tell the judge's noise from the spread between runs, and the sd holds a part of both; an
  engine that is told the spread between runs must not add such an sd to it. No code changed. (`838738d`)
- `ScoreResult`: the docstring says when a judge's bias and noise are None. (`41a66fa`)

### Answers and the pipeline

- `pipeline.next_answer` and `pipeline.describe_answer` read the stamp once, make the key of it, and keep the
  answer only when what it was made from is still what the store holds at that stamp. A kept answer of another
  stamp is not served. After three tries the call raises `pipeline.Moved`, and a command exits 4. (`d680341`)
- `pipeline.is_of(seen, store, as_of)` is that check, for any command that keeps what it makes. `score show` uses
  it. (`d680341`, `41a66fa`)
- `pipeline.key_of` names the key under which an answer is kept. (`4d33538`)
- `answers.criteria_means` leaves out a run the belief does not use, and holds a candidate that is not listed
  after the listed ones. (`214f158`)
- `answers.engine_says(engine, names)` is the one place for the engine's notes, a misfit and a prior alone. `next`
  and `describe` both use it. (`41a66fa`)

### Warnings

- `run_not_asked` says how many of the runs the belief uses, counted from the rows handed to the engine:
  "runs of {experiment} that were not asked for: {count}; the belief uses {used} of them".
  `state.not_asked_warning(state, experiment, used)` makes it, and `next` has it too. (`214f158`, `10458a4`)
- `run_of_no_experiment` is gone. The count is `numbers["runs"]` of the report on everything, and its text prints
  it. (`41a66fa`)
- `warnings.about(report, experiment)` is the public rule of which store warnings belong to an experiment.
  (`41a66fa`)
- The hint of `torn_line` says on which machine `record repair` cuts it. (`41a66fa`)

### What is printed

- The text of `next` and of `describe` has a line `fit` with the engine and the kind of the fit. (`214f158`)
- The text of `describe` gives the count of runs of each candidate that is not listed, when the describer gives the
  count. (`214f158`, `ff54187`)
- Under the base, `sure` says that it is the base. An engine with no check of the fit is said once, and not under
  every candidate. (`41a66fa`)
- `goals.describe_goal(experiment, written=None)` prints every digit of a number, names a score for which lower is
  better as the quality in it, and takes a number as written. (`41a66fa`)

### Input and lines

- `experiment.input_problems` names the member for a score's name that is a list or an object, for task ids that
  are not text, and for text with half a character in it. It raised before. `usd_per_point` times the range of the
  score has the same largest value as every amount. (`f0168d6`)
- `values.loads` is the one reader of JSON text. A value nested deeper than 100 is refused, the same on every
  version of Python. `lines.check_line` holds the same rule for a line that is given as an object. (`f0168d6`)

### The shared helpers of the commands (`cmd/common.py`)

- `read_json` refuses a member given twice. `read_lines` cuts a file as the log cuts its own, and changes no
  byte. `append` ends with words when the log cannot be written. (`f0168d6`)
- An `OSError` that reaches the entry point is said in words, with the file. (`d680341`)
- `printable(line)`: a line whose kind or id has half a character in it is refused as its text, by itself, in
  every command that appends. (`6a937ab`)

### The application (`app.py`)

- A station that is merged is the default of `build`. All seven are real now: `designer`, `policy`, `describer`,
  `scorer`, `log`, `store`, `engine`. A test that needs a fake names it: `build({"engine": "fake"})`.
- `tests/contracts/` runs under a fixture where nothing is real, since those tests hold the fakes to the last bit
  of a number. (`ff54187`)
- `[log] writer` in the root config is read by the application and handed to the log's factory as `writer`. A log
  reads no config itself. (`254da6a`, `6a937ab`)

## After `stage-2`, in `stage-3`

Asked for by the lanes of stage 3 in their reports, or found by their reviews. The commit is on `int-stage3`.

### Interfaces

- `LoopState.rows` is new: the scored runs as the engine takes them, one `RunRow` per run, set by
  `pipeline.look_at`. A describer reads what a run showed there, and does not make it again from the readings. It
  is None for a state that nothing scored. (`7cdf58e`)
- `Design.terms` is new: what each column marks, in the order of `columns`. An entry is the terms the column is
  the product of, each `{part: value}`. `Design.part_of(column)` gives the part and the value of a column of one
  part, else None. `DesignerContract` holds the rows of every designer to its terms. An engine takes a column for a
  tuned one by its part, and no longer by equal row values. (`c2c7063`)

### Readings

- `readings.select` groups by run, judge, rubric and call, where stage 2 took the newest reading of a judge on a
  run. Each used item is what one judge said of one run in one call, and carries `rubric` and `call`. Of two
  readings of one call the newer is used and the other is skipped as a repeat. A scorer averages the calls and
  takes two versions of a rubric for two judges. (`1b4bdd1`)

### The report on everything

- `pipeline.scored(app, experiment, table)` is the half of a look that reads, scores and designs one experiment,
  with no belief; `pipeline.look_at` is that and the belief. `describe` with no experiment now hands the describer
  an overview whose states come from it (`pipeline.look_at_all`): each state has its scored runs in `rows` and the
  warnings of a look. Before, those states were not scored. It scores every experiment at each call, and the
  answer is not kept. (`7aa3f95`)

### Plugins

- `PluginHost.added` is in the protocol: what was added, under `("command", group, name)`, `("generator", name)` or
  `("adapter", name)`. Whoever uses a plugin's generator or adapter reads it there; there is no `generators()`.
  (`8eedf48`)

### Priors

- `PriorSource` names `shared(experiment=None)` and `documents(experiment=None)` beside `statements(experiment)`.
  `statements` is what the engine of one experiment takes; `documents` is what an engine over everything takes, the
  runs of the shared priors that are active, each with its source; `shared` lists those shared priors for a person.
  The fake gives none. (`6b9c61b`)
- The units of a statement are in the docstring of `PriorSource`: a quality is on 0 to 1 and higher is better, also
  as a difference from `versus`, and may be exactly 0 or 1; under `cost_per_accepted` it is the share accepted; a cost
  is the dollars of one run. Whoever takes a customer's number converts it at the door. (`6b9c61b`)
- The factory of `prior_source` is called with the log and the root folder, `(log, home)`; `home` may be None. The
  salt of what was exported is kept under the root folder, and the log may be elsewhere. (`6b9c61b`, and the
  line in `app.py` at lane `prior`'s merge)


### Self

- The entry point tells the caches the root folder of each command (`ingest.base.use_home`), and takes it back when
  the command has ended, so that a process that runs more commands starts each one clean. A command no longer has
  to do it. (`tests/contracts/test_contracts_cmd.py`, at lane `self`'s merge)
- After a command the command line asks `update.after_command` whether a newer loopmath is out, as today's does. A
  caller that brings its own application, as every test and the kit do, never asks. `update` is the one module of
  today that the skeleton of `cmd` may import. (`tests/contracts/test_contracts_imports.py`)
- `open_app(args, app, checked=True)`: with `checked` false a config file that cannot be used does not stop the
  command at the door. The entry point passes false for `self config` and `self doctor`, which say what is wrong
  with that file or mend it. A `BadConfig` that such a command meets later ends it with the same words.

### Engine parts

- `RunRow` has three more members, each None when it is not known: `at`, the time of the run as the log has it;
  `usd_source`, `paid` or `worked_out`; and `usd_prices`, the digest of the price table that worked out dollars
  were worked out with. `Run` in `state` has the last two too. A row made by hand may leave them out.
  (`test_a_row_says_when_its_run_was_and_where_its_dollars_come_from`)
- `pipeline.stated(app, experiment)` gives the stated priors as an engine takes them: in the order of what they
  say, and not of the lines that state them. The id of a line holds the time it was written at, so the same priors
  came in another order in another log, and an engine that takes them one after the other drew other numbers.
  `look_at` and the kit use it. (`test_an_engine_takes_the_stated_priors_in_the_order_of_what_they_say`)
- The full fit of an engine that has one is `refit()`; after it `fit_kind` is `full`. The contract class of an
  engine tests it where it is there. (`EngineContract.test_an_engine_with_a_full_fit_says_so_after_it`)
- `state.ON_THE_END` (1e-9): a quality this close to 0 or 1 is on the end. The scorer and the engine each held the
  number, since a station may not import another; now both read this one, so that they cut at one place. No
  behaviour changes. (`test_the_scorer_and_the_engine_put_a_quality_on_the_end_at_one_place`)
- Docstrings only: `plan_price` names a stated cost and the price of a model in its order; a row of a `Design` is 1
  or 0 for each column; the `sd` of a statement is in the units of its `value`, and a statement on a `part` or a
  cost against `versus` has no meaning yet.

### Experiment full

- `lines.candidate_problems` names the known member that an unknown one is close to, as the check of an experiment's
  input does. (`test_an_unknown_member_of_a_candidate_that_joins_is_named_with_the_word_that_was_meant`)
- Not done: an input member that states the spread of a part. A part has a known spread when it names a model or an
  effort, or when a stated prior names it; that is the one door.
- No change: `parts_nearly_together` stays a warning that the lane registers, and the order of `criteria` is the
  order of `Experiment.criteria`.

### Engine main

- The application has one more interface, `everything`: `(app) -> Engine`, one engine of everything that the log
  holds, made when it is asked for, or None. `App.everything()` asks for it. The fake is `fakes.no_everything`,
  which gives none. `pipeline.describe_answer(app, None)` hands it to the describer in place of None, and makes the
  answer again when the store moved meanwhile. The real one is `engines.main_fit.everything`.
  (`test_a_report_on_everything_gets_the_engine_of_everything_that_the_application_has`)
- `live_belief` has a real one: `engines.main_fit.live_belief`. The engine of one experiment stays the frontier's.
- The text of a report on everything has no `sure` line under a candidate: the report has no goal, and `sure
  unknown` read as a fault. The JSON is as it was. (`test_the_text_of_describe_says_in_plain_words_what_is_no_fault`)
- Not done: no command asks for the full fit of everything (`everything(app, full=True)`). `self refit --full` makes
  the full fit of each experiment's engine, as before.

### Decide many

- Docstring only: the `chosen` of a run may hold further members that a policy adds, such as `block`. The check of a
  line took them already. (`test_the_chosen_of_a_run_may_hold_more_than_the_contract_names`)
- `goals.left_with_takes(experiment, engine, state)` is new, and is the `budget` of every answer of `next` and of
  `describe`: `goals.left`, less what the runs that a take holds and that are not here yet were planned to cost
  (`goals.taken_usd`). A take keeps its answer, and with it `numbers.planned_usd`. It is the rule of the lane's
  `decide/purse.py`, so `next` and `describe` show the same dollars left while runs are out. `goals.left` is as it
  was, and `verdict` and `fits` read it: the planned dollars of a run that is still out do not end an experiment.
  `experiment show` prints `goals.left`, so it shows the dollars with nothing taken off.
  (`test_what_an_answer_shows_as_left_takes_off_what_a_taken_run_was_planned_to_cost`,
  `test_next_and_describe_show_the_same_dollars_left_while_runs_are_taken`)
- Not done, and an engine question: a covariance for the cost of a run.

### Ui

- `ui` left the list of groups that are not built. (`test_groups`)

### Route

- Docstring and one contract test: a `LiveBelief` may have one member more, `state`, the fit that it reads. The
  carried search of `route pick` and `route plan` reads more of the fit than the methods of the interface give, and
  takes `getattr(live, "state", live)`. Where `state` is there, it answers as the belief does. The real one has it
  (`engines.main_fit.MainLiveBelief`); the fake has none. (`test_a_state_behind_it_answers_as_the_belief_does`)
- `route` left the list of groups that are not built. (`test_groups`)
- Not done: the schema `loopmath.pick/1` is not named here. Only `route` reads picks from the log.

### Docs

- `guide` left the list of groups that are not built. No group is on it now. (`test_groups`,
  `test_the_module_runs`)
- `guide` goes on with a config file that cannot be used, as `self config` and `self doctor` do: it reads no config
  and no log, and it is what an agent turns to when something is wrong. The lane asked for it (its request 2).
  (`test_a_config_file_that_cannot_be_used_stops_every_command_but_those_that_mend_it`)
- Not done: `self doctor` still stops on a config file that is not TOML or that holds a wrong type, and names the
  file and the place. The test above already holds that for every command but the guide.


### Errors

- The stop of an answer of `next` has one member more, `looks`: the looks its line was read with, `{nth, planned}`,
  or null when the policy gave none. `goals.verdict` puts the looks it was asked with into the `Verdict`, and
  `next_answer` writes them, so no policy changes. `answers.looks_of(stop)` gives them back as `goals.Looks`. The
  lane's table of lines depends on the looks a policy plans, so who reads a line again must read it with the same
  looks (the lane's request 6). (`test_a_stop_states_the_looks_its_line_was_read_with`,
  `test_looks_that_cannot_be_are_a_problem_of_the_stop`,
  `test_a_verdict_carries_its_looks_which_change_nothing_else_yet`)
- A decision keeps the line and the looks of the stop it acted on, also when it went against the answer. Before, a
  decision against the answer read the line again with no looks. With no stop in the answer it still does, and
  states no looks. (`test_a_decision_keeps_the_line_and_the_looks_of_the_stop_it_acted_on`,
  `test_a_decision_on_an_answer_that_did_not_stop_states_no_looks`)
- The tests every policy must pass read the verdict again with the looks of the stop, and hold that the line of the
  stop is `goals.line_for` with those looks. The kit's shared check reads the verdict the same way.
- The table of lines is in, as `contracts/error_rates.py`: the lane's measured `LINES`, by goal, wanted error rate,
  number of candidates and number of looks, and `line`, which reads it. `goals.line_for(experiment, looks)` gives the
  experiment's own `sure` when it states one, and else the table's line for the goal, the candidates (the base
  counted) and the looks the policy plans, at a wanted rate of 0.05. With no looks, or with no plan, it is the line
  of the most looks the table holds. The flat `goals.LINES` is gone. Plan 03 section 4.3 ordered this (the lane's
  request 1). (`tests/contracts/test_contracts_error_rates.py`,
  `test_the_line_is_read_from_the_table_by_goal_candidates_and_planned_looks`,
  `test_more_looks_can_turn_a_verdict_into_none`,
  `test_a_line_that_the_experiment_states_is_its_line_at_every_look`)
- The table stands in two places, here and in `loopmath.errors.table`, which fills it from a study. A test holds
  that they are the same. (`tests/integration/test_the_table.py`)
- A note in the docstring of `FakeLog`: a log with a folder is shared by folder for the life of the process (the
  lane's request 5).
- The kit holds the rate to the table's target: over the plays with a base where no candidate truly meets the goal,
  taken together, one is adopted in at most the wanted rate of the table, with room for what few plays can say.
  The study calls 0.05 a target, not a bound (`docs/error-rates.md`), so the kit does not hold it setting by
  setting. It holds it only over plays of the real engine and the real policy, which the table was measured on:
  the fake engine holds a spread of its own for a run (0.1), which is not the kit's (0.15), and so it is surer
  than it may be. Before, only a clear loss had a limit, a first guess of 0.05.
  (`test_where_no_candidate_meets_the_goal_adoptions_are_held_to_the_target`)
- Not done: the experiment has no field for a wanted rate of its own (the lane's request 2). Every experiment gets
  the table at 0.05, or the `sure` it states, and for that no rate was measured.
- Not done: `goals.meets` still takes a candidate that is exactly the margin worse as within the margin (the lane's
  request 3). On the draws of a belief that never differs from the strict reading. Capability test 3 says why it
  counts an adoption at that truth as wrong.
