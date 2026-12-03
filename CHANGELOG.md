# Changelog

## 0.5.3 (2026-12-03)

- When choosing among positive gains whose scores tie or differ by at most one part in a billion relative to the best score, `next` and new adaptive frontiers use a fixed order. Lower planned cost comes first. For equal costs, native planning uses the setting, block length, composition and seeded task order. Adaptive frontiers use the setting, block length and task order.
- When a new frontier has neither a benchmark cost nor a price for a setting, it uses the setting's `cost_hint` if supplied. Otherwise it uses the geometric mean of the positive costs it could resolve for other settings. With no resolved costs it starts at $1 per run.
- GPT names such as `gpt-5-4` find the corresponding dotted price wherever loopmath prices tokens or plans a run. Previously unpriced token records can now acquire dollar amounts. Native plans for `gpt-5-5`, `gpt-5-6-luna`, `gpt-5-6-sol`, `gpt-5-6-terra` and `gpt-6-1-sol` use the current price with wider uncertainty. The historical benchmark tariffs for these five are unconfirmed, and the estimate depends on the other candidates.
- Frontiers saved in 0.5.0, 0.5.1 or 0.5.2 keep their original planning rules when resumed. Opening a new 0.5.3 frontier in one of those versions silently applies that version's planning rules.
- `loopmath record check` recognizes Bedrock and Vertex spellings of Claude models, Claude's `[1m]` suffix and equivalent GPT version spellings. It adds a note when a run and its config name different dated snapshots of the same model.
- The decision thresholds stay at their 0.5.2 values. With the updated planner they gave 36 wrong switches in 1,883 held-out experiments at the default 5% target. Two settings exceeded that target, each at 4 of 60. See the [error-rate study](docs/error-rates.md).

## 0.5.2 (2026-12-02)

- Each run that `loopmath next` hands out has `config`: the base's parts with the candidate's in their place. A runner reads that alone, and no longer merges the parts itself. `parts` is unchanged. A take line keeps the runs it took, so a 0.5.1 reader refuses a take line written by 0.5.2: runners that share one log folder with `--take` upgrade together. 0.5.2 reads the take lines of 0.5.1.
- `loopmath score study from-experiment EXPERIMENT --study ID --rubric FILE --judges FILE` makes a judge study from an experiment's own runs and score lines, so a runner records each run once for `next` and `describe` and for `score fit`, `score steps` and `score trust`. Each run that did not fail becomes a study run with one step per step of the rubric, set from the stage piece of that name (`final`: the piece most runs of the arm end on; `--step STEP=PIECE` names another). Score lines of the judges listed, on the rubric's components, become readings at their `step`. Run it again as runs come in: what the study has is not written again. The study's lines never count for the experiment. Simulated runs are refused unless `--allow-simulated` is given, as for `score study import`.
- `record check` adds `notes`: one for each candidate, part and setting where stages ran another model or effort than the run's config names for their piece or role (`<piece>.model`, `<piece>.effort`, `<role>.model`, `<role>.effort`), compared by canonical name with no provider prefix or release date, and only when the part is a name, with how many runs and the first. Notes are not problems: `ok` and the exit code are as before.
- `experiment define` says to use `best_under_cost` with no `cost_cap_usd` when a goal asks for `best_quality`. The runner guide adds when a run is `failed` and when it is `done` with a low score, how to list a simulated user, the goal kinds, and the loop round's command for a study. The run log spec no longer describes 0.4's `rows check` and `rows next` as commands of 0.5.

## 0.5.1 (2026-12-01)

- Use `program` for a scripted judge in score lines, experiment definitions and `judges.json`. Inputs, including `loopmath score add`, also accept `command`. The log records `program` and exported studies use `command`.
- When a value weight names a component available only on earlier steps, `loopmath score trust` and `loopmath score steps` name those steps. Drop the weight to study how the step relates to final quality. Use a gate when a poor earlier result makes the output unacceptable.

The `judges` guide shows how a gate affects value. The `files` guide shows how to write the judge in an experiment definition.

For an experiment, start with `check`. Use `frontier` to compare several candidates or `improve` to test a series of edits. See `from-scores` for scores you already have and `late-scores` for scores that arrive after a run. Use `pipeline` to act on a verdict in CI, `live` to choose a config for a task, and `upgrade` when moving from 0.4.

## 0.5.0 (2026-12-01)

loopmath 0.5 is one loop for every way of testing a change, on one log. The command line is new: `loopmath guide upgrade` maps each command of 0.4 to its place, and `loopmath self import` brings the data of 0.4 in.

### One log

What changes for you:

- **Everything is a line in one log.** Runs, scores, decisions and experiments are JSON lines in a folder, one file for each machine that writes. A line is never changed: a correction is a new line. Every answer names the log it was made from, so the same log gives the same answer. The lines are in [spec/log.md](spec/log.md).
- **Several machines.** Each machine writes a file of its own, named by `[log] writer` in `config.toml`, else the machine's name. `--log DIR`, given once for each folder, reads folders from other machines beside the local one.
- **The store is made from the log.** `loopmath self rebuild` makes it again; nothing in it is the record.

### The loop

What changes for you:

- **`loopmath experiment define --file FILE`** starts an experiment from one input file: tasks, candidates with their parts, a goal, the scores and judges, a budget. `--from OLD --id NEW` copies an experiment and replaces the members the file holds. `loopmath experiment add` lets a candidate join, and `experiment list` and `experiment show` read them.
- **`loopmath next`** says what to do: the runs to make, with the ids to write on their rows, or wait for scores, or stop with a verdict (`adopt`, `keep`, `best` or `undecided`) and how sure it is. `--take` hands runs to one runner only, among runners that write to one log folder. `--check` says the answer in the exit status: 0 adopt or best, 10 keep, 11 undecided, 12 runs to make or wait for.
- **`loopmath next act`** writes what was decided, with the answer it acted on: adopt, keep, or overrule an earlier decision. A decision stays; later scores never change it.
- **`loopmath record add`** takes rows, one for each run; **`loopmath score add`** takes scores that come later, from several judges, with repeats and corrections. Each names every line it refuses and why, and writes the rest. `loopmath record check` says what is wrong in the log and what waits.
- **`loopmath describe`** shows each candidate's quality and cost with ranges, each task, each part's effect, the frontier and the decisions. `--for proposer` gives a short form for an agent that proposes the next candidates.
- **`loopmath generate edits`, `grid` and `screen`** propose candidates from the base and a list of edits.
- **`loopmath prior from-scores`** starts an experiment from scores the candidates had before it, and `prior state` states what someone knows, with how far off it may be. Neither counts as a run: a verdict rests on the experiment's own runs.

### Judges, live work and pages

What changes for you:

- **Judge tools are the `score` group.** What `eval` did is now `score study`, `score fit`, `score judges`, `score rubric`, `score trust`, `score steps`, `score labels` and `score sheet`. A judge study's readings are never evidence for an experiment.
- **Live work is the `route` group.** `route pick` picks a config for the task at hand, and `route start` and `route finish` record the run, into the same log.
- **Pages are the `ui` group**, and read what the commands read.

### The program

What changes for you:

- **`loopmath self`** holds what is about the program: `status`, `config`, `doctor`, `drill`, `import`, `plugins`, `prices`, `rebuild`, `refit`, `skill` and `update`.
- **`loopmath guide`** has one topic for each thing you want: `check`, `frontier`, `improve`, `late-scores`, `judges`, `live`, `pipeline`, `from-scores`, `upgrade`, and `files` for every file and line they name. The skill sends an agent to them; install it again with `loopmath self skill install`.
- **[docs/integration.md](docs/integration.md)** connects your own agent runner on the new commands, with a made-up runner, its adapter and its loop under `docs/examples/integration/`.
- **The harness and the adapters become plugins.** `loopmath self plugins list` says which there are.

Known limits:

- **The commands of 0.4 are gone.** Scripts that call them stop working. `loopmath guide upgrade` lists where each went.
- **The data of 0.4 is imported once.** Settings are not copied, and a run that was still open is not imported: finish it with 0.4 and import again.

## Unreleased

### Connecting your own agent runner (experimental)

What changes for you:

- **A guide and a worked example.** [docs/integration.md](docs/integration.md) says how a system that runs agents on tasks writes one row of the run log for each finished run: the fields to fill, seven rules a careful log keeps, two ways to make a row, and what the runner must provide. `docs/examples/integration/` holds a made-up runner, a 30-line adapter, a 20-line loop and the log they write. It calls no model. The guide also covers judges (a frozen protocol, scores computed in code, two judges from two model families) and what to read before a gain.
- **`loopmath rows check FILE`.** It reads a run log and checks what its rows must meet together: no run written twice, one config per arm, one run of each arm on a pair, and one task per pair. A problem names its rows and the command exits 1. Otherwise it prints one line per arm: the runs, the scored ones, the failed ones and those of them left unscored, the runs with a complete dollar total and their mean, the score's spread between repeats of a task, and the config's digest. A row with `stages` is priced by the sum of its stages' dollars when every stage has them. `--json` prints one `loopmath.rows.check/1` object. In Python it is `harness_runs.check_log(rows)`. A row that names a flow is grouped under its flow's arm. The spread is given for one kind of score only: an arm whose rows hold a verdict and a score, scores of two names, or one name on two scales, gets none.
- **`loopmath rows next FILE --base A --cand B --tasks T`.** For a loop round your own runner: from the run log, which runs to launch next in the comparison of two arms, or `adopt`, `reject` or `hold`. Each run it lists has a task, an arm and the pair key to write on its row. A row already in the log is never asked for again, so stored base runs are reused and a loop can stop and start at any point. The decision is the gate's, on the pairs with a row from both arms, and the batches follow the gate's looks. `--veto NAME`, repeatable, names a score in `outcome.scores` that must not lose: when the mean adopts while one judge's own gain is below 0, the answer is `hold`. `--margin M` asks another question, for a candidate meant to cost less: is it cheaper, and worse by less than M on the score? It rejects at any look and adopts only at the final one, with every pair scored and priced. The dollars are read on every pair with a row from both arms, so a candidate that clearly costs more is rejected while its scores are still out. `--rule`, `--r-max` and `--experiment` set the rule, the most pairs and the comparison's experiment. A failed run with no verdict is unscored, not rejected. `--json` prints one `loopmath.rows.next/1` object, always strict JSON. It exits 0 for every action and 1 for a log or a comparison it refuses: a rule, an arm, an experiment or a veto name that cannot be used is refused before the first run. In Python it is `loopmath.integrations.runner.ask(rows, tasks, base, cand)`.
- **One dollar reading for a row with `stages`.** `harness_runs.usd_of(row)` gives a row's dollars: its complete `cost.usd`, else the sum of its stages' when every stage has one, else none. `loopmath gate --runs`, `rows check` and `eval scores import --rows` read it. Before, a row with `stages` had no dollar cost for the gate, which decided on the outcomes alone, and the import wrote the sum of the priced stages as the run's `cost_usd` even when a stage had none. One stage without dollars now leaves the row unpriced everywhere.
- **Named scores beside the score.** In a row, `outcome.scores` may hold a score per name, for example each judge's score beside their mean. `loopmath gate --runs FILE --rule score:<name>` compares on one of them. Under the outcome's own name the value must equal `score`, and a rule that names it reads `score` with its `better`, so the direction is kept. A score in `outcome.scores` is on a linear scale: `outcome.scale` is the scale of the outcome's own score only.

Known limits:

- **A row is refused where it was accepted before** in one case: `outcome.scores` beside a score that is not a map of names to numbers or null, or that gives another value than `score` under the outcome's own name.
- **Named scores are read from the rows file only.** On import they are kept with the run, and a rule that names one finds no score in the store.
- **`rows next` plans one fixed order of pairs.** Every task once, then every task again, up to `--r-max` pairs. It does not choose tasks. It asks "is the candidate better", under the gate's rule, or with `--margin` "is it cheaper and no worse".
- **`--margin` adopts only with a dollar cost on every run.** One run of either arm without a complete cost, and the answer at the cap is `reject`. So it is when every run is priced and `compare` states no cost range for the dollars, as for one free run among paid ones.
- **`loopmath gate --runs` reads an outage as a rejection under a verdict rule.** A failed run with no `outcome.accepted` counts as rejected there. `rows next` leaves it unscored.
- **A study imported before keeps the old cost.** `eval scores import` leaves the rows a study already has as they are, so a run imported earlier with an unpriced stage keeps the priced stages' sum as its `cost_usd`. To correct it, import the sources into a fresh directory.
- **A stage with tokens and no dollars is priced at import only.** Read from the file, its row has no dollar cost.
- **`rows next` reads a file that exists.** Start a comparison from an empty file.
- **A score name with a colon cannot be named in a rule.** `score:<name>` ends the name at the next colon.

### Prices

What changes for you:

- **GPT-6.2 Astra and GPT-6.2 Sol have prices.** Runs of these two models had no dollar figure. Rates were read on the provider pages on 2026-11-24.

## 0.4.6 (2026-11-19)

### `loopmath frontier` (experimental)

What changes for you:

- **New frontiers use the `adaptive-blocks` strategy.** `frontier init` makes one unless you pass `--strategy kg+random`. It buys the run or block of runs that adds the most value per planned dollar. Blocks are of one setting, up to 8 or 64 runs: shorter when the pair cap or the budget leaves fewer runs, and able to run a task more than once, within the cap. The value is the pass rate of the setting a user would pick at each budget per run, averaged over a grid of budgets. A pair (setting, task) takes at most 4 runs. Whether a setting can serve a budget is judged by an optimistic price, the 20th percentile of the belief about its mean cost per run. How it works is in [`docs/frontier.md`](docs/frontier.md).
- **`init` options.** `--task-rule chosen|balanced` sets how tasks are chosen. With `chosen` (the default) a run's task is the one worth most. With `balanced` it is a least-run task. `--pair-cap N` (4) and `--run-budgets LO:HI[:J]` (36 budgets from USD 0.0145 to 26.5) set the cap and the budget grid. `kg+random` refuses all three.
- **`next` hands out a block.** For `adaptive-blocks` it returns every trial of the block and refuses `--k`. While any trial is pending it returns those trials again. A block is cut before the first run whose expected cost would take the spend over the budget. Each trial records `block`, `pos`, `explore`, `support` and `p_pred`.
- **`record` takes part of a block.** Runs of a block can be recorded one at a time and in any order. The next block does not depend on that order or on reports in between.
- **`report` adds the pick per budget.** For `adaptive-blocks`, `budgets` gives, for each budget per run, the pick, its pass rate and cost per run, its runs, and `p_fit`, the chance that its mean cost per run fits the budget. `misfit` gives the state of a standing test of the success model. Every 0.4.5 key and line stays.
- **`kg+random` frontiers resume unchanged.** A frontier made by 0.4.5 or earlier gives the same trials and the same report numbers. Its report adds `strategy` and a `note` line saying a newer strategy exists. A frontier never changes strategy.
- **Snapshots are keyed by version.** The snapshot that speeds up a resume now includes the package version and the model version in its key. After an upgrade, the first command rebuilds it from the recorded runs.

Known limits:

- **P is not yet checked for calibration.** Do not stop on it.
- **The cap and the optimistic price were chosen on replays of recorded runs and on simulations.** They have not yet been checked on a fresh set of tasks.

## 0.4.5 (2026-11-18)

This release changes `loopmath eval` (experimental): a faster default engine that needs no extra, a new unit for the hidden quality behind yes or no and comparison results, and fixes. Everything else is 0.4.4's.

### `loopmath eval` (experimental)

What changes for you:

- **`eval fit` uses a Laplace engine by default.** It needs no extra. It finds the most likely values of the noise and correlation terms, and draws them around that point from a split normal, a normal with its own spread on each side. For each draw it works out the hidden quality of every output: exactly for number readings, and approximately, by expectation propagation (EP), for yes or no, levels, item and comparison readings. Its draws are approximate, and the fit file says so (`engine.version`, `options.approximate_draws`). Its own checks (`optimizer`, `inner_newton`, `theta_hessian`, and `cell_rule` where it integrates readings that are not numbers) count toward `converged`. `boundary` names the noise terms the data cannot tell from 0, and does not count. `--engine pymc` samples the full posterior as in 0.4.4, and still needs `pip install 'loopmath[bayes]'`.
- **Fit time.** The size-target study (500 runs, 5 linear components, 4 judges, 2 repeats, 20,000 readings) fits in about 18 seconds on 2 cores (17.4 to 17.7 s over 3 runs). `--engine pymc` took 30 minutes on the same study with 2 chains of 1000 draws (0.4.4 reported about 17 minutes on a different study of the same size). On one core, the catalog study `binary-checks` fits in a median of 71 seconds, `levels-3` in 65 and `pairs` in 22. Every fit of the default engine in the recovery runs converged: 820 of 820 in the last run, and 1450 of 1450 over the whole catalog in an earlier one, repeated yes or no and levels readings included.
- **The hidden quality of yes or no and comparison components has a new unit.** On a yes or no component it is now in units of the anchors' total noise of one reading: the per-output disagreement, the call noise and the part that repeats across the outputs of one input, not the call noise alone. With several anchors the unit is the geometric mean of their total noises, so one anchor's total noise need not equal it. For one reading by a judge with no bias, no family or position effect, and a total noise equal to the unit (one anchor alone, for instance), an output with hidden quality 1 passes about 84% of the time; any other judge passes it at a rate set by its own bias and noise. On a component with comparisons only, the unit is the anchors' total noise of one comparison: with no family or position effect and before ties, a judge whose total noise of one comparison equals the unit calls a gap of 1 right about 84% of the time. Levels, linear, fraction and item components keep their units.
- **The unit changes no decision.** From the same draws, pass rates, reported quality, the chance of passing every gate, values, P(better), verdicts, judge choices, flags and label picks come out the same in either unit, to rounding. What moves is the hidden figures: the `fitting` numbers, and the bias, disagreement, call noise and error columns of `eval judges`, which on such components are now in the anchors' total noise. `eval judges --target-error X` is read on the scale the engine fits, the anchors' call noise, and each choice line says so. A family flag on a yes or no component reads its range on that scale too, and then says "(in the anchors' call noise)".
- **Fit and truth files.** `eval fit` writes `loopmath.eval-fit/2`. Each dimension has a `unit` record (`unit`, `fitted_in`, `judges`, `factor`), and the draws file gains a `unit` array. `/1` fits from 0.4.4 are still read, and each dimension is labelled with the unit it was fitted in. loopmath 0.4.4 refuses `/2` fits. `eval simulate` writes `truth.json` as `loopmath.eval-truth/2`, in the new unit; `/1` truths are still read.
- **`eval simulate` writes neutral run ids.** Run ids and output refs are `r0001`, `outputs/r0001` and so on, numbered in an order drawn from the seed. They give no arm away, so a plan from `eval labels next` on a simulated study passes the blind check. The arm stays in `runs.jsonl` and `truth.json`. The same spec and seed give the same readings as in 0.4.4, under the new ids. A simulated study whose run ids still spell out an arm, such as one simulated by 0.4.4, is let through with a note that its plan is not blind, as before.
- **`eval labels next`.** With `--ask pairs` or `--ask auto`, a plan now repeats pairs the reviewer compared before, shown in the other order, and honours `--repeat-share`. Without `--overlap`, the part of the repeat share that the repeat pool cannot use goes to the main draw. When no new pair or target is left, the plan asks repeats only and says so. When two components move exactly together, the gain per component and the choice of components to drop are now right: one of the two is dropped.
- **`eval scores`.** `eval scores export --judges ID...` keeps the readings and comparisons of the named judges, and warns when a correction crosses to a judge it leaves out. The `--json` reports of `scores import`, `add` and `export` name every file read, with its SHA-256 (`inputs`), and the options used (`options`). `export` writes a run whose comparisons lie on two or more slates with no slate of its own, and lists them in `slates`; 0.4.4 wrote one as `slate` and the rest as `other_slates`.
- **New ids for records from other tools.** Readings and comparisons imported from another tool's OCP documents are named within their run or their slate: `<run>.<signal id>` and `<slate>.<preference id>`. `%`, white space, `/` and `@` in these ids, and `.` in the run or slate part, are written as `%XX`. In 0.4.4, run `a.b` with signal `c` and run `a` with signal `b.c` got one id, and two slates that both held a preference `f1` could not both be imported. A reading keeps its 0.4.4 id only when neither part needs an escape: the run id holds no `.`, `%`, white space, `/` or `@`, and the signal id holds no `%`, white space, `/` or `@`. Run `a.b` with signal `s1` was `a.b.s1` and is now `a%2Eb.s1`. Every comparison from another tool's preference now carries its slate, so its id always changes. On a second import into a study that 0.4.4 built, a record the study holds under its 0.4.4 id is refused, by name and whatever its content, when its id has changed: every such comparison, and each reading whose run or signal id needs an escape. A record whose id did not change imports as before. To move such a study to 0.4.5, build a new study folder from the complete original sources and fit again. Bring along readings added with `eval scores add`, and the label assignments.
- **`eval judges` flags family effects over the whole report.** A family effect is flagged only when it is found after accounting for every family effect the report shows (Holm's method at 0.10 over all own-family and reference-family contrasts, every judge and component, each tested from the mean and sd of its draws, widened for their Monte Carlo error read from the same draws). The rule is designed to keep the chance of any false family flag in a report near or under 0.1 when the fit is calibrated, close to normal for these contrasts, and its draws mix well; checked by simulation, not guaranteed for every fit. A contrast with fewer than 100 effective draws (of the draws or of their squared deviations) is not decided: "too few effective draws to decide", never flagged, still counted. In 0.4.4 each contrast was flagged by its own 90% range, so a report of k independent calibrated contrasts showed a false flag with chance 1 - 0.9^k. The 90% ranges shown are unchanged, so a range can exclude 0 without a flag; the text says how many contrasts the flag was decided over and the condition, and `--json` has `family_flag` (rule, level, contrasts, flagged, undecided, the test, `least_ess`, `undecided_when` and `holds_when`) and per contrast `flagged`, `p_value`, `ess`, `ess_squares`, `decided` and `tested_with`; `excludes_zero` keeps its 0.4.4 meaning, the range alone.
- **Each model judge has its own spread of family effects.** In 0.4.4 all model judges shared one spread for each scored component, so one judge's strong preference for a family set how far the other judges' family effects were shrunk, and it leaked into arm means. Now each judge's family effects are shrunk by its own spread, relative to the component's scale, with a half-normal prior of scale 0.4. Both engines fit it. In the default engine's fit diagnostics, the label `family_sd[k]` now names judge k, not a component.
- **Guides.** `loopmath guide eval` and `loopmath guide eval-record` are new topics, and the installed skill points to both. `eval-record` says how to set up a pipeline so that each run and each judge call is recorded in the study files. The tutorial [`docs/eval-recording.md`](docs/eval-recording.md) says exactly what to record, with example files under `docs/examples/eval-recording/`.

Known limits:

- **The recovery checks pass on none of the 4 coverage specs.** With the default engine, the checks that a fit recovers what a study was simulated from ran on 200 simulated studies for each of the 4 specs that test interval coverage. `linear`, `one-component`, `binary-checks` and `levels-3` fail. No parameter class had intervals that were too narrow, but some had intervals that were too wide: for judge bias, arm differences and correlations, 90% intervals held the truth in 95.1% to 97.2% of studies, against a band of 85% to 95%. At 200 studies these shares are not clearly outside the band. `one-component` passed on an earlier run and now misses by one row of 400 (95.25%). A family effect that was not simulated is judged by false alarms instead: to pass the recovery check, at most 10% of studies may show a family flag in `eval judges`, and the hidden family terms' 90% intervals must not hold the truth in fewer than 85% of studies. Both pass on all 4 specs: 0% to 3% of studies flagged, hidden terms held in 96.0% to 99.8%. `binary-checks` also fails on its arm means: 5 of its 6 hidden arm means came out low, by 0.08 to 0.19. Before the family-spread change, on 20 of its studies, pass rates computed by putting the posterior means of the parameters into the pass-rate formula (plug-in estimates) were close to the truth on average: for each arm and component, the mean error over the 20 studies was between -0.018 and +0.015. That is a mean over studies, not a bound on the error in one study, which was often larger than 0.02. No real study has been through the group yet.
- **The other 13 catalog specs.** `own-family` and `reference-family` ran on 200 studies each, the other 11 on 50. All fits converged, none failed, and none was degenerate (1750 of 1750 over the 17 specs). 8 of the 13 fail no check and are only short of the 200 studies a full check needs (`levels-5`, `case-items`, `gated`, `pairs`, `overall-vs-criteria`, `halo`, `panel-vs-per-component`, `steps-swap`). 5 fail at least one check:
  - **Family effects.** No spec has too many false family flags: on comparisons whose true family effect is 0, 0% to 4% of studies show one, against a limit of 10% (0% in `own-family` and `reference-family`, 2% in `steps-swap` and `overall-vs-criteria`). For comparison, the previous model and interval flag gave 24%, 34%, 20% and 22% on the original 50 studies per spec; the new model and flag give 0%, 0%, 2% and 2% on those same 50. Where family effects were simulated, the 90% intervals held them in 87.9% (`own-family`) and 89.8% (`reference-family`) of cases, and the flag found 86% and 76%. It finds an own-family effect at a judge shown a reference less often, in 38% to 67% of cases. For contrasts whose true family effect is 0, a 90% range excludes 0 without a flag in up to 16% of studies per spec, which is expected with several contrasts per report.
  - **Arm means.** 6 arm means are biased, in `cheap-vs-strong-judge`, `mixed-rubric`, `case-items-uneven`, `own-family` and `reference-family`. On yes or no components, arm means in the new unit tend to sit low (by up to 0.24 on the strongest arm in `cheap-vs-strong-judge`), as in `binary-checks`. In `own-family` and `reference-family` a small bias remains after the family-spread change, in one mid arm each: about 0.2 of a posterior sd (0.004 on the scale), clear at 200 studies.
  - **One judge's call noise in `case-items-uneven`.** The cheap judge's call noise on two item components is underestimated by 0.17 to 0.19 on average, against a true value of 0.40, and its 90% intervals hold the true value in only 0.38 and 0.50 of studies.
- **The default engine is an approximation.** Before the change to one family spread per judge, it was compared with PyMC on the same 20 simulated studies of `binary-checks` and of `pairs`, and on 20 studies each of `linear` and `one-component` against earlier PyMC fits of those studies. The comparison used plug-in estimates: pass rates and reported quality computed by putting each engine's posterior means of the parameters into the formula. These differed by at most 0.03 in any arm, component and study, and by 0.002 or less on average in each spec. The pass rates and reported quality that `eval value` and the other reports print are means over the draws instead; how far the two engines differ on those was not measured. On yes or no components the default engine's hidden arm means were about 5% below PyMC's on average, and on one component of `binary-checks` its arm difference was 0.08 lower on average. Noise and correlation terms differ most: their posterior means sit a median 0.08 to 0.34 of a PyMC posterior sd apart. For readings that are not numbers, when one group of readings holds every reading of its unknowns, EP computes the likelihood the engine fits, at fixed noise and correlation terms, exactly, up to the error of numerical integration and to constants that depend on the data alone; when groups share unknowns, it is an approximation without a bound. Either way, the draws of hidden quality behind such readings are Gaussian approximations. For an item count the engine leaves out one such constant, the number of ways to pick which of the items passed, so its likelihood is not the probability of the readings; the fit does not depend on it. On a design where two judges repeat yes or no readings with very little call noise, EP did not converge, and the fit is then written as not converged. To check a fit, fit the same study again with `--engine pymc`.
- **Large studies with readings that are not numbers are slower.** The 18 seconds of the size target are for number readings. A study of that size with yes or no, levels, item or comparison readings has not been timed on this release.
- **Scores at the ends of a scale.** The simulator clips continuous readings (`linear`, `fraction`) at the ends of the scale, while the likelihood is an uncensored Gaussian. So the recovery claims hold for studies whose readings sit inside the scale. A censored likelihood is not built yet.
- **Priors for two noise terms differ from the design.** The call noise of levels components and of comparisons has a Gamma prior, not the half-normal prior the other noise terms have: with a half-normal prior the PyMC sampler diverged. Both engines use these priors.
- **With `--engine pymc`, repeated yes or no and levels readings often end unconverged, and fits are slow.** As in 0.4.4: in the fits measured, at the default 4 chains of 1000 draws, divergences were 3 to 4% against the 1% limit, so the fit is written as not converged. Fitting one call per output on these components avoids it. On 2 cores, with 2 chains of 500 draws, simulated studies of 80 to 120 outputs took 12 to 15 minutes with yes or no, levels or comparison readings.
- **Two scales in `eval judges` on yes or no components.** The error columns of the judges table are in the anchors' total noise. `--target-error` and the judge choices use their call noise, the scale the engine fits. Each choice line names its scale.
- **Halo split.** A panel judge's split between a shared view and shared call noise is measured only from repeated panel calls on the same outputs; a judge with the same model that reads one component per call does not count.
- **`eval fit --halo full` and `--cuts free` are not built** and are refused by name.

Not built, or not yet checked:

- A reference answer's family has no parameter of its own; it is read as a family effect of the judge that was shown the reference.
- The verdicts of one comparison request share a call id in the record, but the fit has no term for noise shared within one request: it reads them as separate requests. Ask for one verdict per comparison request.
- `eval steps` estimates no interactions between steps.
- Costs in `eval judges` have no range.
- `eval value --check design` has no variance term for stratified plans and does not use comparisons. Its ranges have been measured through the whole chain on one simulated study only: over 25 plans of 30 labels each they held the truth in 90% of cases under pilot plans and in 94% under active plans, against a stated 90%.
- `eval labels next --mode active` is opt-in. In simulation it beat pilot and uniform sampling by a small margin only. Its scores read yes or no and levels components as plain numbers and do not count what a label teaches about a judge. A plan never goes over its budget and can come in under it. Under a value file whose objective is `cheapest_within_margin` or `cost_per_pass`, active mode is refused.

## 0.4.4 (2026-11-16)

This release adds `loopmath eval` (experimental). Everything else is 0.4.3's.

### `loopmath eval` (experimental)

A new command group for outputs that are scored on a rubric by model judges and by people, where no test says pass or fail. You bring the scores; it runs no pipeline and calls no judge. It is experimental: it works and has tests, but it has been checked on simulated studies only, and its files and output may change. The guide is [`docs/eval.md`](docs/eval.md).

What each command does:

- `eval rubric check RUBRIC` reads a rubric, and with `--judges`, `--value` and `--items` the files that go with it, and names what does not fit. With `--fit` it also reports on the rubric itself: components that move together, components with little spread, and how much of an overall score the criteria explain.
- `eval scores import` builds or extends a study folder from OCP run documents with score signals and preferences (`--ocp`), harness-runs rows (`--rows`), or plain tables of readings and comparisons (`--csv`, `--pairs-csv`). Importing the same rows twice changes nothing. `eval scores add` adds single readings, `eval scores check` reads a study against its rubric and judges and says what the design can tell apart, and `eval scores export` prints the study as OCP signals and preferences.
- `eval simulate SPEC` writes a practice study with known truth from one of 17 specs (`--list`). Simulated runs are marked, and `eval fit` and `eval scores import` take them only with `--allow-simulated`.
- `eval fit STUDY` fits one model to all scores and comparisons: the quality of each arm on each rubric component, and for each judge its bias, its disagreement with the others on one output, and its noise from call to call. It handles yes or no, levels, linear, fraction and per-item scales, and comparisons with a position bias and ties. It prints which terms the design identifies before it samples (`--check-only` stops there), checks convergence, and writes `fit.json`, which every later command reads. It needs the optional modelling extra: `pip install 'loopmath[bayes]'`.
- `eval judges FIT` prints each judge's bias, disagreement and noise per component, the error of a mean of 1 to 5 calls, false pass and false fail rates on yes or no components, the effect of a judge's own model family, and what batching all components into one call costs. `--target-error` and `--budget-usd` list the judge and repeat counts that fit.
- `eval value FIT --value FILE` gives each arm a value from your weights and gates: the chance an output passes every gate, computed with the correlation between gated components, and each arm against the reference with a range and P(better). `--check design --labels PLAN` adds an estimate from a reviewer batch that does not rely on the model, and flags where the two disagree.
- `eval steps FIT --value FILE` reports what each step of a pipeline adds: measured effects for swaps that were run, and, kept apart and labelled correlational, hints from how step scores move with the result.
- `eval labels next FIT` plans what to ask a reviewer: `--mode pilot` (the default) draws a random blind batch, `--mode active` picks where a label is expected to move the decision most per minute. `--form` writes a table to fill in, which comes back through `eval scores import --csv FORM --labels PLAN --rubric RUBRIC`. A plan is refused when run ids or refs spell out an arm, a model or a model family, since it would not be blind; a study from `eval simulate` is let through with a note.

Known limits:

- **Scores at the ends of a scale.** The simulator clips continuous readings (`linear`, `fraction`) at the ends of the scale, while the likelihood is an uncensored Gaussian. So the recovery claims hold for studies whose readings sit inside the scale. A censored likelihood is planned for 0.4.5.
- **The recovery checks are not established for this release.** The checks that a fit recovers what a study was simulated from (interval coverage, scales, gates, comparisons, overall scores, family effects, batching and halo, steps, labels) ask for 200 simulated studies per spec. They ran on far fewer, one study per spec in most cases and with fewer draws, and their assertions pool over parameters, so a parameter that is recovered badly can hide among ones that are recovered well. The slow suites `tests/eval/test_eval_recovery.py` and `tests/eval/test_eval_end_to_end.py` (run with `LOOPMATH_EVAL_SLOW=1`) take the counts from the environment. No real study has been through the group yet.
- **`eval fit --halo full` and `--cuts free` are not built** and are refused by name.
- **Priors for two noise terms differ from the design.** The call noise of levels components and of comparisons has a Gamma prior, not the half-normal prior the other noise terms have: with a half-normal prior the sampler diverged.
- **A large study is over the time target.** A study of 500 runs, 5 components, 4 judges and 2 repeats (20,000 readings) took about 17 minutes to fit, against a target of 10.
- **Repeated yes or no and levels readings often end unconverged.** When a judge scores the same output on such a component more than once, `eval fit` now keeps the judge's view of each output as an explicit unknown instead of summing it out on a fixed grid, which the review found could be badly wrong. The exact form is harder to sample: in the fits measured, at the default 4 chains of 1000 draws, divergences were 3 to 4% against the 1% limit, so the fit is written as not converged and later commands refuse it without `--allow-unconverged`. Nothing wrong is printed. Fitting one call per output on these components avoids it. A better sampler form is planned for 0.4.5.
- **Halo split.** A panel judge's split between a shared view and shared call noise is measured only from repeated panel calls on the same outputs; a judge with the same model that reads one component per call does not count.
- **Fits with yes or no components, levels or comparisons are slow.** On 2 cores, with 2 chains of 500 draws, simulated studies of 80 to 120 outputs took 12 to 15 minutes with such components and 1 to 3 minutes with linear scales only.

Not built, or not yet checked:

- A reference answer's family has no parameter of its own; it is read as a family effect of the judge that was shown the reference.
- `eval scores export` has no filter by judge. Importing preferences made by another tool keeps their ids, and an id that is already taken is refused.
- `eval steps` estimates no interactions between steps.
- Costs in `eval judges` have no range.
- `eval value --check design` has no variance term for stratified plans and does not use comparisons. Its ranges have been measured through the whole chain on one simulated study only: over 25 plans of 30 labels each they held the truth in 90% of cases under pilot plans and in 94% under active plans, against a stated 90%.
- `eval labels next --mode active` is opt-in. In simulation it beat pilot and uniform sampling by a small margin only. Its scores read yes or no and levels components as plain numbers and do not count what a label teaches about a judge. A plan never goes over its budget and can come in under it. Under a value file whose objective is `cheapest_within_margin` or `cost_per_pass`, active mode is refused.
- `eval` is not a topic of `loopmath guide` and is not in the installed skill yet.

## 0.4.3 (2026-11-16)

0.4.3 follows 0.4.2. It adds one price row. Everything else is 0.4.2's.

### Prices: Claude Fable 5.2

- The price table has a row for `claude-fable-5-2`, from Anthropic's official price list read on 2026-11-16: $8 input, $0.20 cache read, $16 cache write (the 1h rate) and $40 output, per million tokens. Runs on Claude Fable 5.2 are now priced instead of left without a cost.

## 0.4.2 (2026-11-09)

0.4.2 follows 0.4.1. It changes how much each piece of a multi-piece workflow counts in the predicted chance of success and score. Everything else is 0.4.1's.

### Seat weights: the writer counts most in a multi-piece workflow

What changes for you: in a workflow with several pieces, the model, effort and harness of the piece that writes the change now count for most of the predicted chance of success and score, and the planner's and reviewers' count for much less. Until now every piece counted the same. A workflow with a strong writer and a cheap reviewer is predicted higher than before, and one with a cheap writer and a strong reviewer lower, so `recommend` can pick differently. Solo workflows are unchanged, to the digit.

- The success and score rows of a run carry each piece's setting (provider, model family, model, effort, harness and harness factors) at a weight by role: the writer (`implementer`) at 1, the planner at 0.22 and the reviewers at 0.11 between them, so two reviewers count 0.055 each. The weights are relative to the writer and do not sum to 1. In 0.4.1 each of `n` pieces counted `1/n`.
- **The three numbers are a placeholder.** They come from one experiment on 8 coding tasks with models of two vendors, and they are fixed, not learned from your runs. The reviewer weight is loose (a rough 95% range of 0.03 to 0.18; the planner's is 0.16 to 0.29), and the experiment could not tell this rule from one that counts the writer only. Expect them to change.
- The rule covers a workflow whose pieces are all writers, planners or reviewers, with at least one writer: of the catalog, `solo`, `implement_review`, `plan_implement` and `plan_implement_review`. Role words fold as elsewhere (`dev` or `fix` is a writer, `critic` a reviewer, `architect` a planner). Several pieces of one role share its weight (two writer pieces count 0.5 each). Any other workflow keeps `1/n` for every piece, as in 0.4.1: one with a piece of another role (`tester`, `referee`, `worker`, a piece with no role, or a role word of your own), so `best_of_n` and `swarm`, and one with no writer.
- Only those setting terms move. The role terms, the workflow shape, the round and width terms, a flow's step terms, and the cost and gate rows are as in 0.4.1.
- To keep 0.4.1's rule, run `loopmath config set belief.seat_weights average` and then `loopmath fit`. The key takes `role` or `average`; unset, it is `role`, and `average` under `belief.level = "shared"`, which stays 0.3.5's fit exactly.
- A fit you already have keeps predicting with `1/n` until the next fit, yours or the one loopmath starts in the background after a run or a late outcome. That fit is made under the new rule and says so in its `meta.json` (`model_options`, `belief.seat_weights` = `role-v1`); loopmath 0.4.1 and older refuse it by name and ask for a new fit.
- A store with solo runs only gets the same fit as in 0.4.1, its random draws included.

## 0.4.1 (2026-11-09)

0.4.1 follows 0.4.0. It adds `loopmath frontier` (experimental) and gives `recommend` better cost estimates on a new store. Everything else is 0.4.0's.

### `loopmath frontier` (experimental)

- New `loopmath frontier` commands, `init`, `next`, `record` and `report`, look for the cost and pass-rate frontier on your own benchmark: `next` says which setting and task to run, `record` takes the result back.
- `report` shows each setting's pass rate, cost per run and place on the frontier, with P, a model probability that is not yet checked for calibration.
- Experimental. On simulated fresh DeepSWE runs (three worlds fitted to 31,462 recorded outcomes, 30 runs each) it found the right frontier in about a quarter of runs at a $8,000 budget (21 of 90), level with the study design it is ported from (22 of 90), and in fewer at $5,000 (7 of 90, the study 11). Right means every setting on the true frontier has a returned setting within 10% of its cost and 3.5 points of its pass rate. P is not yet calibrated: in those runs it never went above 0.49, and in its lowest range the event it scores happened more often than it said. Do not stop on P.

### `recommend` cost estimates on a new store

- The average cost per run that `recommend` acts on now comes from the per-setting cost law `loopmath frontier` uses. On a fresh DeepSWE store the predicted average is 1.23 times the observed one (9.35 in 0.4.0), the order of settings by cost agrees far better (rank score 0.74, from 0.31), and 80% intervals hold the observed average for 83% of settings.
- The typical-run (median) figure reads about a third low against the observed average (0.64); this release accepts that. Models with no Terminal-Bench cost data read much lower (16 settings: median 0.27, average 0.83), and per model the average ranges from 0.19 to 4.1 times the observed one, so errors partly cancel in the totals.

## 0.4.0 (2026-11-06)

0.4.0 follows 0.3.5 and the release candidate 0.4.0rc1. From 0.3.5, it adds what is below and all of 0.4.0rc1, `loopmath harness` among it (see 0.4.0rc1 further down). From 0.4.0rc1, it also adds 0.3.3, 0.3.4 and 0.3.5, which came out after it: one skill with each job's guide from `loopmath guide`, the daily update check with `loopmath update`, confirmed prices for Claude Sonnet 5.5 and Claude Haiku 5.5, and a row for GPT-6.1 Terra. 0.4.0rc1 has no update check, so an rc1 install does not say that 0.4.0 is out.

### Each store learns its own pass rate

What changes for you: until your store has runs of its own, loopmath no longer assumes your tasks pass as often as the runs it ships with, which are its own test tasks and pass 96.6% of the time. Predicted chances on a new or small store are usually lower and always wider, and your first runs move them more. Which models are stronger still comes from public benchmarks. To keep 0.3.5's numbers, run `loopmath config set belief.level shared` and then `loopmath fit`.

- Your store's overall pass rate (its level) is its own, with a wide prior that only your runs move (`belief.level`, `store` by default). The shipped runs keep their cost and gate rows but give no success rows. On a fresh store tested against Terminal-Bench 4, 0.3.5 predicted 0.66 where agents pass 0.28; this version predicts 0.51, and its 80% band (0.16 to 0.86) contains 0.28. On DeepSWE the level is off by 0.10 logits, down from 0.46.
- A public benchmark now says which models are stronger without also saying how hard your tasks are: each benchmark has its own offset, each model a transfer error between the benchmark and your tasks, and each effort a smaller one (`belief.benchmark_effort_sd`, 0.5), so a gap between two efforts on a benchmark is not taken as exact on your tasks.
- Costs get a store level of their own, narrower than the success one (`belief.cost_level_sd`, 0.5), since run costs carry over between teams far better than pass rates. It is your store's deviation from the shipped runs' cost level, so a model whose provider has no runs is still priced at that level. On a fresh DeepSWE store, costs come out close to 0.3.5's: the typical run is predicted at 0.84 times the observed mean cost (0.96 in 0.3.5), and the predicted mean cost is 9.3 times the observed one (8.7 in 0.3.5). That overstatement does not come from long-tailed runs: it comes from how unsure the cost model is about a new store's own cost level and about a new task, and this version does not change it.
- `loopmath config set` takes `belief.level` (`store` or `shared`), `belief.benchmark_effort_sd` (0 or more, 0 for none) and `belief.cost_level_sd` (more than 0). The two sds apply under `store`.
- `belief.level = "shared"` gives 0.3.5's fit exactly, its random draws included. A fit you already have keeps working until the next fit, yours or the one loopmath starts in the background after a run or a late outcome, which is made under the store level. That fit is written as design version 5, which loopmath 0.3.5 and older refuse, asking for a new fit.
- On a new or small store, `recommend`'s pick can move to a stronger and costlier workflow, and its cost per accepted result can rise many times, mostly through the expected rescue: a lower and wider chance makes a rescue likelier. On loopmath's test fixtures the day-one goal went from $0.034 to $2.42 per accepted result, and the rescue workflow from $1.32 to $14.46 a run.
- `recommend`'s rules are unchanged: it does not yet propose a few probe runs when the top picks are close.

### Flows: experiments on a fixed multi-step workflow (new)

- New `loopmath flow` commands: `init`, `show`, `export`, `import`, `plan`, `next`, `record`, `score`, `status`, `check`, for experiments on a fixed multi-step workflow. `loopmath guide flow` teaches them.
- `loopmath flow init` takes `--from-ocp FILE...` and `--from-rows FILE` and prefills from logged runs: the configuration they declare, taken whole with its checks and budget, or, when none declares one, the steps inferred from them. It prints what it took and keeps the run ids in `flow.ext["dev.loopmath.prefill"]`, outside the digest.
- A flow keeps setting option values as JSON values wherever it is written. `flow init` keeps the values the runs give (`0.2`, `true`, `null`, lists and objects), from inferred runs as from declared ones. `flow.toml` holds option values as TOML values both ways (`stream = true` is imported as `true`); a value TOML cannot hold, such as `null`, is saved as a `[[document.keep]]` entry. Option values the answers give are strings, and a hand-written `flow.toml` with other values gets the configuration id over those values.
- `loopmath flow record` takes OCP 0.4 run documents (`--ocp`) or harness-runs rows (`--rows`); it refuses a run with no end, a row of another flow version, an input not in the flow and a piece not in the arm, by name.
- harness-runs rows: a row names a flow when `flow` is an object. A flow row's run gets its end from the row's `ended_at`, else its last stage's.
- A harness-runs row naming a flow may state `flow.digest`, as `flow next`'s specs do. `flow record --rows` and the converter refuse by name a row stating another digest, made for another revision of the flow, with `--allow-unplanned` too; a value that is not `flw_` and 12 hex digits is a row problem.
- `loopmath.harness_runs` exports `MAX_ITEMS` and `MAX_KEPT_RUN_ID`; a flow row's kept run id is capped at 185 characters.
- The judges fit reads at most 13 judges with readings per score (`MAX_SCORED_JUDGES`), the person included; above that the fit is refused, those runs read no score (`too-many-judges:<n>`), and `flow status` and `flow check` warn on stderr.
- The flow simulator refuses, before any draw, an arm whose check verdicts per run exceed `MAX_ITEMS` (9999) and a flow with more than 9999 judges; OCP 0.4's schema sets no such maximum.
- A margin whose check would need more than 10**6 pairs is refused by name (E215), at `flow init` and `flow plan`; a plan near that limit is about 115 MB.

### OCP 0.4

- OCP 0.4 rules E212 to E218, W219 and W220. E214: a linear judge range is two finite numbers of absolute value at most 2**53, lo < hi. E215 also refuses a flow rule's fraction target outside [0, 1]. W220: a judge score outside the linear range it is read by (`ext["dev.loopmath.judge"].range` on the signal).
- The strict OCP check's message reads "strict OCP check failed" (no "v0.3"); 0.4 for a run with a flow or checks.
- `loopmath run import` takes OCP 0.4 runs that name a flow or state checks, and refuses flow documents by name. A user workflow whose gates use an id or extra fields is written as checks, as "0.4".
- OCP validation refuses, by path (E001), a document built in code that holds an integer past the reader's digit limit.

### Reading given files

- A given run document, harness-runs row, task file, configuration file or flow document holding `NaN`, `Infinity`, `-Infinity` or a decimal number too large for a float, such as `1e400`, is refused by file and place (`run.ext["dev.example"].x: NaN is not a JSON number`), even where a later member of the same name replaces the value, and nothing is written: `run import`, `flow record --ocp` and `--rows`, `flow init --from-ocp` and `--from-rows`, `adapt harness-runs`, `gate --runs`, `gate winner --runs`, `tasks pick --runs`, `run start --task-file` and `--config`, `recommend --task-file`, and every flow command that reads `flow.ocp.json`. Runs and recommendations already stored are read as before.
- `loopmath run import` and `loopmath flow record --ocp` refuse by name a run whose `run.signals` or `run.preferences` is not a list, or whose `producer` is not an object, where some of these raised before. The open-run hint keeps `--allow-simulated` when the import had it.
- A harness-runs row whose score, judge score or dollars is an integer no float holds is refused by name, by `flow record --rows`, `adapt harness-runs` and the converter. `outcome --observed-at` at a year edge with no offset names the flag and the value.

### Comparisons

- `compare.paired` gives `p_cheaper` on every comparison, and `check-change status` and `check-change from-runs` print it under `comparison` with `--json`; `compare.paired` gains the `loss_margin` keyword.

## 0.3.5 (2026-11-03)

loopmath checks once a day whether a newer version is out and says how to upgrade; it never upgrades itself. Claude Sonnet 5.5, Claude Haiku 5.5 and GPT-6.1 Terra get price rows. Everything else is 0.3.4's.

### The daily update check

- Once a day, after any command, loopmath asks pypi.org for its latest version (`https://pypi.org/pypi/loopmath/json`). The request sends only loopmath's version, as its User-Agent, and uploads nothing, and loopmath waits at most 2 seconds for the answer. The answer is kept for 24 hours in `update.json` in the cache folder (`~/.loopmath`, `cache/` in a store you name, or `LOOPMATH_CACHE_DIR`) and a failed check for 6 hours, so an offline machine waits out the 2 seconds at most four times a day. A pre-release counts only when the installed loopmath is one.
- When a newer version is known and stderr is a terminal, one line on stderr says so: `loopmath X.Y.Z is out (you have A.B.C): <upgrade command>, then loopmath skill install`. Nothing goes to stdout, so `--json` output is unchanged, and a failed or slow check never changes a command's output or exit code.
- `LOOPMATH_NO_UPDATE_CHECK=1` (any value but empty) turns the check off, and it is off when `CI` is set. The README says so where it says loopmath connects to no other machine, which now names pypi.org as the one exception.
- `loopmath status --json` has an `update` object: `latest`, `installed`, `available`, `command` (the upgrade command, then `loopmath skill install`) and `checked_at`, or null when the check is off or pypi.org has not answered yet. `loopmath guide reference` lists it. The skill has one sentence more: when `update.available` is true, the agent tells you in one line and offers `update.command`, and runs it only if you agree.

### `loopmath update` (new)

- `loopmath update` shows the installed and the latest version, a link to the latest version's changelog, and the upgrade command for how loopmath was installed: `uv tool upgrade loopmath` for a uv tool, `pipx upgrade loopmath` for pipx, otherwise `<python> -m pip install -U loopmath` with the Python loopmath runs on, each followed by `loopmath skill install`. It never upgrades.
- `--refresh` asks pypi.org again instead of reusing the last answer, and `--json` prints `loopmath.update/1`. It exits 0 when the check worked, whether or not a newer version is out, and 1 when it failed. It asks pypi.org even when the daily check is off, since you asked for it by name.

### `doctor`

- A skill on disk that differs from the one this loopmath writes, as after an upgrade without `loopmath skill install`, now reads "has a loopmath skill that differs from the one loopmath 0.3.5 writes" (it said "is older than this loopmath"), with the same `loopmath skill install` command to fix it.

### Prices

- Claude Sonnet 5.5 (`claude-sonnet-5-5`) and Claude Haiku 5.5 (`claude-haiku-5-5`) now have confirmed prices, from Anthropic's price list, read on 2026-11-03: Sonnet 5.5 at $2 input, $4 1h cache write, $0.10 cache read and $10 output per million tokens, Haiku 5.5 at $0.10, $0.20, $0.01 and $0.50. Haiku 5.5 bills a prompt over 100,000 tokens at 5 times those rates, and loopmath prices it at these, so a Haiku 5.5 cost is a floor.
- GPT-6.1 Terra (`gpt-6.1-terra`) is added, from its page on OpenAI's site, read on 2026-11-03: $1 input, $0.05 cached input, $1.25 cache write (30-minute retention) and $5 output per million tokens. A prompt over 272K input tokens bills more and is priced at these rates, so such a cost is a floor.
- 0.3.4 had no row for any of the three, so it left their runs unpriced.

### Tests

- The suite and `scripts/release-check.sh` run with `LOOPMATH_NO_UPDATE_CHECK=1`, so they never ask pypi.org, and the release check fails if an `update.json` was written.

## 0.3.4 (2026-11-03)

loopmath installs one skill, `loopmath`, in place of six, and the instructions for each job come from the CLI: `loopmath guide <topic>`. Fits, predictions, recommendations and every other command are 0.3.3's.

### One skill

- `loopmath skill install` writes one skill, `loopmath`: `~/.claude/skills/loopmath/SKILL.md` for Claude Code, and `~/.codex/skills/loopmath/SKILL.md` for Codex, or `~/.codex/loopmath/loopmath/SKILL.md` with a one-entry block in `~/.codex/AGENTS.md` when Codex has no skills folder. Its description, the text an agent loads at start, is "Use whenever the user mentions loopmath." (40 characters; the six 0.3.3 descriptions came to 2,082). The skill has the agent check the store with `loopmath status --json`, pick the job, and run `loopmath guide <job>` and follow it. Codex gets the same text without `allowed-tools`.
- Upgrading from 0.2.0 to 0.3.3 removes the five job skills those versions installed (`loopmath-onboard`, `loopmath-import-runs`, `loopmath-plan-task`, `loopmath-record-run` and `loopmath-update-fit`) and the `reference.md` copy in each of the six skill folders, where `.loopmath-skills.json` lists the file with the hash loopmath wrote. A listed file you changed is kept, with a note naming the guide that has its text now; a file loopmath did not write is left alone. A user install goes from 12 files to 1, besides the manifest. The 0.1 skill is still replaced when it is as 0.1 wrote it.
- `skill install --dry-run` lists every file install would write, change or remove, the manifest among them. `skill uninstall` also removes a retired file loopmath still owns.
- `skill show` prints the one skill. `skill show` with a retired name or `reference` exits 1 and names the guide to run instead.
- `skill install --json` and `skill uninstall --json` print `loopmath.skill/3`: each result has no `reference` list, its `removed` list holds the retired files, and `manifest_action` says whether the manifest was created, updated, removed or left unchanged.

### `loopmath guide` (new)

- `loopmath guide` lists the topics, with one line on when to use each: `onboard`, `import`, `plan`, `record`, `fit` and `reference`. `loopmath guide TOPIC` prints one: 0.3.3's job skill or its `reference.md`, without frontmatter, with each pointer to another skill or to `reference.md` now a `loopmath guide` call. An unknown topic exits 2, names it and lists the topics.
- A guide is plain text, as `skill show` is, so it has no `--json`. It needs no store and writes nothing.

### `doctor`

- `loopmath doctor` checks the one skill. It names any job skill folder an older loopmath left on disk, with the `loopmath skill install` command that removes it, and says when a file was kept because you changed it, or left alone because loopmath did not write it.

### Tests

- A `doctor` test that set a log's time from today's date, and so failed from late October 2026, now sets it from its fixed clock.

## 0.4.0rc1 (2026-10-26)

`loopmath harness` is new, and experimental: it tunes a repo's Claude Code harness (CLAUDE.md, skills and agents) on a task you run again and again and can score. Editor sessions propose small edits, a screening design of task runs measures each one against your score, and the kept edits are delivered only when they beat the base; otherwise the base is delivered. It comes with `/harness` in Claude Code, a herdr runner and a guide an agent can follow to drive it. No session of a tune runs a hook, an MCP server or a skill's `!` line, and each run works in its own clone of the repo. Every other command gives 0.3.2's output. This is a release candidate: the tune has tests on stub binaries and a recorded event stream, and has had few real runs.

### `loopmath harness` (new, experimental)

- `loopmath harness init` writes `loopmath-harness.toml` with the defaults and one comment per field. `config set KEY VALUE` and `config unset KEY` edit it line by line, keeping comments, unknown keys and the order, and check each value against its field; every field also has a flag (`--budget-usd 6`), and `schema` prints the config's JSON Schema.
- `plan` is the dry run, with no model call: the stages, the sessions by role, the cost point and its range, the worst-case time, the design's residual degrees of freedom, the warnings, and preflight checks of Claude Code's version (2.1.301 or later), the repo, instruction files above the work root, the token file and the price rows.
- `run` prints the plan and asks before it spends (`--yes` without a terminal); `--detach` prints the tune id and the engine runs on as its own session. The tune runs the task on the base harness (2 runs by default) and checks that the scores can tell runs apart, starts editor sessions (2 by default, `procedure` and `domain`, on `claude-opus-5-5`) that propose separate edits, measures them all at once in a screening design (12 runs of a Plackett-Burman design by default; fold-over, one-at-a-time and full are the others), fits each edit's effect, builds the kept edits into one harness and delivers it only when its final run is not below the base mean (`deliver.rule`; `fit`, `gate` and `always-build` are the others). The executor runs on `claude-haiku-5-5` by default.
- A run is scored by your own command (`score.command`: pass or fail, a number, or a JUnit report) or by the tester judge, one session per task that writes acceptance tests once into the tune's folder; they are copied into each run after the agent stops. An edit that names the judge's folder or copies a line of its tests is refused.
- Caps (`budget.usd`, 10 by default, checked before every session at its high estimate; `budget.runs`, 40; `budget.wall`, 6 h) stop the tune when one is reached. When every base run scores the maximum, the tune stops before any editor runs and delivers the base (`signal.on_ceiling = "stop"`); when no edit separates from the noise it ends `no-signal` (exit 4) and delivers the base. A usage limit or an auth error pauses the tune, and `resume` continues it without repeating a finished session; Ctrl-C, SIGTERM and SIGHUP pause it too.
- `watch` follows the events, `status` gives a snapshot (`--line` one line), `stop` asks the tune to stop (`--now` kills its running sessions), `list` lists the tunes, newest first, and `show` says what was delivered and why (`--effects` the effects table, `--diff` the harness against the base, `--ledger` the spend by role and model beside Claude Code's own figure). `apply` writes the delivered harness into the repo's working tree, refuses when those paths have uncommitted changes, and commits nothing; `apply --work` applies the delivered run's work patch.
- Every session is a row of `calls.jsonl` in the tune's folder, priced from the packaged price table, with Claude Code's own cost beside it. The reflector (on by default) writes a lesson into a role library for the next tune of the same kind of task.
- `loopmath harness skill` prints the guide an agent follows to drive these commands for a person: ask before any spend, report a base delivery plainly, never read transcripts or the token file. Exit codes: 0 delivered or base, 2 usage, 3 refused or a cap, 4 no-signal, 5 stopped, 6 paused. See [`docs/harness.md`](docs/harness.md).

### `/harness` in Claude Code and the herdr runner (experimental)

- `loopmath harness mod install` installs the `/harness` mod for Claude Code, after a yes (`--print` prints the two `claude plugin` commands instead, `--scope project` installs for one repo, `mod uninstall` reverses it). `/harness` opens a configure pane drawn from the config's schema, with Plan and Start; `/harness watch` follows a tune with Stop, Show and Apply, and a band above the prompt shows a running tune in one line. The mod runs only the `loopmath` CLI and makes no model call of its own.
- With `run.runner = "herdr"` (herdr 0.9.3 or later), a tune opens one herdr tab, follows its own events in the first pane and runs each session in a pane of its own, reporting its state to herdr. `loopmath harness herdr link` adds herdr actions to watch, show the status of and stop the newest tune.

### Isolation

- User hooks do not run inside tune sessions. Every session's settings, passed with `--settings` so that they outrank the repo's own settings files, set `disableAllHooks` and `disableSkillShellExecution`: no hook from a settings file, a skill or a plugin runs, and the `!` lines of skills and commands are not run. The repo's CLAUDE.md, skills and agents still load. MCP servers do not start (`--strict-mcp-config` with no MCP config). An edit that writes a settings file or a `.mcp.json`, gives a skill or agent a `hooks` or `mcpServers` key, or adds a `!` line is refused. See [`docs/harness.md`](docs/harness.md#isolation-and-auth).
- Each run's checkout is a local clone of the task repo (`git clone --shared`) at the base commit, with no remote, no branch and no git hooks. A run adds no branch, worktree or object to the task repo, and a subagent's own worktree stays inside the run's clone. A clone kept after its run (`run.keep_worktrees`) is repacked and its link to the repo's objects removed, so a later `git gc` in the repo cannot break it.
- Each session gets a fresh, empty `CLAUDE_CONFIG_DIR` and a fresh environment, not a copy of yours, so it never loads your own CLAUDE.md, plugins, MCP servers, memory or login; its settings also leave out the instruction files of every folder above the session. The token (`claude setup-token`, in a file of mode 600) reaches each session on an inherited pipe, never on a command line, in an environment variable, a file or an event.
- Each session's file tools write only in its own clone, config folder and `TMPDIR`, and the agent's sandbox confines its shell's writes the same way; an executor's sessions also read only their own run's folders of the tune. `EnterWorktree`, `git push` and `git remote` are denied.

### Other changes

- The price table has rows for `claude-haiku-5-5` and `claude-sonnet-5-5`, marked todo: their rates are not yet confirmed on the provider page.
- The release check (`scripts/release-check.sh`) also runs `loopmath harness mod validate --test` on the mod in the wheel; it needs `claude` on `PATH`.
- `docs/screen.md` and `docs/dspy.md` say experimental in 0.4.0rc1; `screen` and the DSPy gate are unchanged.

### Known issues

- `harness`: the price table prices `claude-haiku-5-5` cache writes at the 1-hour rate, so a tune's ledger can put Haiku sessions about 5 to 11% above Claude Code's own figure. The error is on the safe side: budgets stop early, never late.
- `harness`: the isolation limits do not cover shell writes to Claude Code's own temp folder (`/tmp/claude-<uid>`, shared by every session of your user), or a hard link into a run's folder that exists before the session starts. They have been checked on macOS only, not on Linux.
- `harness`: `loop.overlap = true` is refused; overlapping rounds are not in this release.
- `posterior` shows the first score in its levels when no `--head score:NAME` is given. After an import that can be a score your own runs do not have; pass `--head score:NAME` for the one you want (#6).
- `recommend` marks a reference on a retired model only with "(retired model)", and does not say plainly that the reference is not offered because its model is retired (#8).

## 0.3.3 (2026-10-31)

Metadata only: the package's author and the copyright holder in `LICENSE` are now loopmath instead of QKV Labs. The code, commands and output are 0.3.2's. On this branch the same change also covers the `/harness` mod's plugin author and marketplace owner, and ships with the next 0.4.0 build.

## 0.3.2 (2026-10-21)

`screen`, `gate winner`, `tasks pick`, `adapt plugin-eval`, `adapt openevolve`, `adapt shinkaevolve` and `recommend --role` are new, and experimental, as is the accept gate for DSPy's GEPA and MIPROv2 optimizers (`loopmath.integrations.dspy`). `screen` tests several harness edits at once and suggests the subset worth a `check-change`; `gate winner` gives a search winner's gain after the winner's curse; `tasks pick` scores a candidate on fewer of a suite's tasks. Three defaults change: `check-change from-runs` compares cases, not runs, when score rows have replicates, and sets its cap from the pairs it has; `check-change` and `gate` value the next pairs by one rule; and `gate` stops on that value only when the next pairs are certified not worth their price. A negative cost or token count is refused by name. Runs whose recorded costs are all $0 price a pair at $0, and by default a check in which an arm mixes $0 and priced runs decides on the outcomes alone. Fits, predictions and recommendations are 0.3.1's unless you set the opt-in `belief.success_head` (below). The experimental parts have had few real runs or none, and their output may change.

### `screen` (experimental)

- `screen start --base DIR --edits DIR --tasks FILE.jsonl` plans one fold-over pair per task: arm A runs the edits its row turns on, arm B the others, so task difficulty and two-edit interactions cancel in the pair's difference. 12, 16, 20, 24 or 32 pairs give orthogonal rows for up to one edit fewer. Each edit is a folder laid over the base tree (`PATH` copies a file, `PATH.append` appends to one, `PATH.remove` removes lines), and both arms' trees are built in the store.
- `screen next` prints the next pair: its task, each arm's edits and tree, and the lines that record each run. `run start --screen SCR --arm A|B` and `run record --screen SCR --arm A|B` record a run into it.
- `screen status` ranks the edits by their effect on the objective (cost per accepted result by default), on success and on log cost, with 80% ranges and P(helps), names the best subset with its predicted cut against the base, and says when to stop. The fit weighs two views of the edits, a few matter (sparse) or all matter a little (dense), and `best.by_view` gives the subset's prediction under each, with its weight. `--on EDIT,EDIT` predicts any subset, and `--json` carries the same numbers.
- `screen apply --best --out DIR` writes the base with the best subset (`--on` for another), ready for a `check-change` against the base.
- Each `screen` subcommand says experimental in its help, and `screen --help` ends with the flow, from `start` to the `check-change` after it. [`docs/screen.md`](docs/screen.md) walks through the real screen and its check.
- `screen status` says how its range did in simulation, under `best` (`best.range_check` in `--json`, for the cost objectives): in 1,000 simulated screens of 8 edits on 12 pairs with success tied, 964 picked a best subset, and its 80% range held the true cut in 812 of them (84%), on average 3.6 points high where the true cut was under 10% and 4.5 points low where it was over 30%; the other 36 picked no edit, which predicts no change. In the real screen, the check measured a 33% cut against a predicted 18% (80% 2% to 30%); the guide gives what the miss may mean.
- No arm of a screen runs the bare base, so an effect of having the edited files at all is not in the prediction. `screen status` says so under `best` (`best.range_note` in `--json`). A check against the bare base measures it together with the edits.

### `gate winner` (new, experimental)

- `loopmath gate winner` gives the selection-adjusted gain of a search loop's winner: its gain over its parent after the winner's curse, with 80% and 95% ranges and P(beats parent). It reads the search's scores (CSV, or `loopmath.gate-winner-scores/0.1` JSON with censored candidates for a best-so-far curve or a best-of-N table) or its harness-runs rows (`--runs`), and shrinks the lead with a hierarchical prior over the candidates (by default most near the centre and a share spread out; `--prior ridge` or `auto` for the others), learnt from every score. `--spread X` gives one evaluation's SD across reruns, and `--spread LO:HI` an assumed range, which the gain integrates over and `by_spread` shows.
- The action is `gate`'s on confirmatory runs of the parent and the winner (`--confirm FILE`), never on the search's own scores. A projection runs the real gate on draws from the posterior and gives P(adopt), the expected further pairs and their 80th percentile, with its assumptions listed. On fraction scores it draws bounded scores and withholds itself when more than 2% of the draws are infeasible. `--json` prints a `loopmath.gate-winner/1` object; in Python, `loopmath.gate.winner.assess`. The method and formats are in `spec/gate-winner.md`, with worked examples from published searches in `spec/examples/gate-winner/`.
- `loopmath gate` with `--base` or `--cand` missing still exits 2 and names them; the check moved from the parser to the command so that `gate winner` needs neither.

### Errors

- `--arm` or `--pair` without `--check` or `--screen` names both. `--check` with `--arm A` or `B` adds that those are a screen's arms, recorded with `--screen SCR`.

### Fixes

- `check-change status`, `check-change from-runs`, `gate` and the Python API (`compare.paired`, `compare.observe`, `gate.decide`) refuse a run with a negative dollar cost, or a token count that is negative or not a whole number, on the run, an attempt or a stage, with an error naming the run and the field (exit 1; the error object under `--json`). 0.3.1 left such a cost, from a store another tool wrote or a run passed to the API, out of the cost ranges without a word and still added it to the dollars spent. A NaN or infinite dollar cost is no dollar cost on every input, as it was on a harness-runs row, so `gate --json` no longer prints NaN dollars. 0 stays a cost, and the importers already refused a negative cost or token count.
- The README Commands table lists `config unset` (#13).

### `adapt plugin-eval` (experimental)

- `loopmath adapt plugin-eval RESULT --out DIR` reads a `claude plugin eval` result (`aggregate-result.json`, the `--json` document, or the results folder) as one run per eval run, with replicates kept and pairs keyed by case. `run import --finish`, `check-change from-runs` and `gate` then give adopt, reject or more, with ranges. The summary prints those commands filled in for the suite, the gate's `--r-max` among them. See `docs/plugin-eval.md`.
- A run is accepted when its grade reaches `--accept-at` (default 1.0, plugin eval's `--threshold` default); `--outcome score` keeps the grade as the score `plugin-eval`. A run whose paid graders were skipped is kept, unscored.
- Only a case with both arms and a delta is compared. Another case of a two-arm suite is withheld, its grades in the summary. Each case's run grades must give back its own score and delta, or the file is refused by name. An unknown `schemaVersion`, two grader lists in one run, and a run with no score and no grader list are refused too. The run layout is provisional: the docs name neither member, and real output is not yet verified.
- When a case gives more than one pair, the summary says how from-runs pairs them: grades (`--outcome score`) case by case, acceptance run by run, and `gate` run by run. `docs/plugin-eval.md` gives simulated adopt rates when the plugin's effect differs by case.
- The suite's cost is shown and never split over runs. `--cost-from FILE` gives each run its dollars or tokens from the user's own records. `--model` and `--plugin` label the runs. Free text (prompts, grader explanations, error messages) is dropped unless `--keep-text`.
- Python: `harness_runs.to_ocp(..., unscored_rule=...)` gives a row with no outcome the acceptance rule of the rows beside it.

### `tasks pick` (experimental)

- `loopmath tasks pick --candidate SEL` scores a candidate on fewer tasks of a suite. From the other arms' runs it fits each task's difficulty and discrimination (Rasch or 2PL with an arm-by-task term), and from the candidate's runs so far it gives the suite score with 80% and 95% ranges, stop or continue (a precision target, or above or below a number or another arm), and the next task, chosen by expected loss, information, a fixed order, random or stratified. From a store it writes the next task's file under `<home>/tasks-pick/` and prints the `run record` line for it, with `--home` naming the same store; `--runs FILE` reads `loopmath.harness-runs/0.1` rows instead. Every estimate warns, in text and `--json`, that the ranges can be much too narrow for a candidate unlike every history arm (`--method random` or `stratified` keeps them closer to honest) and that a candidate below every history arm is estimated too high by every method. It changes no other command's output.

### `adapt openevolve`, `adapt shinkaevolve` and `recommend --role` (experimental)

- `loopmath adapt openevolve PATH --out DIR` and `loopmath adapt shinkaevolve PATH --out DIR` read an evolution run's program database and write one run per step of its mutator: the model that took the step, its dollars, and whether it improved. A step improved when it wrote a child that scores above its parent by more than `--min-delta` (default 0) and, for ShinkaEvolve, is correct. Each run is a one-piece workflow, `mutate`, with role `mutator`. `run import DIR --finish`, `fit` and `recommend --role mutator` then say which model to give the mutator. Both read files only, as the tools' code at a pinned commit writes them (OpenEvolve `34427bae`, ShinkaEvolve `8adc053a`), never import or run either tool, and copy no code, diff, prompt or reply into a run. See [OpenEvolve and ShinkaEvolve](docs/adapters.md#openevolve-and-shinkaevolve).
- OpenEvolve (an output folder, a checkpoint folder or `evolution_trace.jsonl`): one run per stored child, with the model and tokens of its `metadata.token_usage`. Children that name no model need `--model`. OpenEvolve records tokens, not dollars, so loopmath's price table prices them at import, or `--prices FILE.toml` at export. The score is `combined_score`, else the mean of the metrics that are not feature dimensions; `--metric NAME` names another, and is needed when neither settles it. A checkpoint keeps only survivors: failed iterations are never stored, and past `population_size` the worst programs are evicted, so a checkpoint's chances read high (in simulation, 0.23 to 0.31 above the true chance). The trace keeps every admitted child, and the notes say which was read.
- ShinkaEvolve (a results folder, or its `programs.sqlite`): one run per answered patch query of a settled generation, with that query's own model and dollars, not the model the proposal drew. The query that wrote the child carries its outcome, and every other query of the generation did not improve. The summary splits each settled generation's proposal dollars into those in some query's run and those in none (`accounting` in `--json`). A database copied without its per-query records is refused unless `--children-only`, which gives one run per evaluated child instead. A `programs.sqlite` with a `-wal` file beside it (a run still going) is read through a temporary copy.
- Run ids are stable. The experiment is a hash of the run's root program, so moving the folder or exporting again keeps every id, and island and spawned copies of the root are skipped, so a copy added later changes none. `--experiment LABEL` sets it instead, and is required when the input has no root or more than one (a trace alone, or a later checkpoint that has evicted the root). `--task NAME` names the task (default: the folder holding the output).
- Refused with exit 2: a missing flag the input needs (`--experiment`, `--metric`, `--model`, `--children-only`); `--accept-at`, since a run's outcome is whether it improved (`--min-delta` sets a margin); `--model` for ShinkaEvolve, which records each query's model; `--privacy full`, since they copy no text the tool wrote; a `--prices` file that cannot be read as a price table; and an evolution flag given to an importer that does not take it.
- `loopmath recommend --role ROLE` prices each model for one role, on the finished runs with a piece of that role, for the task most of them were on (or `--task-file`, `--type` and `--repo`). For each model it gives the chance one step improves (`p_improve`), the dollars per step (`usd_per_call`) and per improvement (`usd_per_improvement`, the ratio per draw), each with an 80% range, plus the share of draws where it is cheapest per improvement (`p_best`). The pick is the lowest posterior mean dollars per improvement, whatever the chance, with a tie going to the higher `p_best`. `--models` prices the models named, recorded or not; an unrecorded one is priced from the fit's shared terms alone. `--json` prints a `loopmath.recommend.role/1` object, in which each model names its configuration and its piece of the role.
- `recommend --role` refuses, with exit 1: a role with no finished runs (it names the roles there); runs whose workflow has more than one piece, whose chance and dollars are the whole run's, not one step's; runs of the role in more than one unit (query, evaluated child, stored child) without `--unit` to choose one; and a configuration whose runs mix units, which the fit has pooled into one chance (import each export into a store of its own). `--goal`, `--usual`, `--workflow`, `--brief`, `--harness-variants`, `--harness` or `--html` with `--role`, and `--unit` without it, exit 2. Plain `recommend` is unchanged.
- The exporters write each improvement as a reported verdict, which the fit reads at quality 0.95 by default (`outcome.q.reported`), as if 5% of the labels were flipped. In simulated runs with known chances, the pick was the true cheapest model in every seed of four scenarios. In the fifth, three models cost $0.056, $0.067 and $0.083 per improvement, and the pick was the cheapest in 15 of 20 seeds and the second in the other 5. At the default quality, chances read 0.014 to 0.044 low, and the 80% ranges held the true chance 35% of the time. With the labels read as exact (`loopmath config set outcome.q.reported 1`, then `loopmath fit`), the largest error was 0.025 and the ranges held it 76% of the time. The output names the quality it read (`label_q`) and gives the setting in a note. The setting covers every reported verdict in the store, so keep the default in a store that also holds judged runs.
- Not yet: both exporters are tested on fixtures written from the tools' code, not on a real run. A chance is per the importer's step, so it leaves out what the step does not cover: queries with no reply and unsettled generations (ShinkaEvolve), and failed iterations, whose dollars are in no run (OpenEvolve). `recommend --role` prices a role only in one-piece workflows, as the exporters write them.
- Python: `loopmath.adapters.openevolve.read(path, ..., price=None)` takes a price table its caller has already loaded, as a `loopmath.adapters.evolve.TablePrice` (`usd(model, tokens)`, `path`, `as_of`), and takes no `prices=` path: pass `price=loopmath.harness_runs.commands.evolve_price(path)`, which loads a TOML price table as `adapt openevolve --prices` does. The adapters import none of loopmath's pricing. `--prices` itself is unchanged.

### The gate at DSPy's GEPA and MIPROv2 (`loopmath.integrations.dspy`, experimental)

- `loopmath.integrations.dspy` asks the gate whether a DSPy optimizer's new prompt is better than the one it would replace, at the optimizer's accept step. The answer is accept, reject, or "score N more instances with both first". Instance i of the parent and instance i of the child are one pair. `decide(parent_scores, child_scores)` is one look. `run(parent_scores, child_scores, more)` calls `more(n)` for fresh instances until it accepts or rejects, never past `r_max` pairs (24 by default). `rows(...)` gives the pairs as `loopmath.harness-runs/0.1` rows for `loopmath gate` or `adapt harness-runs`, and `scores_of(result)` reads per-instance scores from a DSPy `EvaluationResult` or a GEPA `EvaluationBatch`. It imports neither dspy nor gepa; it reads their objects by field name, as DSPy 3.4.1 and GEPA 0.1.4 define them. See [`docs/dspy.md`](docs/dspy.md).
- Scores that are all 0, 1, True or False are binary: the gain in the chance of success, with a floor of 0.05. Any other scores are graded: the gain in the metric, with a floor of 0. Pass `kind="graded"` when a graded metric happens to give only 0 and 1. A `None` score is unscored, never 0. Costs per instance (`parent_usd=`, `child_usd=`) feed the budget, the cost ratio cap and, when asked, the next pairs' value. The objective is always the gain in the metric.
- The next pairs' value stops nothing by default, as in `check-change`. Pass `value_stop=True` to let it stop the gate from 4 pairs when every instance has a cost, and set `horizon_runs=`, the number of future runs an accepted prompt will serve: `value_stop=True` without it is refused, since a prompt's horizon has no default. `value_usd=` says what a success is worth (by default what the parent pays for one), and graded scores have a value only with it. The stop fires when the next pairs are certified not worth their cost over that horizon, or when no look left could change the answer, and `v.decision.stop` is then `value`. That look is unresolved, so the parent is kept (`on_unresolved="adopt"` accepts instead). With any cost unknown it never fires. With the stop off, the value is still shown in `v.decision`.
- GEPA: `GEPAAcceptance(more=...)` is an acceptance criterion, passed as `dspy.GEPA(..., use_merge=False, gepa_kwargs={"acceptance_criterion": crit})`. GEPA's own rule runs first, as a screen: a minibatch loss or tie rejects with nothing more scored. The gate then decides on fresh instances from `more(parent_candidate, child_candidate, n)`. The minibatch pairs count as evidence only with `use_minibatch=True`, since GEPA writes and scores the child on the instances its parent failed. Each fresh pair's two metric calls count against GEPA's `max_metric_calls`; `count_evals=False` leaves the count alone. `use_merge=False` is required, because GEPA adds merged programs without asking the criterion.
- MIPROv2: `MIPROv2Gate(more)` wraps `_perform_full_evaluation` in a `dspy.MIPROv2` subclass. When MIPROv2 would replace its incumbent, the challenger is confirmed on fresh instances. On a reject the incumbent's score and program come back, and either way `total_eval_calls` adds the confirmation calls. For MIPROv2 without minibatching, or for any optimizer, `run([], [], more)` gates the compiled program against the student after `compile`.
- Refused:
  - A GEPA proposal is refused, never accepted and never spent on, when it is not a reflective proposal (a merge included), when it does not have exactly one parent in the pool, or when its scores are missing, empty, of unequal length or not finite. `should_accept` then returns False, and the reason starts "loopmath gate: refused". It does not raise, since DSPy runs GEPA with `raise_on_exception=True`, where a raise ends the run.
  - These raise before anything is scored: scores that are not numbers, True, False or None; costs of the wrong length; an unknown keyword; a criterion with neither `more` nor `use_minibatch=True`; `value_stop=True` without `horizon_runs`; and a bad policy.
  - A $0 budget, or one the sunk spend has used up, rejects before `more` is first called. With no scores given, the first purchase is `r_min` pairs (2 by default), made before any price is known.
- When `more` runs out before the gate decides, the cap and the thresholds stay as they were, so the look is unresolved and the parent is kept (`on_unresolved="adopt"` accepts instead). Neither a reject nor an unresolved look shows that the child is no better. Rows of more than one comparison kept in one file or one store need a distinct `experiment=` each.
- In a simulation at GEPA's minibatch of 3 (no model calls and no costs given; 1,500 proposals per cell; the gate at `r_max=24`):
  - GEPA's rule accepted 29% (binary) and 39% (graded) of children with no true gain on a fair minibatch, and 61% and 85% when the child was tailored to the minibatch.
  - The gate's highest false accept rate, over every cell with no true gain or a loss, was 0.3%, and 1.1% with `use_minibatch=True`. The gate is set to allow a false accept rate of at most 2.5%.
  - Power is low at these sizes: a true gain of +0.20 was accepted 3% to 4% of the time on binary scores and 50% to 58% on graded ones. At `r_max=48`, on a fair minibatch, the rates were 13.5% and 77.6%.
  - These rates are for scores without costs. The guide has the table.
- Not yet: it is tested against fakes of DSPy's and GEPA's objects, written from their source, and has not run with either installed. Its guarantee is per accepted proposal. It says nothing about GEPA's final pick by valset score. `_perform_full_evaluation` is a private method, so a DSPy release that changes it breaks the MIPROv2 wrapper. It changes no command's output.

### A cost model for arms that mix models (opt-in, experimental)

- `loopmath.compare.model.COST_MODEL = "sw"`, set in Python before `compare.paired` or `gate.decide` is called, reads each arm's cost per run with a model for arms whose runs differ widely in cost, as when an arm runs a cheap model on some tasks and a dear one on others. It keeps 0.3.1's lognormal unless the pairs' mean log costs fit two groups clearly better than one (by BIC, from 6 pairs), every pair orders the arms one way and the lognormal's means order them the other way, or the lognormal states no cost range. Then each arm's mean cost comes from a Dirichlet process over the observed runs, whose draws keep every pair's order. It is experimental and not the default: `COST_MODEL` stays `"ln"`, 0.3.1's model.
- 0.3.1's lognormal reads such costs on the log scale, so its mean can put the dearer arm below the cheaper one. In simulation, on two families where every candidate run costs more than its paired base run, as when a review stage is added, 0.3.1's model reported the candidate cheaper, by its mean or by its cost ratio's median, in 5,264 of 12,600 checks of 1 to 48 pairs, and the setting in none. Over 168 simulated cells its cost ranges score 0.477 (95% 0.474 to 0.479) against 0.3.1's 0.550 (0.547 to 0.552), in mean CRPS, where lower is better. Costs that 0.3.1 refuses as spread too far for its model, such as $0.000001 and $1,000,000 on alternate runs, get a cost range; with every run costed, it states no range only when the means overflow, as at $1e308 a run.
- Under it, `compare` adopts on cost per accepted result at thresholds calibrated for it, with two more simulated null families in which 40% of pairs run a model at 1/100 the cost. They are stricter than the default's (at 95% confidence and a cap of 24 pairs, 0.9965 against 0.9925), so it adopts less often: in simulated checks with a cap of 24 pairs, a candidate 50% cheaper at equal acceptance was adopted in 47% of checks against the default's 58%, and one accepted at 0.7 against 0.5 at equal cost in 10% against 14%. Under a score rule, P(better) and the adopt threshold read no cost and are the default's; the cost ranges, a pair's price and the next pairs' value can still move.
- Its weak spot is few pairs. At 1 to 3 pairs that all order the arms one way, with no other runs, its range keeps that order wherever the Dirichlet process answers, so it cannot hold a cost ratio of 1 even when the arms cost the same. Over 24 simulated families, its 80% cost-ratio range held the true ratio in 53%, 62%, 70% and 71% of checks at 1, 2, 3 and 6 pairs (medians over families), against 82%, 73%, 74% and 76% for 0.3.1's model.
- The next pairs' value takes about 4.6 times as long under it: 7.6 s against 1.7 s a call on one simulated 24-pair check of mixed arms.
- It is a Python setting only: no command, flag or config key sets it yet, so `check-change` and `gate` on the command line use 0.3.1's model. A value other than `"ln"` or `"sw"` is not refused, and gives an uncalibrated mix of the two. `COST_PART` sets the Dirichlet process's base measure, alpha and tau; only its default, `("extra", 2.0, 1.0)`, is calibrated. Fits, predictions and recommendations read no `compare` cost, so the setting does not change them.

### `check-change from-runs`

- **Changed default for score rows with replicates:** under a score rule, when any case (a task in one experiment) has more than one run on an arm, from-runs compares cases, not runs. Each case is one pair, with each arm's mean score over its scored runs and its mean cost per run, because runs of one case are not independent pairs for an answer about new cases. `--unit run` pairs the runs as 0.3.1 did, and `--unit case` asks for cases. Acceptance rows stay paired run by run, and `--unit case` is refused for them. `--json` gains `unit` (`unit`, `from`, `why`, `most_runs`), the text gains a `unit:` line before `cap:`, and the cap is chosen for the pairs of the unit used. The cost is fewer adopts from few cases: in a simulation with 30 runs per arm and a plugin that raises the mean grade by 0.18, from-runs adopted in 12% of suites with 6 cases at 5 runs (47% paired by run) and in 26% with 10 cases at 3 runs (45%), against 44% with 30 cases at one run; nearly every other look said `more`. Add cases rather than runs.
- Without `--max-pairs`, the cap is set from the pairs the runs already hold: the smallest calibrated cap above them (6, 12, 24 or 48). A batch that is still undecided now says `more`, not `the base stays`. In 0.3.1 the cap was 24, so a 30-pair suite always ended at the cap. Over 48 pairs, the cap doubles past the table. compare then states no false adopt bound and adopts only at the strictest calibrated threshold. `--max-pairs` still sets the cap. `--json` gains `cap` (`max_pairs`, `from`, `pairs`, `why`), and the text ends with a `cap:` line saying which cap was used and why. Pin a cap with `--max-pairs` when you will run from-runs again on the same check as pairs accrue. Each run is one look, and a cap chosen afresh each time does not keep the bound.

### `adapt harness2` (experimental)

- Fixed a 0.3.1 bug: a JobBench rollout judged with a weighted score was imported unscored. Its `n_criteria` is the weighted maximum, a float, and the importer took only a whole number. It now scores `n_passed / n_criteria`.
- The rows keep no text a model or harness2 wrote by default (`--privacy metadata_only`). A stage row keeps the text-free part of harness2's stage record (`stage`: dimension, attempts, flags, the kind of its error), the adopted row that of its selection record (`selection`: ids, counts, flags), and the text of the adapt summary's errors is left out. The summary counts what it withheld (`counts.records_withheld`, `counts.text_withheld`) and says that `--privacy full` keeps it.
- `--privacy full` also keeps harness2's stage, selection and crash records as harness2 wrote them, under `ext["com.github.google-research.harness2"]`, and the runs that keep them are privacy `full`. A selection's `chosen_run_dir` and a crash's traceback, which name paths on the machine that ran harness2, are never kept. `--privacy full` with any other adapter exits 2.
- A mode that crashed and left no ledger no longer hides the rollouts it ran: they are read from its `harnesses/` folder, one row each, marked `mode_crashed` with the crash's exception class (`crash_kind`).
- New row members: the run marker's time and output fingerprint (`marked_at`, `output_fingerprint`); for LAB with Codex, the runner's `codex_version`, `doc_parser`, `timeout_s` and counts (`runner_metrics`); and the judge's other score members, such as JobBench's `criteria_passed` and `criteria_count`, under `outcome.detail`.
- The summary's `experiments[]` keeps the sweep's `config.json` (`config`), its newest `_sweeps/` record (`sweep`) and each task's summary record (`tasks`).

### The next pairs' value (`check-change` and `gate`)

- One rule values more pairs in both commands: the expected dollars over the horizon of going on as the command's own procedure goes on (`check-change`: a look after every pair; `gate`: its planned looks, `--r-min`, the 95% band and its guards), against stopping now, less what the pairs cost. Each simulated future draws its world once and scores its adoption against that world, so a wrong adoption counts with its loss, and each spends the budget as the command would. In 0.3.1 the number was a batch rule on the posterior means' plug-in saving, and the gate and `check-change` printed different numbers on the same runs without saying why. Both now print the procedure in plain words, the threshold, the pairs left before the cap and the budget left beside the number. `check-change from-runs` cannot run the gate's looks, so on the same runs the two numbers can still differ, and each says how it goes on.
- `--value-stop` now stops only when the next pairs are certified not worth their price: every plan's net below 0 by more than two standard errors, or no look left can change the action. 0.3.1 stopped when the value was below the price, a point estimate. An unresolved value never stops. At `--pair-price 0` the stop fires only when going on is certified to lose, or when no look left can change the action; a sample with no adoption never fires. With no `--pair-price`, runs whose recorded costs are all $0 now get that price of 0 too (`price` 0, `price_from` `cost`): the cost model's $0.000002 for a pair of them stopped on a sample with no adoption. An arm whose recorded costs mix $0 and priced runs now has no cost range, in both commands, so the answer is on the outcomes alone with no next pairs' value and the reasons say why (`check-change --objective cpar` is refused): 0.3.1 read the $0 run as $0.000001, which made that arm's cost per run grow with the pairs ($12.41 against $0.47 recorded, at 16 tied pairs of $0.50 runs with one at $0) and could adopt the dearer arm, or reject the cheaper one, on cost.
- `gate`: the value stop is on by default and is `check-change`'s certified stop, from `--min-pairs` scored pairs (default 4). 0.3.1's gate stopped from the first pair whenever the point value was below the price; where it stopped and the certified stop does not, `action` is now `replicate` (to its next look) where it was `reject`, and `stop` is `replicate` where it was `value`. With an objective of gain at a cap of 24 (in Python, `loopmath.gate.decide` with `r_max=24` and a `compare` that passes `objective="gain"` to `paired`, or the DSPy gate with `value_stop=True`), it also stops where 0.3.1 went on: over 50 future runs, 1 of 4 accepted against 3 of 4 at $1 a run is now worth $1.45 a pair against a price of $2.11 and rejects at 4 pairs, stop `value`, where 0.3.1 valued it at $5.20 and replicated. `gate --no-value-stop` turns the stop off: the value and its price are then shown and stop nothing, and `--min-pairs` is refused. The gate's `policy` echoes `value_stop`, `min_pairs`, `pair_price`, `horizon_runs` and `value_usd`.
- `check-change`'s value stop stays opt-in, as in 0.3.1. Use `--value-stop` when a pair is dear against what an adoption is worth over `--horizon-runs`. In simulated checks (cap 24, an acceptance rule, seven synthetic worlds), at the default 50 future runs it saved 6 to 16 pairs ($2.90 to $10.33) a check but dropped 26 to 40 percent of the adoptions of real cuts; at 500 future runs it saved 10 to 14 pairs ($6.22 to $9.02) a check and dropped none. `--help` says so.
- A pair whose expected cost is not finite (two runs' dollars past the float limit, as at $1e308 a run) is an unknown cost to the value: the value is not stated, `why` says so, and it stops nothing, in either command. 0.3.1's gate rejected on it, stop `value`.
- `--pair-price USD` on `check-change start`, `check-change from-runs` and `gate`: the price of one pair that the value is compared with; 0 for runs on a subscription, with no marginal dollars. The budget still counts the runs' recorded dollars.
- `gate --value-usd USD`, as in `check-change`: dollars per point of gain. Under a score rule (the gate's default rule is `score:judge`) the next pairs have a dollar value only with it, and 0.3.1's gate could not take it, so it stated no value there. Without it both commands show no value and say why. On the same runs, `--value-usd` and procedure, the gate and `check-change` state the same number.
- `--json`: `comparison.value` (`loopmath.pair-value/1`) carries the number's plan, its standard error and the futures behind it (`se`, `sims`), `worth` (true, false or null), the expected loss from wrong adoptions (`loss`) and every plan's numbers. `next_pair_value_usd` is the best plan's value per pair. A cost per accepted result with no accepted run on an arm, or a score at one scored pair, states no value (null, with `why`). Python: `compare.value.pairs_value`; `compare.model.next_pair_value`, `decision_value` and `plug_in_saving` are gone.

### A success model with sampled scales (opt-in)

- `belief.success_head = "sampled"` (`loopmath config set belief.success_head sampled`) is opt-in. Unset, or `eb`, gives 0.3.1's numbers: every `fit`, `recommend --json` and `posterior --json` value is the same. `config set` refuses any other value and lists the allowed ones.
- Under the key the success model draws its effects and its scales together by NUTS (4 chains of 1,000 warmup and 1,000 draws), where 0.3.1 plugs in one estimate of each scale, so a part your runs do not have (a new task, factor or role) carries the uncertainty in its scale. `posterior` shows a success effect at the success rate of the runs that carry it, adds `baseline_p` and `identified` to success rows in `--json`, and says "not identified" where your runs cannot tell a part from the terms it always comes with. `fit` says when the sampler did not converge. A fit takes about 90 to 100 s longer on the shipped prior, and about 7 minutes longer on a store of 3,357 success rows.
- Its held-out accuracy is about that of 0.3.1's model, and slightly worse when a whole data source is held out (0.020 nats a run, averaged over the shipped prior's 3 sources, 2.85 standard errors).
- A fit written by a newer loopmath with a model option, or a value of one, that this version does not know is refused with a message that names it and asks for `loopmath fit`, as 0.3.1 refuses an opt-in fit, instead of being read without it.

### Upgrading from 0.3.1

- `adapt harness2 --json`: `experiments[].config` is the sweep's `config.json` object, or null when there is none. 0.3.1 gave `true` or `false`.
- `adapt harness-runs` summary: a row whose `cost.usd_source` is `price-table` counts as priced from tokens (`cost.priced`), as `loopmath-prices` does; 0.3.1 counted it as reported. The runs written are unchanged.

### Known issues

- When an arm's recorded costs mix $0 and priced runs, `check-change` and `gate` use no costs in that check, for either arm: the answer is on the outcomes alone (under an acceptance rule, the gain in the chance of acceptance), with no next pairs' value, and the reasons say so ("the base's recorded costs mix $0 and priced runs (1 of 16 at $0) ... so no cost range is stated"). A $0 run cannot be read beside priced ones yet, and `check-change --objective cpar` is refused on such runs. To decide on cost:
  - If the run really cost nothing (it failed before any model call, say), score that pair again, or leave the pair out of both arms.
  - If the $0 stands for a cost that was never recorded, record the real cost. Leaving it out instead of writing 0 gives the same answer on acceptance alone, with a true record; a budget then refuses until every run has its cost.
  - Runs that all cost $0 are not affected: their pairs are priced at $0.
- `posterior` shows the first score in its levels when no `--head score:NAME` is given. After an import that can be a score your own runs do not have; pass `--head score:NAME` for the one you want (#6).
- `recommend` marks a reference on a retired model only with "(retired model)", and does not say plainly that the reference is not offered because its model is retired (#8).

## 0.3.1 (2026-10-19)

Fixes for problems found in 0.3.0. Four features are marked experimental, and `scan`, `prior build` and `research` leave the help. Under `--json`, an error is one JSON object on stdout. An unknown cost no longer reads as $0. `check-change` says `not decided` when it stops before the evidence decides, shows the next pair's value and price without stopping on them unless asked, and judges a pair's arm order by when its runs started. Fits, predictions and recommendations are 0.3.0's.

### Labels and help

- `gate`, the harness-part estimates (`posterior --level harness`, `recommend --harness-variants` and `--harness`), `adapt harness2` and the ADE adapters (`loopmath adapt NAME`) say experimental in their help and the README. They work as in 0.3.0.
- `check-change` is not marked experimental: the next pair's value is now advisory, and `--value-stop` gives 0.3.0's stop (see `check-change` below).
- `scan`, `prior build` and `research` are off `loopmath --help`, `prior --help` and the README. They stay callable by name.

### Errors and costs

- Under `--json`, a command that fails, a usage error included, prints one `loopmath.error/1` object on stdout: `ok: false`, `command`, `error`, `hint` when the error has one, and `exit`. stderr and the exit code are as before, and a command that prints its own JSON error, as `gate` and `check-change` do, is left alone. This fixes the 0.3.0 known issues for `fit`, `posterior`, `recommend` and `runs` and for usage errors (#1).
- `runs`, `status` and `budget` never show an unknown cost as $0. With no dollar cost on any run they say `cost unknown` (`unknown` in `status`), and with some, `$X known` and how many runs have none; tokens likewise. When every run has its cost, the lines are as before (#5).
- A store path (`--home` or `LOOPMATH_HOME`) that is a file, or has a file on its path, gives one error line naming it and exits 1, with no traceback (#15).
- `adapt atrium` writes its document. The adapter emits events only, and 0.3.0 refused such a document as empty.
- `run attempt --piece P` takes the harness and the model from the run's configuration for the piece, as it already took the effort. `--harness`, `--model` and `--effort` still win, and a piece with no configuration names the flags it needs.
- `verify-receipts --json` prints one `loopmath.verify-receipts/1` object, for the store's receipts and for a research ledger. The text output is unchanged.

### `check-change`

- A check that stops before P(better) decides, at its cap, with its budget spent or under one pair, or with `--value-stop` when the next pair is worth less than its price, says `not decided: ..., the base stays` and names the flag that goes on: `--n` or `--tasks` for a check, `--max-pairs` for `from-runs`. 0.3.0 said `verdict: reject`. `--json` keeps `verdict: reject` and `stop`, and adds `comparison.decided`, true only when P(better) decided (#2).
- The next pair's value no longer stops a check by default. It is priced and shown at each look, with its price, and the check goes on to a decision, its cap or its budget. In 0.3.0 the value stop could end a check after one or two pairs, and at the default 50 future runs it ended most checks of a real cut before the evidence could decide. `--value-stop` on `start` and `from-runs` turns it back on, from 4 scored pairs on (`--min-pairs K` changes the number, and `--min-pairs 1` gives 0.3.0's stop); `--min-pairs` without `--value-stop` is refused. `comparison.value_stop` and `comparison.min_pairs` report them (#4).
- `gate` decides as before: it keeps its own stop on the next pair's value. Its reason line for that stop reads `the next pair is not worth buying: worth $X, costs $Y`, where 0.3.0 said that compare stopped buying pairs (#4).
- A pair is out of order only when the run of its planned second arm started first, by the runs' start times, so arms run at the same time are in order whichever is recorded first. A pair is judged once both its runs are recorded. When a start time is missing, the record order decides, as before. `out_of_order` entries carry `by`: `start` or `record` (#7).
- Counts take the singular for 1: "1 pair", "1 candidate run". The reasons name only the arms that have runs, and a $0 cost is "counted as a tiny positive amount" (#16).

### Upgrading from 0.3.0

- Under `--json`, a failing command prints a JSON object on stdout where 0.3.0 printed nothing there. A script that took any stdout as success reads `ok` or the exit code.
- `check-change` no longer stops on the next pair's value unless `--value-stop` is given: where 0.3.0 gave `reject` with `stop: value`, it gives `more` and goes on to a decision, its cap or its budget. Pass `--value-stop --min-pairs 1` for 0.3.0's stop.

### Known issues

- `posterior` shows the first score in its levels when no `--head score:NAME` is given. After an import that can be a score your own runs do not have; pass `--head score:NAME` for the one you want (#6).
- `recommend` marks a reference on a retired model only with "(retired model)", and does not say plainly that the reference is not offered because its model is retired (#8).

## 0.3.0 (2026-10-19)

Testing a harness change. A run can carry a record of its harness tree, and the fit learns each named part's effect on cost and success. Runs another tool made come in through two run importers. `check-change` decides whether a change beats what it replaces, on paired runs, and `gate` answers adopt, reject or replicate for a loop that adopts changes on its own. A store with no harness record anywhere gives 0.2.8's numbers exactly.

### Harness parts and `--harness`

- A harness record (`loopmath.harness/0.1`, `spec/harness.md`) sits on a run at `run.ext["dev.loopmath.harness"]`: a digest of the tree's harness files and its named parts, such as `skill:pdf`, `mcp:github`, `hook:Stop` and `prompt:<sha8>`. It holds no path, hook command or environment value. `loopmath.harness` builds one from a tree (`record_from_tree`, `digest`, `factors`), reading files only.
- `run finish` and `run record` take `--harness PATH|auto|none`. `auto` is the git working tree the run's attempts ran in, and it refuses when they ran in two. The default is `none`, and the config key `harness.record` (`none` or `auto`) changes it. `run import` keeps a record another tool wrote.
- In the cost and success heads (and the score heads), each part is a node under its piece's harness label, shrunk by its own fitted scale. A part with no data adds its scale's uncertainty and nothing else.
- `posterior --json` lists each part's effect under `factors`, with 80 and 95% ranges and a note, and `--level harness` shows the labels with their parts. The success ranges carry `calibrated: false`, and the text output says so in one line. In simulation, their 80% ranges held 60% of nonzero effects. The cost ranges met their stated coverage.
- `recommend --harness-variants [N]` prices the N trees your runs used most, and `--harness PATH|auto` prices one more. Each is priced for the default pick's and the goal's configurations against the bare harness label on the same draws, with `p_better` and `delta_p_success`. The success-side numbers carry `calibrated: false`. The search itself is unchanged.
- Shared exports and prior bundles do not carry the record.

### Runs from other tools

- `loopmath adapt harness-runs FILE --out DIR` reads a `loopmath.harness-runs/0.1` file (`spec/harness-runs.md`), one JSON line per rollout, as an auto-research loop, a plugin eval suite or a hand A/B writes it. `loopmath adapt harness2 RUNS --out DIR` reads a harness2 runs folder, and `--rows FILE` also writes its rollouts as rows. Both write one OCP v0.3 document per run, and `loopmath run import DIR --finish` stores them.
- `run import` of a document already imported changes nothing when its content is the same: the run, its finish state and the outcomes added since all stay, and the summary counts it `unchanged`. A document whose run id is in the store with other content is refused by name, with the fields that differ, and the command exits 1. `--replace` takes the new copy and keeps the outcomes added after the import, and refuses a copy that would overwrite one. The summary counts new, unchanged and replaced runs.

### `check-change`

- `check-change start --base LABEL|PATH --cand LABEL|PATH --n N` plans the pairs and each pair's arm order, `check-change status` gives the comparison, the verdict once there is one and the next pair worth running, and `check-change from-runs --base-label SEL --cand-label SEL` compares finished runs already in the store, picked by a run label, a configuration id, a harness digest (`sha256:<hex>` or `digest:sha256:<hex>`, or a prefix of one digest) or `arm:NAME`. A side that matches no finished run exits 1 and lists the arms there, a prefix of more than one digest lists its matches, and a path that does not exist exits 2, as in `gate`.
- With no `--rule`, it judges the runs by the rule `runs` and `recommend` apply to them. Runs that resolve to different rules, a score whose runs disagree on which way it is better, and an unknown rule or score name are refused, naming the score names there and the rules that score at least one of the runs, one name each. A rule that scores no pair says so, with verdict more, and names the rules that score the runs.
- An unknown cost is never a reason to reject. When a run has no dollar cost, the decision is on the outcomes alone: the gain, with no stop on the next pair's value. The output says the cost is unknown and how many runs have none, and `--json` gives `comparison.outcomes_only`. A budget, or `--objective cpar` by name, needs every run's cost and refuses with exit 1, naming the runs without one; `status` still shows the check.
- `--json` gives `comparison.verdict` (adopt, reject or more) and `comparison.stop`, why the check stops: decided, cap, budget or value.

### `gate`

- `loopmath gate --base SEL --cand SEL` answers adopt the candidate, reject it and keep the base, or replicate N more pairs first, on the finished runs in the store or on the rows of `--runs FILE`. An arm is a harness digest (`sha256:<hex>`, or a prefix of one digest), a configuration id or `arm=NAME`; `digest:sha256:<hex>` and `arm:NAME` work too. `--rule` also takes a rule defined under `[rules.NAME]` in the store's config, which the gate reads as `check-change` does, also with `--runs`. In Python, `loopmath.gate.decide(base_runs, cand_runs, GatePolicy(...))` gives the same answer and writes nothing.
- The comparison is `check-change`'s, and the gate adds the loop's policy: no adoption before `--r-min` pairs, looks at 1, 2, 4 and so on pairs up to `--r-max`, a futility stop, a `--floor`, a `--budget-usd` for both arms (0 buys no further pair) and a `--max-cost-ratio`. When the cap or the budget makes the current pair count the last look, or a count is not a planned look (one past `--r-max` included), a reason line says so. When nothing resolves, it keeps the base and says where it stopped.
- Under an acceptance rule, the measure is the cut in cost per accepted result, a fraction, shown beside the gain in the chance of acceptance; when a cost is unknown, the measure and the floor are the gain in the chance of acceptance. The floor line names the measure and its unit.
- No evidence is an input error, never a replicate: an arm that matches no run, or a rule that scores no pair, exits 1 and names the arms or the rules and score names there.
- An unknown cost is never a reason to reject. `--budget-usd` and `--max-cost-ratio` need every run's cost and refuse, naming the runs without one. With neither flag, a run with no recorded cost leaves the decision to the outcomes alone, the next pair's value stops nothing, and the cost reads `unknown`, never $0, with the count of runs that have none.
- Errors name the flags, and under `--json` each is one JSON object on stdout; a missing `--runs` file exits 2.

### Upgrading from 0.2.8

`run import` no longer replaces a stored run whose document changed: it refuses it and exits 1. A script that re-imports changed documents on purpose passes `--replace`.

### Known issues

- Under `--json`, `fit`, `posterior`, `recommend` and `runs` print an error on stderr only, with no JSON object on stdout. This predates these changes.
- `posterior` shows the first score in its levels when no `--head score:NAME` is given. After an import that can be a score your own runs do not have; pass `--head score:NAME` for the one you want.
- `recommend` marks a reference on a retired model only with "(retired model)", and does not say plainly that the reference is not offered because its model is retired.
- `LOOPMATH_HOME` set to a file, not a folder, makes `status` stop with a traceback. This predates these changes.
- Under `--json`, a usage error (a missing flag, or a value of the wrong type) prints the usage and the error on stderr only and exits 2, with no JSON object on stdout. Every command does this, `gate` and `check-change` included.

## 0.2.8 (2026-10-12)

Token counts that the dollars beside them can buy, gpt-6.1-sol as the current sol at its list price, and a run line that puts its tokens next to the cost they belong to. With the same store and the same model list, every number that is not a token count is unchanged.

- A prediction's tokens now come from its dollars. The fit models the price per token, and each simulated execution's tokens are its cost over that price, with the price never below the model's cache-read rate, the cheapest rate any token bills at. Before, tokens came from a model of their own, and a piece could show more tokens than its dollars buy at its model's cheapest rate. Now a piece's mean, median and range, its cost per round, and a run's mean, median, range and expected cost with the rescue all hold at least the dollars that rate charges for their tokens. Dollars, chances, rounds and choices are unchanged.
- `posterior --head tokens` and the token rows of the levels show a node's tokens multiplier as its cost multiplier over its price-per-token multiplier. That is the effect before the cache-read floor: where the floor binds, the predicted tokens move less. The fit summary, `meta.json` and the posterior's data tab list the new `rate` head where they listed `tokens`.
- gpt-6.1-sol joins the catalog in the sol family, at its official list price: $2 input, $0.10 cached input, $2.50 cache write and $10 output per million tokens. It replaces gpt-6-sol in the default model list. It has no runs of its own: the sol family's runs inform it, and its list price sets its cost through the price offset. With no runs of your own (solo at high effort, a feature task in a new repo), its mean run cost is $5.05 (80% of runs $0.16 to $9.14), against gpt-6-sol's $7.08 ($0.31 to $14.85), with the same 83% chance. gpt-6-sol stays in the catalog and the price table; with the default list it is a retired model, so its runs stay data and a usual workflow on it is still the reference line. A store with `models.allowed` set keeps its list, and `--models` picks either.
- gpt-6-luna's row was checked against its official page again on 2026-10-12 and is unchanged; no newer luna is listed. The table's `as_of` stays 2026-08-31: a row with no check date of its own takes it as its tariff date, and those rows were not read again.
- A run line in `recommend` reads "$X a run (N tokens; median $Y)": the mean run cost, its tokens, then the median run cost. Before, the tokens came after the median, where they read as the median run's.

### Upgrading from 0.2.7

Run `loopmath fit` once. A fit made by 0.2.7 is not loaded: `recommend` and `posterior` stop and say to run `loopmath fit`, `status` and `doctor` say the fit is not usable, and the next `run finish` starts a fit in the background. On the same data and the same model list, the new fit gives 0.2.7's seeds, dollars, chances, rounds and choices; only the token counts move.

## 0.2.7 (2026-10-06)

Runs judged by their review, shared outcomes that reach the store that imports them, and `outcome.q` that moves only the chance of success. Predictions for stores with no imported share, no `outcome.q` set, and no onboarded or marked-imported run that has a review verdict and no tests verdict are unchanged.

- A run `onboard` brought in from the logs, or a run stored by `run import` from 0.2.7 on, that has a `review` or `accepted` verdict and no `tests` verdict is judged by its latest review: accept, approve or pass is a success, reject or fail is not. Any other value, for example `changes_requested`, gives no outcome, and the reason names the value. A review verdict on a reviewer's last attempt counts twice: as the review gate's pass and as the run's success.
- `loopmath runs` and the runs page list the other finished runs with a review verdict, no tests verdict and no known outcome, with the command that moves them: `loopmath outcome --rule review RUN...`. The command refuses a run with a tests verdict, and writes nothing if any run is refused. It re-scores a finished run's receipts at once and refits once. `loopmath outcome --undo-rule RUN...` undoes it, restoring each run's rule exactly as it was; naming that rule (`tests` when it had none) does too, unless the run's own rule was also named review. Runs imported before 0.2.7 carry no mark, so they appear in this list.
- `run finish`, receipts, the runs view and `share` read a run's stored rule as the fit does: a rule with no name is the default rule, `window_days: 0` is the default window, and `excludes_events: []` is the default exclusions. The next fit, in the foreground or the background, first re-scores a receipt scored before 0.2.7 under such a rule when its outcome differs, and adds a note to the run; until then `loopmath report` says how many such receipts there are. A receipt the fit cannot read, re-score or write, a receipts folder it cannot list, or a run file it cannot update is named in a note on stderr, and the next fit does what is left. Each receipt gets one note, and a fit with nothing left writes nothing.
- A store that imports a share with `prior import-shared` now counts each shared run's outcome toward the chance of success, with the q the share carries. When the sender's organization setting changed between two shares, only the copy shared last counts.
- Setting `outcome.q.<tier>` now changes only what depends on the chance of success: the chance, the cost per accepted result and the choice. Predicted costs and token counts are the same as unset. A fit with q set records the q values it used in its meta.json when they differ from the built-in ones.
- `loopmath runs` and the runs page keep the runs `onboard` brought in apart from spend: the total leaves them out, and a separate line gives their cost and count.
- The runs page's opening line gives the dates of the first and last run in local time, as the rows do.
- `loopmath config unset KEY` returns a key to its default. `config set` and `config unset` keep the file's other lines, comments included, also beside a table header with a comment. `fit` says when config.toml cannot be read, and fits with the built-in values.
- Log-axis tick labels, the builder page and the graph legend print money as the terminal does, with an ASCII minus. The builder's strip labels no longer overlap. A recording note whose two times fall in the same minute prints seconds.
- The graph page footer and the posterior page's dropped rows put a plural noun after any count but 1.
- `skill uninstall --scope project` removes the folders it empties.
- `skill doctor` counts every model a session ran among the models it saw, not only the first.
- Adapters write their extension under `dev.loopmath.adapter.<name>`. Documents written by earlier versions still migrate and validate, with a warning.
- The README, the record skill and `run record --session` help say how a sub-agent or Codex child thread, a Codex counter reset and a session that cannot be cut to the window count.

### Upgrading from 0.2.6

There is nothing to run by hand. The first fit after the upgrade, `loopmath fit` or a fit in the background:

- re-scores each receipt 0.2.6 scored under a rule it read otherwise, when the outcome differs, and adds the note "receipt ID re-scored: the run's rule is read as the fit reads it" to its run. The fit prints how many on one line (`receipts_rescored` in `--json`). A store with no such rule reads no receipt and changes nothing;
- judges the runs `onboard` brought in by their latest review, when they have a review or accepted verdict and no tests verdict;
- counts the outcomes of the shares the store imported before, with the q each carries;
- with `outcome.q` set, predicts the same costs and token counts as with it unset.

Runs stored by `run import` before 0.2.7 stay under their rule until you move them: `loopmath runs` lists those with a review verdict, no tests verdict and no known outcome.

## 0.2.6 (2026-10-06)

Codex sessions cut to the recorded window, one money format, a tidier graph page, and `outcome.q` from config in the fit. Predictions for stores with no Codex attempt recorded with a window and no `outcome.q` set are unchanged.

- `run record --session` with a Codex session counts only the usage the session logged inside the window (`--run`, `--since`, `--until`): each token reading's increase counts at the reading's time, and a reading on either edge is included. A resumed thread counts each of its files this way. A thread the session started inside the window counts in full, as a Claude Code sub-agent does. When a reading has no time, or a usage counter goes down inside the window without a reset, the session counts whole and the note says why. Attempts recorded without a window, and stores written by earlier versions, count as before.
- A named session that starts after `--until`, Codex or Claude Code, counts nothing, and the note says so.
- Money reads the same everywhere: `$0`, one significant digit under a cent (`$0.001`), otherwise two decimals with thousands separators (`$0.05`, `$1,234.40`), and `-$2.50` for a negative amount. The `runs` table, the run, estimate, plan and graph pages, and `run record` now print the same string for the same amount, rounding an exact half to even as the terminal does (`$0.125` is `$0.12` on the pages too).
- The graph page's cost axis ends at or above the total, with ticks to match the amounts. The force panel is sized by the number of attempts, and the footer names the page's own attempts.
- `loopmath config set outcome.q.<tier>` now reaches the fit, the `runs` view and `share`, as it already reached `run finish`. Unset, every number is as before. When config.toml cannot be parsed or read, `runs` and `share` keep the built-in q and say so.

### Known issues

- Setting `outcome.q` also changes the predicted costs and token counts, not only the chance of success. The cost and token model is the same; the fit draws new random samples for it, so its numbers move. Fixed in 0.2.7.
- Runs imported with `prior import-shared` do not count toward the chance of success in the store that imports them, and that store does not use the q a share file carries. This has been so since shares were added; it is not new in 0.2.6. Fixed in 0.2.7.

## 0.2.5 (2026-09-28)

Fixes background fits, learning from imported runs and analysis explanations. Predictions for stores without adapter imports are unchanged.

- Background fits stay in the requested store when `--home` or `LOOPMATH_HOME` is relative. This covers imported and finished runs, recorded sessions, late outcomes and explicit background fits, including their inherited exclusions.
- Imported Pi, OpenCode and graph attempts now contribute to the fit through their saved workflow membership. Existing migrated adapter runs can be used by the next `loopmath fit` without rewriting their history. Checks without model usage remain checks.
- Migrating a graph run export preserves its measured dollars, token counts and full model settings. To repair graph runs imported with 0.2.4, migrate the original graph export again with `loopmath ocp migrate`, re-import the migrated document with `loopmath run import --finish`, then run `loopmath fit` explicitly. Re-importing an already-finished run can leave an existing fit unchanged.
- When analysis cannot compare configurations, it names the largest exclusion and its count, separates missing outcome evidence from comparison exclusions, and suggests what would make a comparison possible. Terminal, JSON and HTML explanations agree, including a custom `--min-n`.
- Graph costs that round up to one cent display as `$0.01`. HTML reports omit support notes for spread bands that are not shown.
- Pi and OpenCode exports use current extension names; older exports remain readable.

## 0.2.4 (2026-09-28)

Fixes from a new-user test of 0.2.3. The prior and the belief model are 0.2.3's: the same runs and task give the same cost, chance and score. The results page now predicts for the same task as `recommend`, so its ranges match.

### Adapter output imports

- `run import` accepts the run ids loopmath's own adapters and `graph --format run` write (`pi-adapt:...`, `omp:...`, `loopmath-graph:WORKSPACE`), so `adapt`, `ocp migrate` and `run import --finish` work end to end, and importing a run again replaces it instead of adding a copy. The run document keeps its id; the store names the file with each character outside `A-Z`, `a-z`, `0-9`, `.`, `_` and `-` written as `%XX` (`a:b` is stored as `a%3Ab.ocp.json`). Every id that was valid before keeps its file name. `run import --finish` also takes documents whose producer declares no events or outcome evidence, and records those declarations in the run's `dev.loopmath.import` ext.
- `run import FOLDER` says how many runs were new and how many were already in the store (`--json` adds `new` and `already_in_store`). Importing finished runs into a store that has runs and no fit starts a fit; when no fit starts, it says why.
- `adapt NAME` that finds no sessions ends with an error and writes nothing (`adapt omp` wrote an empty document), and a store an adapter cannot read gives one error line instead of a traceback. The opencode adapter's producer is `loopmath/adapter-opencode`.

### Run times

- Commands show times in your local time with the zone, for example `2026-01-15 09:30 PST`; the store and `--json` keep UTC (`...Z`). `--since` and `--until` without an offset are local time. Times already in a store are read as written and sorted by instant.
- The `runs` table, `runs RUN` and every time on the pages (run details, signals, the run page timeline, the results page's fit and page times, footers) show the same local time with the zone.

### Spend in status

- `status` shows the month's spend, then its parts on one line (your runs, and what onboard's labelling calls cost), then the runs onboard brought in from your logs on their own line, not counted. Labelling spend counts toward the budget cap.
- A run you record with `--source habit` is your run: it counts in spend and in `report`. Only runs `onboard` brought in are history.

### `run record`: commits and session windows

- `run record` looks for the run's commits after its base commit in the folder it runs from, the run's repo, and each session's folder and the repo's folder inside it. When it finds none, it names the folders it searched and says to pass `--commit SHA` (or `--no-commits`).
- With `--run`, a Claude Code session that started before the run counts from the run's start; a Codex session cannot be cut and counts whole, with a note. `--since` and the new `--until` set the window, and `--since` before `run start` moves the run's start back. An attempt no longer starts before its run (OCP `W150`).
- Outside a Claude Code tool shell, `--session self` uses the one Claude Code session in the current folder that was active in the last 10 minutes. The new `loopmath run sessions` lists the recent Claude Code and Codex sessions in a folder with their ids, for `--session ID`.
- `run record` prints every note (it printed only the first), including when a session's log ran another model or effort than the configuration, and when another run of the same slate counts the same session over an overlapping window. `runs --slate SLT` says which run the referee preferred (or that none is recorded yet), as do its rows and `runs RUN` for a slate member.

### Shares

- `prior import-shared` refuses a file this store shared itself: its runs are already yours. The new `prior remove-shared ORG` takes an imported organization out again (then run `loopmath fit`).
- Background refits (after `run finish` or a late `outcome`) keep the sources the last `fit --without` or `fit --no-prior` left out, and `status` names them.
- `share --out FILE.json` writes plain JSON; any other name writes gzip, and `prior import-shared` reads both. `prior build` needs `--out DIR` and never writes into the installed package.

### The graph and page layout

- `graph --out` and `adapt --out` write to any path you name, inside or outside a git repository, and create missing folders; a directory is refused. `graph` prints a short summary and says how many more counts `--verbose` shows.
- The graph page: each model has its own color (the page knew three older model names, so every other model was grey); boxes and time labels stay inside the plot; the tokens cell adds input, cache read, cache write and output, and shows a lower bound (`≥6k`) when one of them is missing; an attempt with no role is named after the tool that ran it and shown as "role not known"; what the page could not show sits behind a collapsed line.
- The results page (`posterior --html`) is titled "What the fit predicts for T tasks in R", and each section says what its estimate rests on: how many rows from your runs, or the shipped prior. The headline labels the median and the mean run, the spend section reads as sentences, each level is labelled once at its own point, and the panels' axes fit the data.
- The recommend page counts its options from the data and names what the pair runs, and its workflow strip fits its box. The run page draws a one-attempt run as a labelled bar in its piece's lane, and the end tick keeps its label. The builder's cost axis reaches builds under a cent, a review gate shows its round limit ("reviewed once ... 1 round, so no repair") instead of a warning, and the model cards fill their rows.

### Small costs

- A cost of exactly zero prints `$0`. A cost above zero and under one cent prints with one significant digit (`$0.002`, and `$0.001` for 0.00096), never `$0.00`. Larger costs keep the precision they had. This holds in `status`, `budget`, `report`, `run record` and `run finish`. JSON keeps the numbers.
- The same rule holds in the `recommend` text and on every page; a change in cost prints `±$0` only when it is exactly zero, and nothing prints `under $0.01`.

### Recommend text

- Your usual workflow comes only from your habit runs (onboarded, or started with `--source habit`): a run of a recommended workflow never becomes the usual, and a tie keeps the workflow that reached the count first. A line under the reference says where it comes from and how to name another.
- Each alternative gives its own chance, run cost and cost per accepted result, then what it changes from the pick, and the exploration lines give the same payback as the summary. A long answer keeps its summary and the rec id, and says how many more alternatives `recommend --json` has.
- `posterior --workflow CFG` without `--type` and `--repo` uses the task type and repo CFG ran on most, and names the others. `recommend` records the task it asked the fit about, and the results page predicts for that task.

### CLI and README

- `verify-receipts` with no argument checks the receipts in your store (`--home`); give a file to check a research receipt ledger, as before. `run artifact` and `outcome` print a one-line summary after the id.
- `fit --full` compiles pytensor's C code in the store's cache instead of `~/.pytensor` (a compile folder set in `PYTENSOR_FLAGS` is kept), works around a macOS clang that reads pytensor's `-ld64` as a library name, and when the compiler still fails ends with one error line and writes no fit.
- `analyze` gives no band for a spread it cannot compute, and says why no configuration qualified and what to try. `analyze --json` prints one object (schema `loopmath.analyze/1`), and `analyze --home PATH` keeps its parse cache in that store. The research verbs move under `loopmath research --help`, and end with one error line on a missing or empty sweep folder.
- `skill install --dry-run` lists every file it would write and writes nothing, and `skill uninstall` says what it removed. `config get` lists every key loopmath reads, set or not, and `config set` refuses a key loopmath does not read. `prices` shows each source without build notes and marks the rates that are not confirmed. The onboard dry run and `doctor` say they keep the log parse cache, and `onboard` records what its labelling calls cost. Sessions in a folder outside git count under `(no repo)`. `workflows list` names the composed workflows onboard may use, and `workflows show` takes them.
- The README says `builder` serves its page on 127.0.0.1 only and no other command opens a network connection, and its commands match `--help`.

## 0.2.3 (2026-09-26)

### Prior

- The prior adds 40 new runs on the sweep harness, 20 each with gpt-6-sol (xhigh) and gpt-6-luna (low) as the implementer, 38 accepted (gpt-6-sol 20 of 20, gpt-6-luna 18 of 20). They are a second batch of the `sweep` source and pool with its earlier runs; `fit --without sweep` leaves out both batches. The prior now has 1,602 runs (sweep 700, e0 809, rq1 44, lanes 49).
- No real run date or clock time ships in any prior source (the price table's date and the build date stay). The `e0`, `sweep` and `rq1` runs now start at 1970-01-01 UTC and keep their real durations, as the `lanes` runs did in 0.2.2; the order of runs is as before, and on the same runs a fit's posterior is the same as with their real times. The prior's `built_at` is its build date only (`YYYY-MM-DD`, UTC).
- The `lanes` implement_review runs stop at the workflow's review budget of 3 rounds: a run that needed a fourth or fifth round to be approved counts as not accepted. 7 of the 29 turn from accepted to not accepted, all of them features. This lowers every model's chance on a feature task with no runs of your own by 0.04 to 0.09.
- With no runs of your own (solo at high effort, a feature task in a new repo), the chance of an accepted result and the run cost, 80% ranges (for the chance, over the prior's draws; for the run cost, of one simulated run), 0.2.2 after the semicolon: claude-opus-5-5 80% (46% to 99%; 90%), typical run $7.08, mean $33.12 ($0.87 to $77.07; $28.77); claude-fable-5-1 54% (8% to 95%; 68%), typical run $15.50, mean $52.98 ($1.15 to $127.72; $48.71); claude-sonnet-5 28% (2% to 71%; 33%), typical run $2.35, mean $9.40 ($0.26 to $23.91; $9.78); gpt-6-astra 61% (10% to 98%; 74%), typical run $3.88, mean $19.33 ($0.40 to $38.27; $19.09); gpt-6-sol 83% (52% to 99%; 86%), typical run $2.23, mean $7.08 ($0.30 to $17.07; $10.83); gpt-6-luna 32% (3% to 76%; 37%), typical run $0.06, mean $0.19 ($0.01 to $0.47; $0.29). gpt-6-sol and gpt-6-luna now have 21 and 20 runs of their own behind them (1 and 0 in 0.2.2). The chances are lower mostly because of the lanes review budget, and move toward the middle with the shared benchmark weight (below).
- On our own runs held out from the fit (the shipped `rq1` runs left out, 22 runs on a problem the fit has not seen), the predicted mean cost is 1.05x the actual, and 1.11x when the problem is named as a new one (0.2.2: 0.99x and 1.04x); all 22 costs and scores are inside their 80% ranges, as in 0.2.2.

### Benchmarks in the prior

- All efforts of one model on one benchmark share one weight: each of a model's k results on a benchmark gets 1/k of that benchmark's weight, and each effort keeps its own gap. A model with many published efforts no longer pulls harder than one with a single result.
- Each benchmark has its own weight in the shipped `benchmarks.toml`, chosen by leaving each model with runs out and predicting its runs from the benchmarks: all four stay at 5 runs (Terminal-Bench 4.0 and 2.1, pass rate and tokens); none moved. No other weight in 0, 1, 2, 10 or 20 lowered the held-out error by 5% for two thirds of the held-out models; the closest was 2.2%.
- `benchmark_prior_weight`: unset by default, which uses each benchmark's own weight (`config get` prints `(not set)`; it printed 5.0 in 0.2.2). A number replaces every benchmark's weight and is still shared over a model's efforts, so a value set in 0.2.2 now gives a model with five efforts about a fifth of its old pull; 0 turns benchmark priors off; a negative value is refused.

### The shipped prior is the one we fit with

- The release check proves the package carries our prior: every file of the installed prior bundle and `benchmarks.toml` has the same sha256 as the checkout it runs in, no file is missing on either side, and the run counts per source agree, for a local build and for `--online pypi` (run it from the released commit). `scripts/release-check.sh --prior-only DIR` runs that comparison alone on any installed `loopmath` folder.
- `loopmath onboard` says once what prior the answers start from, for example `Starting prior: loopmath 0.2.3, 1,602 runs (sweep 700, e0 809, rq1 44, lanes 49), 2 benchmarks (Terminal-Bench 4.0 and 2.1), built 2026-09-26.` (`prior` in `--json`). The onboard skill shows it to you; `loopmath prior show` starts with it; the results page shows it under its opening sentence, and names the fit's own starting prior instead when that fit was made by another loopmath version or left shipped runs or the benchmarks out (`--no-prior`, `--without`).
- The README says the prior ships inside the package, is the one we fit with, and is updated with each release.

### A new user sees the typical cost first

- While you have no finished runs of your own, `recommend`, the planning page, the builder page and the results page headline the typical run cost (the median) with its 80% range, show the mean on the next line ("higher because a few runs cost far more"), and say "Onboard to see your own costs". Runs in the shipped prior do not count as yours. Once you have runs, the mean comes first again, except where a workflow's 80% cost range is wider than 10x: there the typical run leads, without the onboarding line. Budgets, totals and the cost per accepted result still use the mean. The builder's chart plots the mean run cost, and while the typical run leads it says so on its axis, your build's label and a tapped point's card.
- JSON: the mean stays where it is. A prediction's `cost.usd` and `cost.tokens` gain `median`, from the same simulated runs as the 80% range; each `numbers.run_cost_usd` gains `typical_first`, the choice the pages follow; `recommend --json`, the builder's `/api/context` and the results page data gain `own_runs`.
- With no runs of your own, `recommend` for a feature task picks plan_implement_review gpt-6-sol/medium, gpt-6-luna/medium, gpt-6-sol/low: 90% in one run, a typical run $0.42 (mean $1.21), $2.59 per accepted result (0.2.2: plan_implement_review gpt-6-sol/medium, gpt-6-luna/xhigh, gpt-6-sol/low, 81%, $1.91 a run, $5.87 per accepted result). The reference, implement_review claude-opus-5-5/high, gpt-6-astra/xhigh, has a 66% chance, a typical run of $14.59 and a mean of $52.33 (0.2.2: 92%, mean $51.38).

### Fixes

- The builder's `/api/context` always lists the rescue workflow among the candidates (origin `rescue`, with its predicted numbers), as the spec says; before, it was missing when no search offered it.
- The builder page: a long workflow title shows the workflow's id when that is shorter (no special case for some titles); option rings that land on the same spot on the chart are moved apart, with a line to their true point.
- A share document with no source or org is the source `shared` (it was `shared:shared`).

## 0.2.2 (2026-09-25)

### Workflow builder

- `loopmath builder` serves the builder page: build your own workflow and see its estimates change with every edit. At the top, a chart of the chance to reach the target against cost (per run or per accepted result): your build is a large point that moves on each edit and leaves a trail of earlier builds, the options are numbered rings and the candidates dots; tap a point to start from it. In the middle, the workflow as a graph: tap a piece to change its model, effort, width or gate target on the piece itself; add and remove pieces, undo and redo. Below it, the next steps: every one-step change of your build, ranked by more chance, cheaper per accepted result or cheaper run; tap one to preview it on the chart, Apply to take it. Beside them, "Your build": its four numbers with their intervals, the change against the recommended option, and Copy build, a label to paste to your agent.
- `POST /api/predict_many` estimates a list of workflows in one call, in order, each exactly as `POST /api/predict` would.
- Every number carries `bands` (50, 80, 90 and 95% intervals), now also for the chance within the attempts. A prediction gives the expected review `rounds` and, for each piece a gate follows, `gate_pass`, the chance the gate approves.
- Errors and warnings name the piece they are about: `{piece, message}` (plain strings in 0.2.1).
- `/api/context` gains `goal_config_id`. The catalog counts the runs behind each model by role and effort (`runs_behind: {total, by_role, by_effort}`, a count in 0.2.1) and the runs of each role (`roles: [{id, runs}]`, names in 0.2.1).
- `--start CFG` opens any option's or candidate's configuration; with `--rec REC` the builder answers for a stored recommendation.

### recommend: the current models

- With neither `--models` nor `models.allowed` set, `recommend` and the builder offer the current models: claude-opus-5-5, gpt-6-astra, gpt-6-sol, gpt-6-luna, claude-sonnet-5 and claude-fable-5-1 (0.2.1 took the models of your usual workflow).
- A workflow on a model outside that list is retired: its runs stay data, and a usual workflow on it stays the reference line, labelled "(retired model)" (`reference.retired_models` in the JSON), but it is never the pick, a choice, a candidate or the rescue. With no candidate on the offered models, `recommend` exits 1 and says to name them with `--models` or `models.allowed`. The builder answers a retired model with an error on its piece.

### Planning page

- Each option has a line "Customize in the builder" with the command `loopmath builder --rec <rec> --start <config>` and a Copy button: the page is a file and cannot start the builder itself.

### Prior

- The prior adds Terminal-Bench 2.1 as run by Artificial Analysis (one harness, Terminus 2, for nine of the twelve current models, with token use). SWE-Bench Pro is not added: its public leaderboard lists none of the current models.
- A new shipped source, `lanes`: 49 runs of loopmath's own build lanes: 29 implement_review runs, claude-opus-5-5 implementing and gpt-6-astra reviewing, with their 72 review rounds and verdicts; 20 solo runs (9 on claude-opus-5-5, 9 on gpt-6-astra, one each on gpt-6-sol and claude-fable-5-1). No date or clock time ships: each run starts at 1970-01-01 UTC and keeps its real durations. `fit --without lanes` leaves it out.
- A model version's run cost moves with its list price. A version with few runs of its own is priced from its family's runs, scaled by its price against theirs; the price counts like 5 of its own runs (`meta.json` `price_offsets`). With no runs of your own (solo at high effort, a feature task in a new repo), mean run cost and 80% predictive range (10th to 90th percentile of one simulated run), 0.2.1 in brackets: gpt-6-sol $10.83 ($0.39 to $21.80; $18.85), gpt-6-luna $0.29 ($0.01 to $0.61; $0.75), claude-opus-5-5 $28.77 ($0.90 to $61.50; $32.12), claude-fable-5-1 $48.71 ($1.59 to $114.19; $72.72), gpt-6-astra $19.09 ($0.42 to $34.48; $18.98). These include the lanes runs and Terminal-Bench 2.1.
- With no runs of your own, `recommend` for a feature task now picks plan_implement_review gpt-6-sol/medium, gpt-6-luna/xhigh, gpt-6-sol/low: 81% in one run, $1.91 a run, $5.87 per accepted result (0.2.1: plan_implement_review gpt-6-astra/low three times, $10.80 a run, $15.35 per accepted result).

### Fixes

- `config get benchmark_prior_weight` shows 5.0, the weight the fit uses (it showed 1.0).
- An imported share is the source `shared:<org_hash>` in `fit`, `meta.json` and `fit --without`, the name `prior import-shared` prints (it was `shared:shared:<org_hash>`, so `fit --without shared:<org_hash>` failed). If you imported a share file, refit after upgrading: old fits keep the `shared:shared:<hash>` source name until the next fit.

## 0.2.1 (2026-09-25)

### recommend: cost per accepted result and the rescue

- A missed run is priced by retrying with a rescue workflow (rescue kind `retry`, the new default). Each further attempt on the same task has half the chance of the one before (`rescue.decay`, default 0.5), up to 3 attempts in all, counting the first run (`rescue.max_attempts`). The rescue cost is the mean spend of those retries over their mean chance of success, so draws near zero no longer hide behind the mean chance. `rescue.max_attempts = 1` means no retries. The kinds `redo_usual`, `person` and `none` stay as config options.
- The rescue workflow is the cheapest candidate whose chance is at least `rescue.min_chance` (default 0.70). When none reaches it, it is the most likely one, and `rescue.basis` says so. `rescue` gains `config`, `chance`, `run_cost_usd`, `decay`, `max_attempts`, `min_chance` and `p_accepted`.
- With a score target and no usual workflow, the reference is the recorded workflow with the highest chance to reach the target (ties: the lower run cost), no longer the one with the lowest cost per success.
- Every `numbers` object and every choice gain `p_accepted_within` (the chance of an accepted result within `attempts` attempts) and `bands` (50, 80, 90 and 95% central intervals for the chance, the run cost and the cost per accepted result).
- With a score target, `choices` gains `most_likely`, the workflow most likely to reach the target, unless it is already another choice. There are up to five choices, each with `option`, its number from 1 in array order.
- `recommend --brief` leaves `bands` out; the full `--json`, the stored recommendation and the page data keep them.
- The message and the plan skill say it plainly: the run cost is what the agents cost for one run; the cost per accepted result adds the expected cost of fixing a miss by retrying with the rescue workflow. The chance of one run and the chance within the attempts are shown apart.

### fit

- Two fits of the same data give the same output: every head's draws are seeded from the fit's data and settings, not from the fit id.
- Under a time box, effort and the workflow's shape (topology, position) move the predicted cost of a run less, since a timeboxed run's cost depends mostly on its horizon. The search prices timeboxed tasks with the same weights. Fits made before 0.2.1 keep their old weights.

### Skills and CLI

- The plan skill works outside a git repo: a repo the user names becomes `--repo`, and with no git checkout it leaves out `--base-commit` and says so in one line.
- The import and update-fit skills say once when your runs are also in a shipped prior (`shipped_overlap` in the `run import` and `fit` JSON).
- `run import --brief`: counts, failures, the overlap and the next step, in a few lines of JSON.
- Payback is one number: `payback_runs` (at least 1), used by the message and the skill.
- The plan skill lists the choices by option number, with the chance of one run, the run cost, the cost per accepted result and the chance within the attempts. You can paste "option 2" from the planning page.
- Top-level help: `run` lists `record`; `recommend` says it gives choices.
- `run start --choice` accepts `most_likely`, and run labels name each piece's width (`2 x model/effort`), as the choices and pages do.

### Workflow builder

- `loopmath builder` starts a local server on 127.0.0.1 for building your own workflow: `GET /api/context` gives the task, the choices, the candidates and the catalog of models and harnesses; `POST /api/predict` estimates a workflow you send, with the same numbers as `recommend`. The page it serves is a plain placeholder in this release.

### Pages and posterior text

- The planning page opens with a chart of chance against cost: every option as a point, numbered, with thin interval lines on both axes. Toggle between the cost per accepted result and the run cost.
- Where a page drew a distribution shape, it now shows a dot for the mean, a line for the 80% range and thinner lines for the 90% and 95% ranges.
- Tables on the planning, results and runs pages sort by a click on a column head.
- The planning page's button says "Copy option" and copies `option <n>: <label>`, to paste into the conversation with your agent. An info icon beside the run cost and the cost per accepted result explains the two, and a column shows the chance within the attempts.
- `loopmath posterior` (text) leads with the target metric and the models you ran. Rows about models never run here are hidden, with one line saying how many; `--all` shows them. `--json` is unchanged.

## 0.2.0 (2026-09-25)

### Upgrading from 0.1

- A fit written by 0.1.0 or 0.1.1 is not read: the model's nodes changed (design version 3). `recommend` and `posterior` name the old fit and ask for `loopmath fit` (exit 5); `status` marks it not usable (`fit.usable` and `fit.problem` in `--json`) and `doctor` warns. Run `loopmath fit` once after upgrading.

### Skills

- `loopmath skill install` writes six skills, one per job (`loopmath`, `loopmath-onboard`, `loopmath-import-runs`, `loopmath-update-fit`, `loopmath-plan-task`, `loopmath-record-run`), each with a shared `reference.md` of the commands and JSON fields they use. The default target is every agent whose home exists; `--dir PATH` installs into another project. `skill show NAME` prints one skill.
- The installer touches only files it wrote: it lists them with their sha256 in `.loopmath-skills.json` beside the skill folders. A skill file you changed is kept with a note; any other file where a skill goes stops the install before its first write, naming the path. The 0.1 single skill is replaced or removed only when it is the text 0.1.0 or 0.1.1 shipped. A linked `AGENTS.md` keeps its link: the file it points to gets the block and keeps its mode.
- `doctor` warns, with the install command, when a skill is missing, older than this loopmath, or the 0.1 single skill is still there.

### recommend and run

- `recommend --json --brief` keeps what an agent reads (`rec`, `task`, `fit`, `rule`, `reference`, `goal`, `rescue`, `choices`, `message`, `notes`), under 10 KB. With `--html`, `page` is the path of the page it wrote.
- `run start --rec REC --choice KEY` starts an option of a stored recommendation (`goal`, `pair`, `reference`, `cheapest_run`) with its settings. The JSON gives each run's `label` and `piece_settings` (harness, model and effort per piece).
- Any `run start --rec` keeps the rule the recommendation was made for, a score target included. `--rule NAME` replaces it.
- A run stores the task as it was priced, never recommend's view of it (`group_chain`, `support`, `horizon`, `inherited_features`, `notes`), whether it starts from `--choice` or from a saved `recommend --json` given as `--task-file`.
- `loopmath run record` records a finished run in one call, by session id, or by working directory and time, reading the matched session logs, with test results and scores: the attempts, the costs from the logs, the outcome and the receipt (`loopmath.run.record/1`). Sessions of one piece that overlap in time are copies in one round, up to the piece's width.

### recommend: workflow search

- `recommend` searches eligible builder and recorded shapes across allowed settings, not only the catalog's workflows: every allowed model and effort per piece, and parallel copies that differ in model. It uses an exact front of cost versus the model's mean predictor and per-draw optima (the best configuration in each of 200 posterior draws), followed by rescoring with the full prediction and a one-piece polish of the pick and every reached curve row. Your usual workflow or the reference always stays in the comparison. The limits are in spec 05 section 1a: a curve row can miss a slightly cheaper configuration that is off the front, outside the rescored winners and not reached by the polish, and a shape outside the exact method is listed in `search.skipped`. With the shipped prior and a few dozen runs of your own it takes about 2 s.
- When the pick is not the reference, its chance is below the reference's, and a miss is priced (redone with the reference, or finished by a person), `goal.strategy` and the message say it in one sentence: try the pick first; if it misses (about N in 10 tasks), the reference rescues it or a person finishes it; the expected cost per accepted result against the reference alone.
- `recommend --json` gains `search` and `goal.strategy`; candidates carry `search: {on_front, wins}`, choices and curve rows carry `wins`, and search finds have the origins `front`, `thompson` and `polish`. `--brief` leaves `search` out.

### Task features and the horizon

- Declare your own task fields in config under `[features.<key>]`: a category, a yes or no, or a number with edges and labels; who fills it (`labeller` or `orchestrator`); optionally the types and repos it applies to. `loopmath config set features.<key>` checks the declaration and keeps the old one when it is wrong; `task-types` lists the fields. A run stores a declared value as given.
- A feature value enters the model once enough fitted tasks carry it (`min_tasks`). A task loopmath has seen takes the values its fitted runs agree on. The fit summary gains `features:` and `horizon:` lines.
- `--horizon TIME` on `recommend`, `posterior` and `run start`: the time a run has. Without it a task takes the horizon of its earlier runs, then of its subtype, then of its type and repo. A horizon counts relative to the fit's reference (the lower median of its timeboxed runs), so a task with the usual horizon gets the usual estimate; a time box against no time box counts only when a source has both kinds, and the fit's `horizon:` line says which applies. When every timeboxed run in the fit has the same horizon, another `--horizon` is priced from the prior's slope, and the task's note says so: its effect is from the prior, not the data. `recommend --json` shows `horizon`, `inherited_features` and `notes` in its task block.

### onboard

- A group of sessions nothing could type is stored as type `unknown`, and gets no usual workflow. loopmath's own labelling calls and short harness probes are skipped and counted (`groups.skipped`); list your own pipelines under config `onboard.skip`.
- `onboard --dry-run`, and `onboard` without `--labeler`, list each labeller this machine can run with its expected cost, and `none`.

### belief model

- Shapes: a workflow whose roles differ from the catalog workflow of the same id is its own shape, and parallel copies of one role form a group.
- Position x source and family x source: a price level measured in shipped data reaches your runs through the position and the model family, and your own runs set it for you.
- Antithetic draws: two fits of the same data give the same score means.
- Exploration gains are computed exactly: the look-ahead updates the chance of success by exact Bayes over the fit's draws, where a linearized update understated the value of trying a second workflow and left some fits with no `pair`.

### Pages

- The results page (`loopmath posterior --html`, same command) answers five questions in one scroll, each with a sentence: which workflow reaches your target (ranked by the chance to reach it, with your runs as dots), which model and effort, whether more spend is worth it, how sure the estimates are, and what was fitted. `posterior --target NAME>=X` sets the target; without it the page takes the newest recommendation's for the same type and repo. The earlier detail sections are still there, collapsed.
- The planning page (`loopmath recommend ... --html`) starts with the pick: the workflow graph, its settings, three numbers with their 80% ranges and the command to start it. The pick, the pair, the reference and the cheapest run copy as `loopmath run start --rec REC --choice KEY`, with the horizon the estimate used. Every option is below, cheapest per accepted result first.
- The posterior view JSON (`loopmath.view.posterior/1`) gains `results` (rows with `p_accepted`, and `chance_from`), `units`, `runs` and `score_name`; every 0.1 key keeps its meaning.
- With too few scored runs for a score estimate, both pages price and rank by the chance of an accepted result and say so in one sentence; the score estimate is shown apart where the fit has one.
- A second `--html` page written in the same second is named `-2`, `-3` instead of replacing the first.

### OCP

- The graph extractor writes `source_contract: loopmath_graph/1`. A document with the earlier `dagr_graph/1` reads as before.

## 0.1.1 (2026-09-24)

### recommend

- The workflows you recorded for the task's type and repo (else its type), designed runs included, are candidates with their own shape and width: up to 60, most runs first, and one-step edits of the first 30. A catalog or edited workflow that runs the same as a recorded one is listed once.
- With no usual workflow, the baseline is a reference: your best recorded workflow by expected cost per accepted result, labelled as such ("no usual workflow; reference: your best recorded workflow (...)"). Text and JSON never call a workflow you did not run "your usual".
- Codex offers `max` effort for the gpt-5.6 and gpt-6 models, and candidates use every effort you have run.
- The rescue is named once at the top. Each workflow shows its run cost with the median beside the mean, the expected rescue, and the cost per accepted result; a score target's chance to reach carries its 80% range.
- `recommend --json` is `loopmath.recommend/2`: `reference`, `numbers`, and `choices` (at most four options an agent can show before it asks one question); `usual` is null when you have none.
- `recommend --fit ID` and `posterior --fit ID` read a kept fit.

### fit, status and sources

- Runs in your store are yours, whatever their `task.source` says. A shipped source name never matches them: `fit --without rq1` leaves out only the shipped RQ1 runs, while `--without user` and `--without shared` still leave out your runs and your shared imports. When a stored run has the same id as a shipped one, your copy is used, and `run import`, `fit` and `status` say so once.
- `fit` is about four times faster (a block factorization, Newton steps, and lazy imports).
- `status` names the current fit's options and counts, for example `fit: fit_..., 0 min old, --without rq1, runs 1469 prior + 44 yours`.
- `posterior --subtype S --feature K=V` predicts for that task.

### run import, runs, ocp validate

- `run import` takes several files or a directory, with one refit at the end; `--no-fit` skips it.
- `ocp validate` ends with `N passed, M failed`.
- `runs RUN` works as `runs --run RUN`; the table shows the model and effort of each piece, and `--wide` adds the configuration id.
- Plurals and units read correctly (`1 run`, `heldout_perf 3140`).
- `plan` is hidden from `--help` and prints a note on stderr that it is experimental; its output is unchanged.

### onboard

- Reading the history uses up to 8 worker processes (one per CPU). Set `LOOPMATH_WORKERS=1` to keep everything in one process.

### OCP

- `cost.output_tokens` includes reasoning tokens; `reasoning_tokens` is a breakdown a reader never adds. The OpenCode adapter now adds reasoning into `output_tokens`.
- `model.raw` keeps a label the source wrote with the effort in it; a producer never builds one, and effort known separately goes in `effort`.
- The full-fields example records an accepted run without a rescue.

### Views

- The posterior page lists every configuration recorded for the task's type and repository, grouped by workflow graph, with no cap.
- A piece that runs several workers is drawn as one box per worker (up to 6), and configuration labels name the width (`best_of_n: 3 x gpt-5.6-sol/xhigh`).
- The plans page names the rescue once, adds an expected rescue column, shows the chance to reach a score target with its range and the median run cost beside the mean, and names the reference when you have no usual workflow.
