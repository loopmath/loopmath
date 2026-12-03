# Error rates: what we aim at, and what was measured

A verdict says to adopt a candidate, or to keep the base. It comes from the belief: a candidate is adopted when the
belief is sure enough that it meets the goal against the base, and the base is kept when it is sure enough that none
does. How sure is enough is the line. This page says what the line aims at, what it gave, and how we know.

1. [The target](#the-target)
2. [How it was measured](#how-it-was-measured)
3. [The table of lines](#the-table-of-lines)
4. [The rates on the check experiments](#the-rates-on-the-check-experiments)
5. [Finding a gain, and what it costs](#finding-a-gain-and-what-it-costs)
6. [Is the stated `sure` honest?](#is-the-stated-sure-honest)
7. [The pair test beside it](#the-pair-test-beside-it)
8. [What was not measured](#what-was-not-measured)
9. [Running it again](#running-it-again)

## The target

On the 0.5.3 planner measured at `080f43c`, the existing decision table recommended **36 wrong switches in
1,883 experiments** where a switch could be judged. The same table on `79ded76` gave **47 in 1,883**.
Across 2,074 experiments with a real gain, the new engine found **719** (34.7%), down from **773** (37.3%).
Both comparisons used the same seeds and budgets. The study measured 12,403 simulated experiments in all.

The default target is at most 5% wrong switches when no candidate improves on the base. It applies to the
settings studied here and carries sampling uncertainty. Two of 28 measurable settings exceeded 5% on this engine,
down from four. Both had two candidates, 64 blocks and 16 planned looks.

| Setting | Earlier engine | 0.5.3 planner | 95% interval on 0.5.3 |
| --- | --- | --- | --- |
| Best quality, both candidates equally good | 4/60 (6.7%) | 4/60 (6.7%) | 2.62% to 15.93% |
| Cheapest within the quality limit, rival 30% cheaper | 3/60 (5.0%) | 4/60 (6.7%) | 2.62% to 15.93% |

For the margin goal, a cheaper candidate now qualifies exactly at the allowed loss. The earlier test counted
a cheaper candidate exactly 0.1 worse as a wrong switch. The current test puts the candidate 0.100000001
below the base, just outside the allowed loss. The earlier 95% interval for its 3/60 result was 1.71% to 13.70%.

The checks use the same random starts across settings. A 95% Wilson interval describes one row. Pooling those
rows gives a count of outcomes across the study, but shared starts prevent treating them as independent trials.
The tuning cushion was also chosen after the original checks. These measurements cannot guarantee a user a
5% error rate. An experiment that supplies its own `sure` uses its own cutoff and has no measured error rate here.

In the 1,003 longer-budget real-engine comparisons, the existing table gave **30** wrong switches (3.0%) and
a flat 0.95 cutoff gave **148** (14.8%). On the earlier engine these same comparisons gave 37 and 165.
Loopmath 0.5.3 keeps the thresholds shipped in 0.5.2. Recalibration on this planner produced different values in
101 of 180 cells. On the same held-out experiments at the default 5% target, those recalibrated values gave
46 wrong switches in 1,883 cases and recovered 740 of 2,074 true gains. Six of 28 measurable settings exceeded 5%.

The tables below contain the shipped lines, which gave the existing-table results above.

At the 10% target, the shipped table had four settings above target. One was a single experiment with thirty
candidates under dollars per accepted result (one wrong switch in one attempt). With eight candidates of equal quality on the
real engine, the dollars-per-accepted-result goal switched incorrectly in 11 of 60 experiments (18.3%, 95% Wilson
interval 10.6% to 29.9%). The target and uncertainty apply to each setting individually.

## How it was measured

A made up customer runs experiments whose truth is planted: how good each candidate is, what a run costs, how much
runs and judges vary. It drives each experiment as a customer would, through the same application a customer gets:
it asks `next`, makes the runs it is handed with their scores and dollars drawn from the truth, writes them to the
log, and asks again until the answer is to stop. The policy and the engine are the real ones. The log and the store
are kept in memory, which changes nothing they hand on.

**One set of experiments gives the error of every line.** While an experiment is played, the line is set out of
reach, so it never stops early, and every look at the verdict is written down with what the verdict rule reads at
it: each candidate's `sure`, whether it has its least number of runs, the chance that none meets the goal, the runs
and dollars so far. The runs the policy hands out do not depend on the line: it reads the line only to ask for a
verdict. So the experiment a line would give is the written one, up to its first look where that line gives a
verdict. To read a line back, the verdict function of the contracts is asked again at each written look, with the
numbers written there in place of the engine's. Read back that way, the verdict, the candidate, the stated `sure`
and the runs agree with an experiment run with the line stated, in every case we compared (84 of 84, on both
engines).

**The truths.** The base is one candidate; the others are, by family:

| Family | Truth | Used for |
|---|---|---|
| `equal` | every candidate is the base again | the lines, under the goal of quality and of dollars per accepted result |
| `at_margin` | every rival costs 30% less and loses exactly the allowed margin | historical strict calibration and a current positive adoption check |
| `outside_margin` | every rival costs 30% less and loses the allowed margin plus 1e-9 | current margin calibration, engine comparison and fresh null checks |
| `parts` | candidates are a grid of two parts, and no part changes anything | a check |
| `no_dollars` | as `equal`, and one candidate never states its dollars | a check that a goal with cost in it gives that candidate no verdict |
| `over_cap` | under the goal of quality with a cap of 0.8 dollars a run, the base costs 0.7 dollars and every other candidate is better by 0.1 and costs 1 dollar | a check of the cap |
| `one_best` | one candidate is better by the gain (margin goal: as good and 30% cheaper) | finding a gain; the size table |
| `just_under` | one is better by the gain, and every other one by 0.7 of it | picking the best of several good ones |
| `drawn` | each candidate's gain drawn from a normal with sd 0.05 | is the stated `sure` honest |

For same seed comparisons, match the current `outside_margin` cell to the historical `at_margin` cell with the same goal,
candidate count, score form, budget, engine and seed. Exact equality stays a positive regression. The offset applies
only to planted quality. The published table and the contract comparison use the same margin as before.

Every experiment has 24 tasks with shifts of sd 0.15, runs that vary by sd 0.1 around their truth, one judge with
noise 0.05, and dollars that vary by 30% around 1 dollar a run. The goals are the three of the contracts: the best
quality (`best_under_cost`, no cap except in the check of the cap), the cheapest within a margin of 0.1
(`cheapest_within_margin`) and the fewest dollars for each accepted result (`cost_per_accepted`, accepted at 0.5,
scored pass or fail). Truths are judged by the contract's `goals.meets`, which reads the dollars where the goal's
`reads_cost` says so, the cap included.

**The looks are the ones the real policies make.** With two candidates the policy looks before each batch of 4
blocks; with more, after each batch of 4 runs of each candidate. The number of looks a policy plans follows from the
budget: an experiment with no budget gets 30 blocks and plans 8 looks. We measured 2 candidates at budgets of 4, 8,
16, 30 and 64 blocks (1 to 16 looks), 4 candidates at 8, 16 and 30 blocks, 8 candidates at 30 blocks, and 30
candidates at 30 blocks. With 4 blocks no candidate reaches its least number of runs (6), so no verdict can come;
those cells are left out of the table.

**The engines.** The lines of two and four candidates were tuned on the real engine. Those of eight and thirty were
tuned on the exact engine (the fake one, a normal model whose numbers are exact), because one experiment of eight
candidates takes 15 to 20 seconds on the real engine, and one of thirty several minutes. Eight and thirty candidates
were also run on the real engine, on fewer experiments, as a check; and two and four candidates on the exact engine,
to see which way its lines differ from the real engine's.

In the study that set the published lines, the two engines differed. Under the goals with dollars in them the real engine needed the higher lines: at a rate of 0.05, two
and four candidates need 0.977 and 0.989 under the margin goal on the real engine, against 0.954 and 0.978 on the
exact one, and 0.977 and 0.990 against 0.955 and 0.968 for dollars per accepted result. Under the goal of quality,
two candidates need 0.968 on the real engine against 0.960, and four 0.988 against 0.996. So a line tuned on the
exact engine has its miss, one less the line, scaled by the smallest ratio of the real engine's miss to the exact
engine's seen at two and four candidates, for its goal and rate, and never by more than 1: at 0.05, by 0.79 for
quality, 0.50 under the margin goal and 0.30 for dollars per accepted result. This only raises lines.

**Tuning and checking.** For each cell (goal, candidates, budget) the line is the lowest at and above which the share
of experiments that adopt a candidate is at most 0.8 of the wanted rate, on one set of seeds. The table is then read on
other seeds, never used to tune a cell's line, and the rates below come from those; the margin of 0.8 was chosen after
reading them (see "The target").

## The table of lines

How sure the belief must be before a verdict, by goal, number of candidates (the base counted) and the looks the
policy plans. The tables for wanted rates of 0.01 and 0.1 are in `src/loopmath/errors/table.py`.

**quality** (`best_under_cost`), wanted rate 0.05:

| candidates | 1 look | 2 looks | 4 looks | 8 looks | 16 looks |
|---|---|---|---|---|---|
| 2 | 0.9500 | 0.9500 | 0.9500 | 0.9684 | 0.9868 |
| 4 | 0.9500 | 0.9500 | 0.9755 | 0.9882 | 0.9941 |
| 8 | 0.9964 | 0.9964 | 0.9964 | 0.9964 | 0.9982 |
| 30 | 0.9989 | 0.9989 | 0.9989 | 0.9989 | 0.9994 |

**cheapest within the margin** (`cheapest_within_margin`), wanted rate 0.05:

| candidates | 1 look | 2 looks | 4 looks | 8 looks | 16 looks |
|---|---|---|---|---|---|
| 2 | 0.9500 | 0.9500 | 0.9500 | 0.9771 | 0.9921 |
| 4 | 0.9500 | 0.9500 | 0.9743 | 0.9888 | 0.9944 |
| 8 | 0.9962 | 0.9962 | 0.9962 | 0.9962 | 0.9981 |
| 30 | 0.9989 | 0.9989 | 0.9989 | 0.9989 | 0.9994 |

**dollars per accepted result** (`cost_per_accepted`), wanted rate 0.05:

| candidates | 1 look | 2 looks | 4 looks | 8 looks | 16 looks |
|---|---|---|---|---|---|
| 2 | 0.9500 | 0.9500 | 0.9500 | 0.9766 | 0.9834 |
| 4 | 0.9500 | 0.9500 | 0.9712 | 0.9902 | 0.9951 |
| 8 | 0.9905 | 0.9905 | 0.9905 | 0.9905 | 0.9952 |
| 30 | 0.9993 | 0.9993 | 0.9993 | 0.9993 | 0.9996 |

How the table was made and is read:

- **Tuned with a margin.** Each cell's line is the lowest at and above which at most 0.8 of the wanted rate of its
  tuning experiments adopt a candidate. The margin was chosen after seeing the check: tuned to the rate itself, the
  lines sat on the noise of the tuning seeds and gave 54 wrong adoptions in the 1003 check experiments where the table
  binds. Tuning at 0.8 gave 44 at the time. The same comparison gave 37 on the earlier engine and 30 on this 0.5 engine.
- **Never below one less the wanted rate** (0.95 for 0.05). With few looks the engine is cautious: two equal
  candidates with 2 looks are wrongly adopted at a line of 0.95 in 1 to 4 of 400 experiments. A verdict still never
  states less than one less the target.
- **Eight and thirty candidates** were tuned on the exact engine and moved to what the real engine needs (see "The
  engines" above). Thirty candidates rest on 20 experiments a goal, so their row is the line at which none of the 20
  adopted: rough, and high.
- **A cell not measured** takes the measured cell with more looks, else more candidates; the table then grows with
  the looks and the candidates. Reading it, an experiment takes the next row and column up; past the last column or
  row the line is spread, `1 - (1 - line) * last / wanted`, as if each further look or candidate spent its own share.
  When the policy cannot say how many looks it plans, the last column is read.

## The rates on the check experiments

These are the saved check experiments on the 0.5.3 planner at `080f43c`. Each row compares the existing table at
the 5% target with a fixed 0.95 cutoff. Finishing undecided counts as no wrong switch. Each interval is for its row.

| goal | truth | candidates | budget (looks) | engine | experiments | wrong adoptions, table | share | 95% range of this row | wrong adoptions, flat 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| quality | all equal | 2 | 8 blocks (2) | real | 100 | 0 | 0.0% | 0.0% to 3.7% | 0 |
| quality | all equal | 2 | 16 blocks (4) | real | 100 | 1 | 1.0% | 0.2% to 5.4% | 1 |
| quality | all equal | 2 | 30 blocks (8) | real | 100 | 4 | 4.0% | 1.6% to 9.8% | 6 |
| quality | all equal | 2 | 64 blocks (16) | real | 60 | 4 | 6.7% | 2.6% to 15.9% | 10 |
| quality | all equal | 4 | 30 blocks (8) | real | 60 | 0 | 0.0% | 0.0% to 6.0% | 10 |
| quality | all equal | 8 | 30 blocks (8) | real | 60 | 0 | 0.0% | 0.0% to 6.0% | 13 |
| quality | all equal | 8 | 30 blocks (8) | exact | 40 | 1 | 2.5% | 0.4% to 12.9% | 13 |
| quality | all equal | 30 | 30 blocks (8) | real | 1 | 0 | 0.0% | 0.0% to 79.3% | 1 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 2 | 8 blocks (2) | real | 100 | 0 | 0.0% | 0.0% to 3.7% | 0 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 2 | 16 blocks (4) | real | 100 | 1 | 1.0% | 0.2% to 5.4% | 1 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 2 | 30 blocks (8) | real | 100 | 5 | 5.0% | 2.2% to 11.2% | 8 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 2 | 64 blocks (16) | real | 60 | 4 | 6.7% | 2.6% to 15.9% | 15 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 4 | 30 blocks (8) | real | 60 | 0 | 0.0% | 0.0% to 6.0% | 10 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 8 | 30 blocks (8) | real | 60 | 0 | 0.0% | 0.0% to 6.0% | 21 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 8 | 30 blocks (8) | exact | 40 | 0 | 0.0% | 0.0% to 8.8% | 11 |
| cheapest within the margin | just beyond the margin, 30% cheaper | 30 | 30 blocks (8) | real | 1 | 0 | 0.0% | 0.0% to 79.3% | 1 |
| dollars per accepted result | all equal | 2 | 8 blocks (2) | real | 100 | 1 | 1.0% | 0.2% to 5.4% | 1 |
| dollars per accepted result | all equal | 2 | 16 blocks (4) | real | 100 | 2 | 2.0% | 0.6% to 7.0% | 2 |
| dollars per accepted result | all equal | 2 | 30 blocks (8) | real | 100 | 2 | 2.0% | 0.6% to 7.0% | 3 |
| dollars per accepted result | all equal | 2 | 64 blocks (16) | real | 60 | 1 | 1.7% | 0.3% to 8.9% | 6 |
| dollars per accepted result | all equal | 4 | 30 blocks (8) | real | 60 | 3 | 5.0% | 1.7% to 13.7% | 9 |
| dollars per accepted result | all equal | 8 | 30 blocks (8) | real | 60 | 2 | 3.3% | 0.9% to 11.4% | 16 |
| dollars per accepted result | all equal | 8 | 30 blocks (8) | exact | 40 | 0 | 0.0% | 0.0% to 8.8% | 3 |
| dollars per accepted result | all equal | 30 | 30 blocks (8) | real | 1 | 0 | 0.0% | 0.0% to 79.3% | 1 |
| quality | shared parts, none matters | 4 | 30 blocks (8) | real | 60 | 2 | 3.3% | 0.9% to 11.4% | 11 |
| quality | all equal (pass or fail) | 2 | 30 blocks (8) | real | 100 | 3 | 3.0% | 1.0% to 8.5% | 7 |
| quality, cap 0.8 dollars | better by 0.1, over the cap | 2 | 30 blocks (8) | real | 100 | 0 | 0.0% | 0.0% to 3.7% | 0 |
| quality, cap 0.8 dollars | better by 0.1, over the cap | 4 | 30 blocks (8) | real | 60 | 0 | 0.0% | 0.0% to 6.0% | 0 |

Eight candidates, whose lines were tuned on the exact engine, were wrongly adopted on the real engine in 2 of 180
experiments. Thirty candidates were run on the real engine once a goal (several minutes each): none was wrongly
adopted under the table, every one at a flat 0.95.

Where the goal has cost in it and one candidate never states its dollars, no verdict may adopt it or keep the base;
none was given in 40 of 40 experiments under the margin goal and in 40 of 40 under dollars per accepted result.
Those experiments count for that check and nothing else: they are left out of the verdict counts (adopted, kept, no
verdict), the wrong adoptions, the misses and the regret, and their dollars are known dollars only, the candidate
with none adding nothing.

**Candidates with shared parts.** Four candidates built from two ineffective parts led to 2 wrong switches in 60
(3.3%, 95% interval 0.92% to 11.36%), down from 6 in 60. The table was tuned on candidates that share no parts.

**The cap.** Under the goal of quality with a cap of 0.8 dollars a run, candidates better by 0.1 at 1 dollar a run
against a base at 0.7 dollars meet no goal. No verdict adopted one, with the table or a flat 0.95: two candidates, 0
in 100 (the base kept in 98, no verdict in 2); four candidates, 0 in 60 (kept in 54). It is an easy case, a third
over the cap; a candidate whose dollars sit close to the cap was not measured.

## Finding a gain, and what it costs

With the existing table, the new engine found 719 of 2,074 real gains across the 27 recovery settings. The earlier engine found 773 on the same seeds. The rows below show the settings with one planted gain. The gain is what the better
candidate gains in the goal's own score, on average over the experiments of the row: under dollars per accepted
result the gain was planted in quality before the pass mark, so the share of runs accepted rose by a different amount
in each experiment (0.148 to 0.262 for a planted 0.1 at two candidates and 30 blocks), and the saving is the mean
over them. `found` is the share of experiments that adopted the better candidate; `runs used` and `dollars` are
means, as most experiments stop before their budget. No experiment here adopted a candidate that was not better.

| goal | candidates | the better one's gain (mean over seeds) | blocks | runs | found | runs used | dollars |
|---|---|---|---|---|---|---|---|
| quality | 2 | 0.05 in quality | 8 | 16 | 1% | 16.0 | 16.02 |
| quality | 2 | 0.05 in quality | 16 | 32 | 18% | 31.1 | 31.12 |
| quality | 2 | 0.05 in quality | 30 | 60 | 43% | 53.0 | 53.13 |
| quality | 2 | 0.1 in quality | 8 | 16 | 6% | 16.0 | 16.02 |
| quality | 2 | 0.1 in quality | 16 | 32 | 56% | 29.3 | 29.34 |
| quality | 2 | 0.1 in quality | 30 | 60 | 93% | 40.2 | 40.32 |
| quality | 4 | 0.1 in quality | 30 | 120 | 85% | 89.3 | 89.88 |
| quality | 8 | 0.1 in quality | 30 | 240 | 70% | 188.9 | 187.34 |
| cheapest within the margin | 2 | 30% cheaper, as good | 8 | 16 | 7% | 16.0 | 13.64 |
| cheapest within the margin | 2 | 30% cheaper, as good | 16 | 32 | 59% | 28.8 | 24.47 |
| cheapest within the margin | 2 | 30% cheaper, as good | 30 | 60 | 92% | 42.7 | 36.47 |
| cheapest within the margin | 4 | 30% cheaper, as good | 30 | 120 | 85% | 93.5 | 86.92 |
| cheapest within the margin | 8 | 30% cheaper, as good | 30 | 240 | 90% | 186.4 | 177.85 |
| dollars per accepted result | 2 | 0.106 in the share accepted (18% fewer dollars per accepted; planted 0.05 in quality) | 8 | 16 | 2% | 16.0 | 16.02 |
| dollars per accepted result | 2 | 0.106 in the share accepted (18% fewer dollars per accepted; planted 0.05 in quality) | 16 | 32 | 12% | 31.2 | 31.17 |
| dollars per accepted result | 2 | 0.106 in the share accepted (18% fewer dollars per accepted; planted 0.05 in quality) | 30 | 60 | 14% | 57.1 | 57.30 |
| dollars per accepted result | 2 | 0.205 in the share accepted (29% fewer dollars per accepted; planted 0.1 in quality) | 8 | 16 | 5% | 16.0 | 16.02 |
| dollars per accepted result | 2 | 0.205 in the share accepted (29% fewer dollars per accepted; planted 0.1 in quality) | 16 | 32 | 22% | 30.3 | 30.32 |
| dollars per accepted result | 2 | 0.205 in the share accepted (29% fewer dollars per accepted; planted 0.1 in quality) | 30 | 60 | 36% | 53.1 | 53.40 |
| dollars per accepted result | 4 | 0.203 in the share accepted (29% fewer dollars per accepted; planted 0.1 in quality) | 30 | 120 | 18% | 115.0 | 115.64 |
| dollars per accepted result | 8 | 0.197 in the share accepted (28% fewer dollars per accepted; planted 0.1 in quality) | 30 | 240 | 40% | 224.9 | 223.11 |

`loopmath experiment size` uses the size estimates bundled from the earlier study. The measurements above are for the new engine. The command reports the fewest blocks that found the gain in at least 80% of the earlier experiments
(`--power`), for a goal, a number of candidates and a gain, in text or `--json`; with `--experiment ID` it reads the
goal, the candidates and the budget of an experiment in the log. Between rows it reads the more candidates and the
smaller gain, so it errs long. Under dollars per accepted result `--gain` is the rise in the share of runs accepted,
the gain of these rows. An experiment that states its own `sure` gets its line back and no measured rate or size.

Under dollars per accepted result, gains are hard to find: a rise of 0.205 in the share of runs accepted (29% fewer
dollars per accepted result, on average) was found by 30 blocks in 36% of experiments. Each run is pass or fail
there, which says less than a score.

## Is the stated `sure` honest?

Across the 0.5.3 recovery experiments, 416 of 417 adoptions that stated confidence from 0.95 up to 0.99 were correct
(mean stated confidence 0.977). At or above 0.99, all 303 were correct. In the harder experiments that drew both
small gains and losses, the corresponding counts were 43/44 and 14/14. In that same family, 36 of 38 decisions to
keep the base were correct in the lower confidence band.

## The pair test beside it

The comparisons in this section are historical measurements on the earlier engines. The current-engine error and recovery counts are above.

For two candidates, the pair test the earlier releases used (P(better) from the pair model of `compare`, against the
threshold `compare.calibration` gives for the planned blocks, and a rejection at P(better) of 0.05 or less), asked at
the same looks of the same experiments, in the mode of the goal: under the goal of quality its score mode (its gain
mode for pass or fail), under dollars per accepted result its cpar mode, which reads the pass or fail and the dollars
of both runs of each pair (floor 5% fewer dollars per accepted result, threshold 0.9943 at 30 pairs). The experiments
under dollars per accepted result were played again with the pair test's numbers written down, and ran the same as
the first time in 1110 of 1110 (looks, runs and dollars). For each seed the pair test is read from its own
experiment when that carries the pair test's numbers, else from its copy played again, and both adoption counts of a
row are on that one set; an experiment with no reading of P(better), or with no dollars under a goal with cost, is
left out (none of the experiments below was). The rows where all are equal are from the earlier check on joined code; of them only the row of pass or fail moved (the table's 6 to 0, both 1 to 0). The pair test has no cost cap, so
the check of the cap has no row (it would adopt the candidate over the cap in 76 of 100 experiments of two candidates).

| goal (pair test mode) | truth | budget | experiments | adopted, table | adopted, pair test | both |
|---|---|---|---|---|---|---|
| quality (score) | all equal | 8 blocks | 100 | 0 | 0 | 0 |
| quality (score) | all equal | 16 blocks | 100 | 2 | 1 | 1 |
| quality (score) | all equal | 30 blocks | 100 | 5 | 2 | 2 |
| quality (score) | all equal | 64 blocks | 60 | 4 | 0 | 0 |
| dollars per accepted result (cpar) | all equal | 8 blocks | 100 | 1 | 0 | 0 |
| dollars per accepted result (cpar) | all equal | 16 blocks | 100 | 2 | 1 | 1 |
| dollars per accepted result (cpar) | all equal | 30 blocks | 100 | 2 | 1 | 1 |
| dollars per accepted result (cpar) | all equal | 64 blocks | 60 | 1 | 0 | 0 |
| quality (gain) | all equal, pass or fail | 30 blocks | 100 | 0 | 1 | 0 |
| quality (score) | one better by 0.05 | 8 blocks | 100 | 6 | 6 | 3 |
| quality (score) | one better by 0.1 | 8 blocks | 100 | 19 | 15 | 13 |
| quality (score) | one better by 0.05 | 16 blocks | 100 | 26 | 14 | 14 |
| quality (score) | one better by 0.1 | 16 blocks | 100 | 66 | 45 | 43 |
| quality (score) | one better by 0.05 | 30 blocks | 100 | 53 | 28 | 27 |
| quality (score) | one better by 0.1 | 30 blocks | 100 | 89 | 77 | 76 |
| quality (score) | gains drawn | 30 blocks | 150 | 19 | 11 | 11 |
| dollars per accepted result (cpar) | one better (planted 0.05) | 8 blocks | 100 | 2 | 2 | 2 |
| dollars per accepted result (cpar) | one better (planted 0.1) | 8 blocks | 100 | 5 | 4 | 4 |
| dollars per accepted result (cpar) | one better (planted 0.05) | 16 blocks | 100 | 12 | 6 | 6 |
| dollars per accepted result (cpar) | one better (planted 0.1) | 16 blocks | 100 | 22 | 15 | 15 |
| dollars per accepted result (cpar) | one better (planted 0.05) | 30 blocks | 100 | 14 | 8 | 8 |
| dollars per accepted result (cpar) | one better (planted 0.1) | 30 blocks | 100 | 36 | 30 | 28 |
| dollars per accepted result (cpar) | gains drawn | 30 blocks | 150 | 8 | 4 | 4 |

The pair test is the more cautious when nothing is better (under the goal of quality 4 wrong adoptions in 460
experiments against 11 for the table; under dollars per accepted result 2 in 360 against 6) and finds less when
something is: under the goal of quality a gain of 0.1 at 30 blocks was found in 77 of 100 experiments against 89, and
a gain of 0.05 in 28 against 53; under dollars per accepted result the planted 0.1 at 30 blocks in 30 against 36, and
the planted 0.05 in 8 against 14. It reads only the differences within each block, and its threshold is set for a
look after every pair (one block), more looks than these experiments make.

## What was not measured

The rates are measured on the truths above and nowhere else. Not measured:

- **Experiments with no base**, where the verdict names the `best`. The table is read for them as for the others.
- **Held back tasks.** With them the verdict is read again on those tasks at the end, one more look.
- **A cost cap** under the goal of quality other than the one check above (candidates a third over it), **budgets in
  dollars**, the **stop by value** (`usd_per_point`).
- **A stated `min_runs`** other than 6. With fewer least runs, experiments of 1 look can decide, and the column of 1
  look is filled from the column of 2.
- **Other scores and judges:** the `outcome` form, several judges, a biased judge, late scores, failed runs, runs with
  unknown dollars, candidates better on some tasks and worse on others.
- **Other spreads:** a run sd other than 0.1, task shifts other than 0.15, other than 24 tasks.
- **Numbers of candidates between the rows** (3, 5 to 7, 9 to 29) read the next row up, and **more than 30** spread
  the row of 30. Both only raise the line, so both err on the side of fewer wrong adoptions.
- **The rate of 0.01** rests on few wrong adoptions in each cell (4 in 400 at most for two candidates, fewer
  elsewhere). Its lines are rough.
- An experiment that states its own `sure` gets that line, and no measured rate.

## Running it again

The fast part runs in the default tests (`tests/errors`): it checks that a line read back from a written experiment
gives what the application gives with that line stated, and the counters, the tuning and the table on experiments
made by hand. The whole study is slow and is run by hand:

```
python tests/errors/errors_study.py record calibrate --out FOLDER --workers 2
python tests/errors/errors_study.py record compare --out FOLDER --workers 2
python tests/errors/errors_study.py record check --out FOLDER --workers 2
python tests/errors/errors_study.py record power --out FOLDER --workers 2
python tests/errors/errors_study.py table --out FOLDER
python tests/errors/errors_study.py size --out FOLDER
```

Each `record` goes on where it stopped. `table` prints the table, the measured cells, the cells of the exact engine
beside them, the counters on the check seeds and the pair test beside the table, as JSON. With two workers the whole
study takes about four hours on one machine. A study recorded now writes the pair test's numbers for both goals it
has a mode for. The earlier study behind the pair-test comparison wrote them for the goal of quality only, so the cells of dollars per
accepted result were played again with them (`record pairs --out FOLDER2`, about 3.5 minutes at two workers) and
read with `table --out FOLDER --pairs FOLDER2`.
