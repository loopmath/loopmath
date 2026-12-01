"""A loop that a test drives by hand, on the fakes and the thin policy."""

import math
from typing import Any

from loopmath.app import INTERFACES, build
from loopmath.contracts import LOG_SCHEMA, answers, builders, pipeline, testing
from loopmath.contracts import state as st
from loopmath.contracts.canon import canonical
from loopmath.decide import Policy, ThinPolicy


def fake_app(policy=ThinPolicy, home=None, **use):
    """An application with this policy and the fakes of the other stations, also when there are real ones. A test may
    name a station of its own."""
    return build({**dict.fromkeys(INTERFACES, "fake"), "policy": policy, **use}, home=home)


def as_thin(seen):
    """Whether `Policy` must answer as the thin policy does: there are two candidates, no dollars for a point of quality,
    no last runs on held back tasks and no take."""
    return (len(seen.experiment.names) <= 2 and seen.experiment.usd_per_point is None and not seen.state.takes.ever and
            not (seen.experiment.held_back and seen.experiment.held_back_use == "last"))


class Loop:
    """One experiment: ask, make runs, write them. Every answer it sees is checked, and asked for twice unless the test
    plays many loops. Where `Policy` must give the same one, it is asked too."""

    def __init__(self, truth=None, plan=None, seed=0, policy=ThinPolicy, **use):
        self.truth, self.plan, self.seed = truth or testing.a_truth(), plan or builders.Plan(), seed
        self.app, self.policy = fake_app(policy, **use), policy
        self.minute = 1
        testing.define(self.app, self.truth, self.plan)

    def look(self):
        """A look, which leaves the scored runs in the state. A tree where it does not yet is helped out here."""
        seen = pipeline.look(self.app, self.plan.id)
        if getattr(seen.state, "rows", None) is None:
            seen.state.rows = st.run_rows(seen.state, seen.scores, seen.design, seen.experiment)
        return seen

    def ask(self, again=True) -> dict[str, Any]:
        seen = self.look()
        answer = self.policy().next(seen.experiment, seen.engine, seen.state)
        if again:
            assert canonical(answer) == canonical(self.policy().next(seen.experiment, seen.engine, seen.state))
        if again and as_thin(seen):
            other = ThinPolicy if self.policy is Policy else Policy
            assert canonical(answer) == canonical(other().next(seen.experiment, seen.engine, seen.state))
        assert not answers.next_problems(answer), answers.next_problems(answer)
        names = [run["arm"] for run in answer["runs"]]
        left = answer["budget"]
        assert len(names) <= left["runs_left"]
        price = answer["price_usd"]["usd"]
        if price is not None and left["usd_left"] is not None:
            assert price <= left["usd_left"] + 1e-9
        assert (answer["price_usd"]["usd"] is None) == (answer["price_usd"]["why"] is not None)
        capped = seen.experiment.goal.cost_cap_usd is not None
        why = answer["value"]["why"]
        if answer["value"]["usd"] is None or capped:
            assert why
        elif why:
            assert "missing runs" in why and "allows a verdict" in why
        assert answer["value"]["usd"] is None or seen.experiment.usd_per_point is not None
        assert set(answer["rests_on"]["candidates"]) == set(seen.experiment.names)
        assert answer["spent"] == answers.spent_of(seen.state)
        return answer

    def draw(self, run, **more):
        drawn = builders.draw_run(self.truth, self.plan, run, self.seed, self.minute)
        self.minute += 3
        drawn.row.update(more)
        return drawn

    def put(self, *lines):
        report = self.app.log.append(list(lines))
        assert report.ok, report.to_dict()

    def fail(self, run):
        row = self.draw(run).row
        self.put({**{k: v for k, v in row.items() if k != "outcome"}, "status": "failed"})

    def make(self, runs, scores=True):
        """Make runs and write them. Returns their readings, written or not."""
        lines, said = [], []
        for run in runs:
            drawn = self.draw(run)
            lines += drawn.lines if scores else [drawn.row]
            said += drawn.scores + drawn.late
        self.put(*lines)
        return said

    def act(self, did, answer, at="2027-01-01T00:00:00+00:00", **more):
        line = answers.act_line(did, answer, by="ana", at=at, now=self.look().state.as_of,
                                experiment=self.plan.id, **more)
        self.put(line)
        return line

    def play(self):
        """Play to the stop, asking once. Returns the answers."""
        out = [self.ask(again=False)]
        while out[-1]["action"] == "run":
            self.make(out[-1]["runs"])
            out.append(self.ask(again=False))
        return out

    def finish(self):
        """Play to the stop. Returns the number of runs of each batch, and the last answer."""
        sizes = []
        while True:
            answer = self.ask()
            if answer["action"] != "run":
                return sizes, answer
            sizes.append(len(answer["runs"]))
            self.make(answer["runs"])


def keys(runs):
    return [(run["arm"], run["task_id"], run["pair"]) for run in runs]


def blocks(runs):
    """The arms of each block, in the order of the answer."""
    out: dict[str, list[str]] = {}
    for run in runs:
        out.setdefault(run["pair"], []).append(run["arm"])
    return out


def join(one, name, arm):
    """A candidate that joins the experiment of a loop."""
    one.truth = builders.with_arm(one.truth, name, quality=arm.quality, usd=arm.usd, parts=arm.parts)
    hint = {} if arm.cost_hint_usd is None else {"cost_hint_usd": arm.cost_hint_usd}
    one.put({"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": f"x-{name}", "experiment": "exp-1",
             "candidate": {"name": name, "parts": dict(arm.parts), **hint}, "at": "2026-11-02T00:00:00+00:00"})


def at_least(share, n):
    """The fewest of `n` that a rate of `share` allows, two standard errors below it."""
    return math.floor(n * (share - 2 * math.sqrt(share * (1 - share) / n)))
