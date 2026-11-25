"""The main belief for live work."""

from main_world import a_run, add, put

from loopmath.app import build
from loopmath.belief.design import parse_run
from loopmath.belief.state import FitState
from loopmath.contracts.testing import LiveBeliefContract
from loopmath.engines.main_fit import MainLiveBelief, live_belief


def an_app():
    """An application whose live belief is the real one, with an experiment and some runs of two configurations."""
    app = build({"live_belief": live_belief})
    put(app, blocks=2)
    add(app, *(a_run(i, task=f"x{i % 3}", accepted=i % 3 != 0, model=f"made-up-{i % 2}", usd=0.5) for i in range(12)))
    return app


class TestMainLiveBelief(LiveBeliefContract):
    def make(self):
        return an_app().live_belief()

    def question(self):
        runs = {p.config.id: p for d in an_app().store.runs(None) if not (d["run"].get("labels") or {}).get("arm")
                for p in [parse_run(d, origin="user")]}
        return next(iter(runs.values())).task, [p.config for p in runs.values()]


def test_it_is_of_what_the_log_holds_now():
    app = an_app()
    assert app.live_belief().state.meta["runs_by_source"]["user"] == 24
    app.log.append([a_run(20)])
    assert app.live_belief().state.meta["runs_by_source"]["user"] == 25


def test_a_search_gets_the_state_itself():
    belief = an_app().live_belief()
    task, configs = TestMainLiveBelief().question()
    assert isinstance(belief, MainLiveBelief) and isinstance(belief.state, FitState)
    assert isinstance(belief.conditioned(task, configs[0]).state, FitState)
    assert belief.predict(task, configs[0]).to_dict() == belief.state.predict(task, configs[0]).to_dict()


def test_an_empty_log_stands_at_the_priors():
    task, configs = TestMainLiveBelief().question()
    belief = build({"live_belief": live_belief}).live_belief()
    assert 0 < belief.predict(task, configs[0]).p_success.mean < 1
