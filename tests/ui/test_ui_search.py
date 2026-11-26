"""The builder's search on the live belief. A live belief may have a `state`, the fit that it reads
(`contracts.interfaces.LiveBelief`). Where it does, `builder.context.WithDraws` gives the carried search the members of
that state the search reads, taken as `route` takes them, `getattr(live, "state", live)`, and the builder's
configurations and numbers are those of the carried search on the same state. The fake belief has no state: no search
and no error."""

import functools
import inspect
import json
import re

import pytest

from loopmath.app import build
from loopmath.builder.context import SEARCH_READS, WithDraws, build_session, context_payload
from loopmath.builder.predict import predict
from loopmath.contracts import builders, testing
from loopmath.contracts.builders import Plan
from loopmath.recommend import engine, search
from loopmath.ui import live

from tests.ui._ui_helpers import options

SEARCHED = ("front", "thompson", "polish")  # the origins of a configuration that the search found


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The two block fixture with seed 1 on the real application, the builder's session on its live belief, and what
    the session asked the carried `recommend` with."""
    app = build({}, home=tmp_path_factory.mktemp("search") / "home")
    assert builders.build_log(testing.a_truth(), Plan(blocks=2, budget={"runs": 40, "usd": 100.0}), 1).put(app.log).ok
    given = live(app)
    carried, asked = engine.recommend, []

    @functools.wraps(carried)  # the builder reads the signature (`offered_kw`), so it must stay that of `recommend`
    def told(*args, **kwargs):
        asked.append((args, kwargs))
        return carried(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "recommend", told)
        session, code = build_session(options(), given)
    assert code == 0 and len(asked) == 1
    return given, session, asked[0]


def timeless(payload):
    """A `recommend` payload without the seconds its search took."""
    found = payload.get("search")
    return {**payload, "search": None if found is None else {k: v for k, v in found.items() if k != "seconds"}}


def page(session):
    """The builder's context with the id of the task as shown, which `recommend` makes up anew for each session, put
    in one word wherever it is."""
    return json.loads(json.dumps(context_payload(session)).replace(session.rec.task.id, "shown-task"))


def test_the_recorded_session_is_the_builders_own(real):
    """Recording the call to `recommend` changes nothing the builder asks: it still passes the offered models, and its
    page is that of a session built with nothing recorded."""
    given, session, (_, kwargs) = real
    assert session.offered and kwargs.get("offered") == session.offered
    plain, code = build_session(options(), given)
    assert code == 0 and session.rec.retired == plain.rec.retired
    assert page(session) == page(plain)


def test_the_builder_searches_the_state_behind_the_live_belief(real):
    given, session, _ = real
    assert type(session.belief) is WithDraws and session.belief.live is given.belief
    assert getattr(given.belief, "state", None) is not None and search.searchable(session.belief)
    assert session.rec.search is not None and session.rec.search["rescored"] > 0
    found = [c for c in session.rec.candidates if c.origin in SEARCHED]
    assert found, [c.origin for c in session.rec.candidates]
    shown = {c["config"]["id"] for c in context_payload(session)["candidates"]}
    assert shown & {c.config.id for c in found}  # the page offers configurations the search found


def test_its_configurations_and_numbers_are_those_of_the_carried_search_on_the_same_state(real):
    """The carried `recommend`, given the state itself in place of the session's belief, with everything else the
    session gave it, finds the same configurations with the same numbers."""
    given, session, (args, kwargs) = real
    assert args[0] is session.belief
    state = given.belief.state
    carried = engine.recommend(state, *args[1:], **kwargs)
    carried.task = session.rec.task  # as `build_session` sets it, to the task as shown
    assert search.searchable(state) and carried.search is not None
    ours = [(c.config.id, c.origin) for c in session.rec.candidates]
    assert ours == [(c.config.id, c.origin) for c in carried.candidates]
    assert [session.rec.candidate_dict(c) for c in session.rec.candidates] == [
        carried.candidate_dict(c) for c in carried.candidates]
    assert timeless(session.rec.payload()) == timeless(carried.payload())


def test_an_edited_configuration_the_search_found_has_its_numbers_on_the_page(real):
    """A configuration the search found, posted back as the page sends it, is predicted on the live belief with the
    numbers the page shows for it."""
    _, session, _ = real
    payload = context_payload(session)
    origin = {c.config.id: c.origin for c in session.rec.candidates}
    first = next(c for c in payload["candidates"] if origin.get(c["config"]["id"]) in SEARCHED)
    edited = predict(session, {"config": first["config"]})
    assert edited["ok"], edited
    assert {k: edited["numbers"][k] for k in first["numbers"]} == first["numbers"]


def test_with_the_fake_belief_there_is_no_search_and_no_error(full):
    given = live(full.app)
    assert getattr(given.belief, "state", None) is None
    session, code = build_session(options(), given)
    assert code == 0 and not search.searchable(session.belief)
    assert session.rec.search is None
    assert all(c.origin not in SEARCHED for c in session.rec.candidates)
    payload = context_payload(session)
    assert payload["candidates"] and all("search" not in c for c in payload["candidates"])
    for name in SEARCH_READS:
        assert not hasattr(session.belief, name), name


def test_only_what_the_search_reads_is_taken_from_the_state(real):
    """`SEARCH_READS` holds every member of a fitted state that `recommend.search` reads, and nothing else of the state
    shows through the session's belief: the catalog and the known models still come from the contract's reads."""
    source = inspect.getsource(search)
    read = set(re.findall(r"\bfs\.([A-Za-z_]\w*)", source)) | set(re.findall(r"attr\(fs, \"(\w+)\"", source))
    assert read and read <= SEARCH_READS, sorted(read - SEARCH_READS)
    given, session, _ = real
    state = given.belief.state
    for name in sorted(SEARCH_READS):
        assert getattr(session.belief, name) == getattr(state, name), name
    for name in ("design", "meta", "fit_id", "seed_key", "n_runs", "path"):
        assert hasattr(state, name) and not hasattr(session.belief, name), name
