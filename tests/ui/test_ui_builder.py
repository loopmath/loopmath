"""`ui builder`: the builder of today on the live belief of what the log holds. It loads no fit, keys the question by
the state of the log, takes the recorded configurations from the store's documents, and serves on 127.0.0.1 only. No
test opens a browser: the server runs on a thread, or `serve_forever` is stopped at once."""

import copy
import http.client
import json

import pytest

from loopmath.builder import server
from loopmath.builder.context import build_session, context_payload
from loopmath.contracts.project import LOG_KEY
from loopmath.recommend.storeread import config_from_any
from loopmath.ui import live
from loopmath.ui.live import recorded_in

from tests.ui._ui_helpers import options

TASK = ("--type", "research", "--repo", "unknown")


def get(srv, path):
    host, port = srv.server_address[:2]
    connection = http.client.HTTPConnection(host, port, timeout=30)
    connection.request("GET", path)
    reply = connection.getresponse()
    return reply.status, reply.read()


def post(srv, path, body):
    host, port = srv.server_address[:2]
    connection = http.client.HTTPConnection(host, port, timeout=30)
    connection.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = connection.getresponse()
    return reply.status, json.loads(reply.read())


def test_the_session_is_of_the_live_belief_and_loads_no_fit(full):
    app = full.app
    given = live(app)
    assert given.belief is not None and given.home == app.home
    documents = app.store.runs(None)
    assert given.own_runs == sum((d["run"]["ext"][LOG_KEY].get("status") or "done") != "failed" for d in documents)
    assert given.fit["id"].startswith("live, log ") and given.fit["as_of"] == dict(app.store.as_of)
    assert not (app.home / "fits").exists()
    session, code = build_session(options(), given)
    assert code == 0 and session.belief.live is given.belief and session.rec_id is None
    payload = context_payload(session)
    assert payload["schema"] == "loopmath.builder.context/1" and payload["fit"] == given.fit
    assert payload["own_runs"] == given.own_runs


def test_the_same_state_asks_the_same_question(full):
    from loopmath.contracts import testing

    app = full.app
    first, again = live(app), live(app)
    assert first.key == again.key
    one, _ = build_session(options(), first)
    two, _ = build_session(options(), again)
    assert one.task.id == two.task.id
    assert app.log.append([testing.a_row("later")]).ok
    moved = live(app)
    assert moved.key != first.key and build_session(options(), moved)[0].task.id != one.task.id


def test_the_server_answers_from_the_live_belief_on_127_0_0_1(full):
    given = live(full.app)
    session, _ = build_session(options(), given)
    srv, thread = server.start(session, 0)
    try:
        assert srv.server_address[0] == "127.0.0.1"
        status, body = get(srv, "/api/context")
        context = json.loads(body)
        assert status == 200 and context["fit"]["id"] == given.fit["id"]
        recorded = full.app.store.runs(None)[-1]["run"]["configuration"]["id"]
        assert (context["reference"]["from"], context["reference"]["config"]["id"]) == ("recorded", recorded)
        status, page = get(srv, "/")
        assert status == 200 and b"/api/predict" in page
        first = context["candidates"][0]
        status, answer = post(srv, "/api/predict", {"config": first["config"]})
        assert status == 200 and answer["ok"], answer
        assert {k: answer["numbers"][k] for k in first["numbers"]} == first["numbers"]  # as recommend gives them
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=10)


def a_document(configuration, task_type, repo, status=None):
    log = {"run": "r", "lines": ["r"], "at": None, **({"status": status} if status else {})}
    return {"run": {"task": {"id": "t", "type": task_type, "repo": repo}, "configuration": configuration,
                    "ext": {LOG_KEY: log}}}


def test_the_recorded_configurations_are_those_of_the_documents(full):
    one = full.app.store.runs(None)[-1]["run"]["configuration"]
    other = copy.deepcopy(one)
    piece = next(iter(other["settings"]))
    other["settings"][piece]["model"] = {"raw": "another", "id": "another"}
    a, b = config_from_any(one), config_from_any(other)
    assert a.id != b.id
    documents = [a_document(one, "research", "acme/api"), a_document(other, "research", "acme/api"),
                 a_document(other, "research", "acme/api"), a_document(one, "research", "acme/web"),
                 a_document(None, "research", "acme/api"), a_document(one, "feature", "acme/api")]
    recorded = recorded_in(documents)
    assert [c.id for c in recorded("research", "acme/api")] == [b.id, a.id]  # most runs on the repo first
    assert [c.id for c in recorded("research", "acme/other")] == [a.id, b.id]  # by type: a tie goes to the latest
    assert [c.id for c in recorded("feature", "acme/web")] == [a.id]
    assert recorded("docs", "acme/api") == []


def test_ui_builder_prints_its_address(full, monkeypatch):
    def stop(self):
        raise KeyboardInterrupt

    opened = []
    monkeypatch.setattr(server.BuilderServer, "serve_forever", stop)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    said = full.json("ui", "builder", *TASK, "--no-open")
    assert said["schema"] == server.SCHEMA and said["url"].startswith("http://127.0.0.1:")
    assert "stopped" in full.err
    text = full("ui", "builder", *TASK, "--no-open")
    assert text.startswith("loopmath builder: http://127.0.0.1:") and "stopped" in text
    assert opened == []


def test_ui_builder_needs_a_task(full):
    full("ui", "builder", "--no-open", code=1)
    assert "--type" in full.err or "--task-file" in full.err


def test_ui_builder_takes_no_fit(full):
    full("ui", "builder", *TASK, "--no-open", "--fit", "fit_x", code=2)
    assert "--fit" in full.err


@pytest.mark.parametrize("port", ("-1", "70000"))
def test_ui_builder_refuses_a_port_out_of_range(full, port):
    full("ui", "builder", *TASK, "--no-open", "--port", port, code=1)
    assert "--port" in full.err
