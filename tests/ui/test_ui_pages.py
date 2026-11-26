"""The page commands of `loopmath ui`, as text and as JSON: each writes one page that holds its data, and that data is
what the store or the answer of `describe` holds, never a number of the page's own."""

import datetime as real_dt
import json
import tempfile
from pathlib import Path

import pytest

from loopmath import cmd
from loopmath.contracts import pipeline, testing, warnings
from loopmath.contracts.builders import Plan
from loopmath.contracts.cost import run_usd
from loopmath.contracts.state import readings_of
from loopmath.ui import pages
from loopmath.views.common import extract_data

from tests.ui._ui_helpers import Shell, an_app, fill

PAGES = ("runs", "belief", "experiment", "report")


@pytest.mark.parametrize("page", PAGES)
def test_a_page_is_one_file_that_holds_its_data(full, tmp_path, page):
    path = tmp_path / "out" / f"{page}.html"
    assert full("ui", page, "--out", str(path)) == f"{path}\n"
    html = path.read_text("utf-8")
    assert f'data-page="{page}"' in html and "<script" in html and "http" not in html.split("<style>")[0]
    shown = full.json("ui", page, "--out", str(path))
    assert full.err == f"{path}\n"
    assert (shown["schema"], shown["page"], shown["path"]) == ("loopmath.ui/1", page, str(path))
    assert extract_data(path.read_text("utf-8")) == shown["data"]


@pytest.mark.parametrize("page", ("belief", "report"))
def test_belief_and_report_hold_the_answer_of_describe(full, tmp_path, page):
    for more in ((), ("--experiment", full.experiment)):
        said = full.json("describe", *more)
        assert full.json("ui", page, "--out", str(tmp_path / "p.html"), *more)["data"] == said


def test_the_runs_page_holds_what_the_documents_say(full, tmp_path):
    app = full.app
    data = full.json("ui", "runs", "--out", str(tmp_path / "p.html"))["data"]
    assert data["schema"] == pages.RUNS_SCHEMA and data["experiment"] is None
    documents = app.store.runs(None)
    assert [r["id"] for r in data["runs"]] == [d["run"]["ext"]["dev.loopmath.log"]["run"] for d in documents]
    by_id = {r["id"]: r for r in data["runs"]}
    for entry, document in zip(data["runs"], documents):
        assert (entry["usd"], entry["usd_source"]) == run_usd(document)
        assert [r["value"] for r in entry["readings"]] == [r["value"] for r in readings_of(document)]
        assert all("text" not in r for r in entry["readings"])
    assert (by_id["x-1"]["usd"], by_id["x-1"]["usd_source"], by_id["x-1"]["candidate"]) == (3.0, "paid", "stray")
    assert by_id["x-2"]["status"] == "failed" and by_id["x-2"]["usd"] is None and "failed" in by_id["x-2"]["counts"]
    alone = by_id["alone"]
    assert (alone["experiment"], alone["counts"], alone["eligible"], alone["task"]) == (None, None, None, "t1")
    assert data["warnings"] == app.store.report()


def test_the_runs_of_one_experiment(full, tmp_path):
    data = full.json("ui", "runs", "--experiment", full.experiment, "--out", str(tmp_path / "p.html"))["data"]
    assert data["experiment"] == full.experiment
    assert {r["experiment"] for r in data["runs"]} == {full.experiment}
    assert [r["id"] for r in data["runs"]] == [d["run"]["ext"]["dev.loopmath.log"]["run"]
                                              for d in full.app.store.runs(full.experiment)]
    assert data["warnings"] == warnings.about(full.app.store.report(), full.experiment)


def test_the_experiment_page_holds_the_frame_and_the_answer(full, tmp_path):
    data = full.json("ui", "experiment", "--out", str(tmp_path / "p.html"))["data"]
    assert data["schema"] == pages.EXPERIMENT_SCHEMA
    said = full.json("describe", "--experiment", full.experiment)
    frame = data["experiment"]
    assert data["describe"] == said
    assert frame["id"] == full.experiment and frame["goal_text"] == said["goal"] and "input" not in frame
    assert [c["name"] for c in frame["candidates"]] == ["old", "new", "worse", "free", "unpriced"]
    assert (frame["tasks"], frame["held_back"], frame["budget"]) == (["t1", "t2", "t3"], ["t4"],
                                                                     {"runs": 90, "usd": 400.0})


def test_a_page_with_no_file_named_goes_under_the_root_folder_and_never_over_another(full, monkeypatch):
    class Clock(real_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return real_dt.datetime(2026, 11, 25, 9, 30, 5)

    monkeypatch.setattr("loopmath.cmd.ui.dt.datetime", Clock)
    first, second = full("ui", "runs").strip(), full("ui", "runs").strip()
    folder = Path(full.app.home) / "views"
    assert (first, second) == (str(folder / "runs-20261125-093005.html"), str(folder / "runs-20261125-093005-2.html"))
    assert Path(first).is_file() and Path(second).is_file()


def test_two_pages_that_took_the_same_name_each_keep_a_file_of_their_own(shell, monkeypatch):
    """Two pages written in the same second that both chose the same free name end as two files, each holding its own
    experiment. The second page is written from start to end while the first is between its name and its file."""
    class Clock(real_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return real_dt.datetime(2026, 11, 25, 12, 30, 0)

    monkeypatch.setattr("loopmath.cmd.ui.dt.datetime", Clock)
    for ident in ("first", "second"):
        testing.define(shell.app, testing.a_truth(), Plan(id=ident, blocks=1))
    real, waiting = tempfile.mkstemp, ["second"]

    def mkstemp(*args, **kwargs):  # the first writer's file is about to be made: the second writes its page now
        if waiting:
            assert cmd.main(["ui", "runs", "--experiment", waiting.pop(), "--json"], shell.app) == 0
        return real(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    out, decoder, said, at = shell("ui", "runs", "--experiment", "first", "--json"), json.JSONDecoder(), [], 0
    while out[at:].strip():
        one, at = decoder.raw_decode(out, len(out) - len(out[at:].lstrip()))
        said.append(one)
    paths = {one["data"]["experiment"]: one["path"] for one in said}
    folder = Path(shell.app.home) / "views"
    assert sorted(paths) == ["first", "second"] and paths["first"] != paths["second"]
    assert sorted(p.name for p in folder.iterdir()) == ["runs-20261125-123000-2.html", "runs-20261125-123000.html"]
    for ident, path in paths.items():
        assert extract_data(Path(path).read_text("utf-8"))["experiment"] == ident


def test_with_no_root_folder_the_file_must_be_named(capsys, tmp_path):
    shell = Shell(an_app(tmp_path, home=False), capsys)
    fill(shell.app)
    shell("ui", "belief", code=1)
    assert "--out" in shell.err
    assert json.loads(shell("ui", "belief", "--json", code=1))["schema"] == "loopmath.error/1"


def test_an_experiment_that_is_not_there(full, tmp_path):
    for page in PAGES:
        full("ui", page, "--experiment", "nope", "--out", str(tmp_path / "p.html"), code=2)
        assert "nope" in full.err
    assert not (tmp_path / "p.html").exists()


def test_the_experiment_page_needs_an_experiment(shell, tmp_path):
    shell("ui", "experiment", "--out", str(tmp_path / "p.html"), code=1)
    assert "--experiment" in shell.err


def test_an_empty_log_still_has_pages(shell, tmp_path):
    for page in ("runs", "belief", "report"):
        data = shell.json("ui", page, "--out", str(tmp_path / f"{page}.html"))["data"]
        assert data.get("runs", []) == [] or data["schema"] == "loopmath.describe/1"


def test_the_group_lists_its_commands(shell):
    shell("ui", code=1)
    assert all(name in shell.err for name in ("runs", "belief", "experiment", "builder", "report"))
    assert "--out" in shell("ui", "runs", "--help")


class Moving:
    """A store whose state moves `moves` times while it is read, then holds still."""

    def __init__(self, moves):
        self.moves, self.reads = moves, 0

    @property
    def as_of(self):
        self.reads += 1
        step = min(self.reads // 2, self.moves)
        return {"log": f"stamp-{step}", "prices": "p", "software": "s", "files": []}

    def refresh(self, log, prices):
        return self.as_of

    def runs(self, experiment):
        return []

    def report(self):
        return []


class AnApp:
    def __init__(self, store):
        self.store, self.log, self.prices = store, None, None


def test_a_log_that_moves_while_the_page_is_read_is_read_again(monkeypatch):
    monkeypatch.setattr(pipeline, "refresh", lambda app: None)
    assert pages.runs(AnApp(Moving(1)))["runs"] == []
    with pytest.raises(pipeline.Moved):
        pages.runs(AnApp(Moving(10 ** 6)))
