"""What the store's tests share: logs with much in them, and what a store holds as plain values."""

from loopmath import app as application
from loopmath.contracts import answers, builders, fakes, lines, pipeline
from loopmath.contracts import experiment as experiments
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.testing import AT, a_row, a_score, a_truth, an_input, table

TABLE = table()
ALL_FAKE = dict.fromkeys(application.INTERFACES, "fake")


def log_of(built, late=True):
    log = fakes.FakeLog()
    assert built.put(log, late).ok
    return log


def filled(folder, log, cls):
    store = cls(folder)
    store.refresh(log, TABLE)
    return store


def files_of(folder):
    """Every file under a folder, by its path."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def generation(home):
    """The folder of the generation in use."""
    return home / "store" / (home / "store" / "current").read_text().split()[0]


def run_files(home):
    """The documents on disk, by file name."""
    return files_of(generation(home) / "runs")


def held(store):
    """Everything a store holds, as one value."""
    found = [e.id for e in store.experiments()]
    return canonical({
        "as_of": store.as_of, "report": store.report(), "runs": store.runs(None),
        "of": {e: store.runs(e) for e in found},
        "decisions": store.decisions(None), "setup": {e or "": store.setup_lines(e) for e in (None, *found)},
        "experiments": [repr(e) for e in store.experiments()]})


def rich_log():
    """Two experiments and runs of none, with about everything a log can hold."""
    log = fakes.FakeLog()
    truth = a_truth(late=0.3, no_usd=0.2, failed=0.1)
    assert builders.build_log(truth, builders.Plan(blocks=2), 2).put(log).ok
    assert builders.build_log(truth, builders.Plan("exp-2", blocks=1, score="depth", range=(1.0, 5.0), better="lower",
                                                   held_back=("t3",)), 3).put(log).ok
    assert builders.build_study(builders.Study({"a": {"x": 0.4}, "b": {"x": 0.6}}, {"i1": 0.0},
                                               {"j1": builders.Reader(noise=0.05)}), 4).put(log).ok
    kept = experiments.define_line(an_input(id="exp-3", sure=0.8, criteria={"a": 0.1, "b": 0.2, "c": 0.7}), at=AT,
                                   prices=TABLE)
    log.attach(kept[1])
    e = {"schema": "loopmath.log/0.1", "kind": "experiment", "experiment": "exp-3", "at": AT}
    app = application.build({**ALL_FAKE, "log": lambda folders: log})
    answer = pipeline.next_answer(app, "exp-1")
    report = log.append([
        kept[0],
        {**e, "event": "candidate", "id": "e-join", "candidate": {"name": "newer", "parts": {"z": 1, "a": "x"}}},
        {**e, "event": "candidate", "id": "e-join-2", "candidate": {"name": "third", "cost_hint_usd": 0.1}},
        a_row("r-odd", experiment="exp-3", arm="nobody", pair="t1#1", cost={"usd": 0.0000004}),
        a_row("r-tokens", experiment="exp-3", arm="new", pair="t1#1", model="claude-opus-5-5",
              cost={"tokens": {"input": 1000, "output": 10}}),
        a_row("r-outcome", experiment="exp-3", arm="old", pair="t1#1",
              outcome={"score": 0.25, "name": "quality", "judge": "j1"}),
        a_row("r-folder", experiment="exp-3", arm="old", pair="t2#1", harness="harnesses/one"),
        a_score("s-crit", "r-tokens", criterion="a"), a_score("s-late", "r-nobody"),
        a_row("r-plain", task_id="t9", ended_at="2026-11-03T00:00:00+02:00", more={"any": ["thing", None, 1.5]}),
        a_row("tool:exp/7 é", status="failed"), a_row("Case"), a_row("case"), a_row("_" + "x" * 60),
        answers.act_line("keep", answer, by="ana", at=AT, now=app.store.as_of, experiment="exp-1"),
        answers.act_line("overrule", None, by="ana", at=AT, now=app.store.as_of, experiment="exp-2", target="d-none"),
    ])
    assert report.ok, report.to_dict()
    hand = [{**e, "event": "candidate", "id": "e-bad", "candidate": {"name": "newer", "parts": {"z": 2}}},
            a_row("r-plain", task_id="t10"), a_row("r-lost", experiment="exp-none", arm="new"),
            {**e, "experiment": "exp-none", "event": "candidate", "id": "e-lost", "candidate": {"name": "n"}}]
    log.files["hand.jsonl"] = b"".join(map(lines.to_bytes, hand)) + b'{"broken": \n{"torn'
    return log


def document_log():
    """A log with a run line that names a document another program wrote."""
    built = builders.build_log(a_truth(), builders.Plan(blocks=1), 1)
    doc = builders.to_documents(built)[0]
    doc = {k: v for k, v in doc.items()}
    doc["run"] = {**doc["run"], "id": "run_theirs", "ext": {}}
    data = canonical(doc).encode("utf-8")
    log = log_of(built)
    sha = log.attach(data)
    assert sha == sha256(data)
    assert log.append([a_row("run_theirs", experiment="exp-1", arm="new", pair="t1#9", document={"sha256": sha}),
                       a_score("s-theirs", "run_theirs", value=0.9)]).ok
    return log

