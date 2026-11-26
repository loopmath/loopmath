"""The research commands read the root folder the command names, and print one JSON object under --json.

`--home B` with `LOOPMATH_HOME=A`: the corpus and the sweep come from B's config, as they would from A's without the
flag (review round 1). Under --json a command that succeeds prints one object on standard output and nothing else:
`ok`, and the folder or file it wrote. Only the E0 case needs Matplotlib (the `e0` extra); it skips without it, and
the rest run on the base dependencies (review round 2)."""

from __future__ import annotations

import json
import shutil

import pytest

import loopmath_research.fit
import loopmath_research.fit_assembly
import loopmath_research.scoring
from research_cli import main


def _home(root, **research) -> None:
    root.mkdir()
    lines = ["[research]", *(f'{key} = "{value}"' for key, value in research.items())]
    (root / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def two_homes(tmp_path, monkeypatch, corpus_dir):
    """A and B, each with its own corpus and sweep in its config; A's corpus has 12 sessions, B's 13. LOOPMATH_HOME
    is A."""
    for name in ("LOOPMATH_E0_CORPUS", "LOOPMATH_SWEEP_DIR"):
        monkeypatch.delenv(name, raising=False)
    corpora = {}
    for name, extra in (("A", 0), ("B", 1)):
        corpus = tmp_path / f"corpus-{name}"
        shutil.copytree(corpus_dir, corpus, ignore=shutil.ignore_patterns("corpus-*", "home-*", "sweep-*"))
        if extra:
            lines = (corpus / "sessions.jsonl").read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            lines.append(json.dumps({**first, "session_id": "cheap-extra", "source_path": "/fake/cheap-extra.jsonl"}))
            (corpus / "sessions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (tmp_path / f"sweep-{name}").mkdir()
        _home(tmp_path / f"home-{name}", e0_corpus=str(corpus), sweep_dir=str(tmp_path / f"sweep-{name}"))
        corpora[name] = corpus
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path / "home-A"))
    return tmp_path


def test_analyze_e0_reads_the_corpus_of_the_home_it_is_given(two_homes, monkeypatch, capsys):
    pytest.importorskip("matplotlib")  # the E0 command draws its figures with it
    import pandas as pd

    import loopmath_research.e0.cli_e0 as cli_e0

    # The fixture corpus is too small for the walkdown's last steps: it has no attempts of the prespecified DAG pair,
    # whose line the report prints, and no eligible configuration to draw. The counts and the report stay real.
    monkeypatch.setattr(cli_e0, "attempts_per_done_task",
                        lambda df, **kw: (pd.DataFrame(), {"label": "a vs b", "ratio": 1.0}))
    for figure in ("forest_figure", "pareto_figure", "rework_figure", "bootstrap_figure"):
        monkeypatch.setattr(cli_e0, figure, lambda *a, **kw: None)
    out = two_homes / "out"
    code = main(["research", "analyze-e0", "--home", str(two_homes / "home-B"), "--out", str(out), "--min-n", "1",
                 "--boot", "30", "--json"])
    printed = capsys.readouterr().out
    assert code == 0
    got = json.loads(printed)  # one object and nothing else
    assert got["ok"] is True and got["out"] == str(out) and (out / "report.md").is_file()
    assert any(line.startswith("sessions: 13 total") for line in got["lines"]), got["lines"]
    assert main(["research", "analyze-e0", "--out", str(two_homes / "out-A"), "--min-n", "1", "--boot", "30",
                 "--json"]) == 0
    assert any(line.startswith("sessions: 12 total") for line in json.loads(capsys.readouterr().out)["lines"])


@pytest.mark.parametrize("verb", ["fit", "transfer-test"])
def test_fit_and_transfer_test_check_the_sweep_of_the_home_they_are_given(verb, two_homes, monkeypatch, capsys):
    monkeypatch.setattr(loopmath_research.fit, "require_bayes", lambda: None)
    import pandas as pd

    seen = []
    monkeypatch.setattr(loopmath_research.fit_assembly, "assemble_table",
                        lambda sweep_dir, **kw: seen.append(sweep_dir) or pd.DataFrame())
    assert main(["research", verb, "--home", str(two_homes / "home-B")]) == 1
    assert seen == [two_homes / "sweep-B"]
    assert f"no sweep run records in {two_homes / 'sweep-B'}" in capsys.readouterr().err


@pytest.fixture
def a_fit(tmp_path, monkeypatch):
    """A sweep whose table has runs, and a fit that returns at once (nothing samples)."""
    import pandas as pd

    monkeypatch.setattr(loopmath_research.fit, "require_bayes", lambda: None)
    cells = [("gpt-5.6-luna", "low"), ("gpt-5.6-sol", "medium"), ("claude-opus-5", "high")]
    df = pd.DataFrame([{"model": m, "effort": e, "task": "t1", "task_group": "t1"} for m, e in cells])
    monkeypatch.setattr(loopmath_research.fit_assembly, "assemble_table", lambda **kw: df)
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    result = {"n_rows": 3, "sweep_dir": str(sweep), "n_observed": 2, "n_heldout": 1, "mask_spec": "rest"}
    monkeypatch.setattr(loopmath_research.fit, "run_fit", lambda **kw: result)
    monkeypatch.setattr(loopmath_research.fit, "run_transfer_test",
                        lambda result, ci: {"n_heldout": 1, "n_observed": 2})
    monkeypatch.setattr(loopmath_research.scoring, "summarize", lambda scores: ["coverage 1 of 1"])
    return sweep


@pytest.mark.parametrize("verb, extra", [("fit", ["--out", "FIT"]), ("fit", []), ("transfer-test", [])])
def test_fit_and_transfer_test_print_one_object_under_json(verb, extra, a_fit, tmp_path, capsys):
    extra = [str(tmp_path / "fit.nc") if word == "FIT" else word for word in extra]
    assert main(["research", verb, "--sweep-dir", str(a_fit), *extra, "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["ok"] is True and got["lines"]
    if extra:
        assert got["out"] == extra[-1]
