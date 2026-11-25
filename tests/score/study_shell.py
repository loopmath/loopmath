"""What the tests of the judge studies share: commands run in this process, studies to import, and a quick fit."""

import json
from pathlib import Path

import numpy as np

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import pipeline
from loopmath.eval import contracts as C
from loopmath.eval import fitfile as F
from loopmath.eval import simulate, specs, testing
from loopmath.score import study

SMALL = Path(__file__).parents[1] / "eval" / "data" / "study-small"
KEYS = {"runs": "run", "scores": "id", "pairs": "id", "items": "id"}


class Shell:
    """Runs `loopmath score` in this process and reads what it prints."""

    def __init__(self, home, capsys, app=None):
        self.home, self.capsys, self.err = Path(home), capsys, ""
        self.app = app or build(home=home)

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main(["score", *map(str, argv)], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        self.err = out.err
        assert got == code, (argv, got, out.out, out.err)
        return out.out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))

    def tables(self, name):
        pipeline.refresh(self.app)
        return study.tables(self.app.store, self.app.log, name)

    def stamp(self):
        return self.app.log.stamp()


def simulated(name, folder, inputs=6, seed=1):
    """A study folder of the catalog of `score simulate`, on few inputs."""
    simulate.write(simulate.generate(specs.get(name, inputs=inputs), seed=seed), folder)
    return Path(folder)


def same_tables(one, other):
    """Whether two studies hold the same rows, in whatever order, and the same documents."""
    for table, key in KEYS.items():
        assert {r[key]: r for r in getattr(one, table)} == {r[key]: r for r in getattr(other, table)}, table
        assert len(getattr(one, table)) == len(getattr(other, table)), table
    assert (one.rubric, one.judges, one.value) == (other.rubric, other.judges, other.value)
    return True


def rows_of(folder, file):
    return [json.loads(line) for line in (Path(folder) / file).read_text().splitlines()]


def change_rows(folder, file, change):
    """Write a table of a study folder again, each of its rows as `change` gives it."""
    path = Path(folder) / file
    path.write_text("".join(json.dumps(row) + "\n" for row in change(rows_of(folder, file))))


def quick_fit(shell, name, truth=None, **more):
    """Write the fit of a study that the log holds without fitting: its draws are near planted numbers."""
    found = shell.tables(name)
    with study.work(shell.app.home, name, found) as folder:
        files = {"runs": folder / C.RUNS_FILE, "scores": folder / C.SCORES_FILE, "rubric": folder / study.RUBRIC,
                 "judges": folder / study.JUDGES, "pairs": folder / C.PAIRS_FILE, "items": folder / C.ITEMS_FILE}
        return testing.build_fit(folder / study.FIT, rubric=found.rubric, judges=found.judges, runs=found.runs,
                                 truth=truth, inputs=C.input_digests(files), **more)


def truth_of(folder):
    """What `quick_fit` plants for a simulated study."""
    truth = simulate.read_truth(Path(folder) / simulate.TRUTH_FILE)
    out = {}
    for name in F.DRAW_SHAPES:
        if name != "cuts" and truth.get(name) is not None:
            value = np.asarray(truth[name], dtype=float)
            out[name] = np.nan_to_num(value, nan=0.0) if name in ("bias", "tau", "sigma") else value
    return out
