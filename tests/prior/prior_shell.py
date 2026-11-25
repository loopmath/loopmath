"""Commands run in this process, and made up runs to share."""

import dataclasses
import datetime as dt
import json

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.belief import rules
from loopmath.contracts import builders, fakes, testing
from loopmath.prior import Priors
from loopmath.share import export

HOUR = dt.timedelta(hours=1)
FIRST = dt.datetime(2026, 9, 1, 12, 0, tzinfo=dt.timezone.utc)


class Pooling(fakes.FakeDesigner):
    """One key for all names with the same parts, as candidates are told apart by their parts."""

    def design(self, experiment, observed):
        found = super().design(experiment, observed)
        parts = [found.parts.get(n) or n for n in found.keys]  # a name with no parts is alone
        return dataclasses.replace(found, keys={n: next(m for m, q in zip(found.keys, parts) if q == p)
                                                for n, p in zip(found.keys, parts)})


class Shell:
    """Runs commands and reads what they print. `use` is as `app.build` reads it; what it does not name is fake."""

    def __init__(self, capsys, folder, home="home", **use):
        self.app = build({**dict.fromkeys(INTERFACES, "fake"), "prior_source": Priors, **use}, home=folder / home)
        self.capsys, self.folder, self.count, self.err = capsys, folder, 0, ""
        self.app.home.mkdir(exist_ok=True)

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))

    def file(self, *rows, name=None):
        """A file of JSON lines. A row that is a text is a line as it is."""
        self.count += 1
        path = self.folder / (name or f"f{self.count}")
        path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
        return path

    def define(self, **more):
        """Define a small experiment: `exp-1`, with the candidates `old`, its base, and `new`."""
        return self.json("experiment", "define", "--file", self.file(testing.an_input(**more)))

    def state(self, about="quality", candidate="new", value=0.6, sd=0.1, *more, code=0):
        return self.json("prior", "state", "--about", about, "--candidate", candidate, f"--value={value}", f"--sd={sd}",
                         *more, code=code)

    @property
    def found(self):
        """The experiment as the store has it after a refresh."""
        from loopmath.contracts import pipeline

        pipeline.refresh(self.app)
        return self.app.store.experiment("exp-1")

    @property
    def statements(self):
        return self.app.prior_source.statements(self.found)

    @property
    def lines(self):
        """The lines of the log that are about priors."""
        return [x for x in self.app.log.read(("experiment",)) if x["event"].startswith("prior")]


def documents(seed=0, **more):
    """The documents of the made up runs of an experiment."""
    app = build(dict.fromkeys(INTERFACES, "fake"))
    testing.play(app, testing.a_truth(), builders.Plan(**more), seed)
    return list(app.store.runs(None))


def a_share(docs, salt=b"a" * 32, hours=0):
    """What an organization would share of some runs, so many hours after the first time."""
    held, left = export.build_share(docs, salt=salt, org=None, evidence_fn=rules.evidence, since=None,
                                    now=FIRST + hours * HOUR)
    assert not left
    return held
