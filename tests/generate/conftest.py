"""Commands run in this process on an application, with the real station beside the real and fake others."""

import json

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import builders, pipeline, testing


class Shell:
    """Runs commands and reads what they print."""

    def __init__(self, capsys, folder, **use):
        self.app = build(use, home=folder / "home")
        self.capsys, self.folder, self.count = capsys, folder, 0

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

    def file(self, value):
        """A file that holds a JSON value, or a text as it is."""
        self.count += 1
        path = self.folder / f"f{self.count}"
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def define(self, *candidates, **more):
        """Define an experiment with these candidates: each a name and its parts, the first the base."""
        given = builders.experiment_input(testing.a_truth(), builders.Plan(id=more.pop("id", "exp-1")))
        given["candidates"] = [{"name": name, "parts": parts, **({"base": True} if i == 0 else {})}
                               for i, (name, parts) in enumerate(candidates)]
        given.update(more)
        self.json("experiment", "define", "--file", self.file(given))
        return self.experiment(given["id"])

    def experiment(self, ident="exp-1"):
        pipeline.refresh(self.app)
        return self.app.store.experiment(ident)


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(capsys, tmp_path)
