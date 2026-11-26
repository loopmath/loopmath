"""What the tests of `loopmath ui` share: an application on the fakes with the describer real, a log with everything a
page can show, a shell that runs a command in this process, and the script that draws a page in Node."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, pipeline, testing
from loopmath.contracts.builders import Plan
from loopmath.describe import FullDescriber

ASSETS = Path(__file__).resolve().parents[2] / "src" / "loopmath" / "views" / "assets"
PROBE = Path(__file__).resolve().parents[1] / "views" / "view_probe.mjs"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


class Shell:
    """Runs `loopmath` in this process and reads what it prints."""

    def __init__(self, app, capsys):
        self.app, self.capsys = app, capsys

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main(list(argv), self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv):
        return json.loads(self(*argv, "--json"))


def an_app(tmp_path, home=True):
    return build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber},
                 home=tmp_path / "home" if home else None)


def fill(app):
    """A log with everything in it that the pages can show: five listed candidates, one not priced, runs of candidates
    the experiment does not list, a failed run, a run of no experiment, a score that waits, and a decision."""
    truth = testing.a_truth(criteria={"tone": 0.05, "facts": -0.05}, no_usd=0.3, failed=0.1,
                            tasks={"t1": -0.1, "t2": 0.0, "t3": 0.1, "t4": 0.05})
    for name, quality, cost, parts in (("worse", 0.45, 1.0, {"prompt": "v3"}), ("free", 0.5, 0.0, {"tool": "on"}),
                                       ("unpriced", 0.55, None, {"tool": "off"})):
        truth = builders.with_arm(truth, name, quality=quality, usd=cost, parts=parts)
    plan = Plan(blocks=2, held_back=("t4",), budget={"runs": 90, "usd": 400.0})
    log = app.log
    assert builders.build_log(truth, plan, 1).put(log).ok
    assert log.append([testing.a_row("x-1", experiment="exp-1", arm="stray", cost={"usd": 3.0}),
                       testing.a_score("x-s", "x-1"), testing.a_row("x-2", experiment="exp-1", arm="ghost",
                                                                    status="failed"),
                       testing.a_row("alone"), testing.a_score("waits", "no-run")]).ok
    answer = pipeline.next_answer(app, plan.id)
    assert log.append([answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])]).ok
    return plan.id


def options(**more):
    """The options of `ui builder` for a task of type research in repo unknown, which the log's runs have."""
    given = dict(task_file=None, task_type="research", repo="unknown", subtype=None, title=None, feature=[],
                 horizon=None, base_commit=None, rule=None, target=None, goal=None, usual=None, workflow=[],
                 models=None, start=None, port=0, no_open=True, json=False, home=None)
    return argparse.Namespace(**{**given, **more})


# The stand in for the document: the data block, the element the page draws into, and nothing else. `autoSort` finds
# no table to sort in it and no MutationObserver, so it stops there.
DRAW_JS = r"""
const fs = require('fs'), vm = require('vm');
const [common, ui, source] = process.argv.slice(2);
const given = JSON.parse(fs.readFileSync(source, 'utf8'));
const main = { dataset: { page: given.page }, innerHTML: '' };
const block = { textContent: JSON.stringify(given.data) };
const document = { getElementById: id => id === 'ui' ? main : id === 'data' ? block : null,
                   querySelectorAll: () => [] };
const context = vm.createContext({ document, console, Intl, Date, JSON, Math, Number, String, Object, Array, Set,
                                   DataView, ArrayBuffer, BigInt, RegExp });
vm.runInContext(fs.readFileSync(common, 'utf8') + '\n;\n' + fs.readFileSync(ui, 'utf8') + '\n;this.LM = LM;', context);
process.stdout.write(JSON.stringify({ html: main.innerHTML }));
"""
