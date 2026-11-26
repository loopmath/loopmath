"""The `loopmath eval` group: every command and option parses, and a command that is not built says so."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path


from loopmath.eval import commands

ROOT = Path(__file__).resolve().parents[2]
FULL = {
    "scores import": ["eval", "scores", "import", "--ocp", "a.ocp.json", "b.ocp.json", "--rows", "rows.jsonl",
                      "--csv", "labels.csv", "--pairs-csv", "pairs.csv", "--items", "items.jsonl", "--labels",
                      "plan.json", "--rubric", "rubric.json", "--pair-component", "overall", "--allow-simulated",
                      "--out", "study", "--json"],
    "scores check": ["eval", "scores", "check", "study", "--rubric", "rubric.json", "--judges", "judges.json",
                     "--require-assignment", "--json"],
    "scores add": ["eval", "scores", "add", "study", "--rubric", "rubric.json", "--run", "r1", "--step", "draft",
                   "--component", "depth", "--judge", "reviewer", "--value", "7", "--of", "9", "--call", "c1",
                   "--observed-at", "2026-01-15T09:30:00-08:00", "--replaces", "s1", "--assignment", "a1", "--id",
                   "s2", "--json"],
    "scores export": ["eval", "scores", "export", "study", "--run", "r1", "--run", "r2", "--json"],
    "simulate": ["eval", "simulate", "halo", "--out", "study", "--seed", "3", "--json"],
    "fit": ["eval", "fit", "study", "--rubric", "rubric.json", "--judges", "judges.json", "--seed", "1",
            "--structure", "factor:2", "--halo", "full", "--cuts", "free", "--terms", "family=off", "--terms",
            "judge_input=auto", "--draws", "500", "--chains", "2", "--keep-draws", "400", "--components", "depth",
            "clarity", "--check-only", "--allow-simulated", "--out", "study/fit.json", "--json"],
    "judges": ["eval", "judges", "study/fit.json", "--target-error", "0.05", "--budget-usd", "0.2",
               "--allow-unconverged", "--study", "study", "--strict", "--json"],
    "rubric check": ["eval", "rubric", "check", "rubric.json", "--judges", "judges.json", "--value", "value.json",
                     "--items", "items.jsonl", "--fit", "study/fit.json", "--allow-unconverged", "--json"],
    "value": ["eval", "value", "study/fit.json", "--value", "value.json", "--reference", "baseline", "--check",
              "design", "--labels", "labels-001.json", "labels-002.json", "--seed", "2", "--allow-unconverged",
              "--study", "study", "--strict", "--json"],
    "steps": ["eval", "steps", "study/fit.json", "--value", "value.json", "--reference", "baseline", "--pool",
              "--runs", "study/runs.jsonl", "--seed", "2", "--allow-unconverged", "--study", "study", "--strict",
              "--json"],
    "labels next": ["eval", "labels", "next", "study/fit.json", "--value", "value.json", "--mode", "active", "--n",
                    "40", "--minutes", "60", "--ask", "auto", "--reviewer", "reviewer", "--overlap", "second",
                    "--components", "depth", "--arms", "baseline", "strong", "--uniform-share", "0.3",
                    "--repeat-share", "0.2", "--seed", "1", "--out", "labels.json", "--form", "labels.csv",
                    "--explain", "a1", "--allow-unconverged", "--study", "study", "--strict", "--json"],
}
MINIMAL = {
    "scores import": ["eval", "scores", "import", "--out", "study"],
    "scores check": ["eval", "scores", "check", "study", "--rubric", "rubric.json"],
    "scores add": ["eval", "scores", "add", "study", "--rubric", "rubric.json", "--judge", "reviewer", "--pair",
                   "r1", "r2", "--verdict", "tie", "--shown-first", "b"],
    "scores export": ["eval", "scores", "export", "study"],
    "simulate": ["eval", "simulate", "--list"],
    "fit": ["eval", "fit", "study", "--rubric", "rubric.json", "--judges", "judges.json"],
    "judges": ["eval", "judges", "fit.json"],
    "rubric check": ["eval", "rubric", "check", "rubric.json"],
    "value": ["eval", "value", "fit.json", "--value", "value.json"],
    "steps": ["eval", "steps", "fit.json", "--value", "value.json"],
    "labels next": ["eval", "labels", "next", "fit.json"],
}
MODULE = {"scores import": "scores", "scores check": "scores", "scores add": "scores", "scores export": "scores",
          "simulate": "simulate", "fit": "fit", "judges": "judges", "rubric check": "rubric", "value": "value",
          "steps": "steps", "labels next": "labels"}


def test_the_group_declares_every_command():
    assert commands.COMMANDS == tuple(FULL) == tuple(MINIMAL) == tuple(MODULE)
    assert set(MODULE.values()) == set(commands.MODULES)


def test_every_module_of_the_layout_exists_with_run():
    for name in ("scores", "simulate", "model", "engine_pymc", "fit", "judges", "rubric", "value", "steps",
                 "designcheck", "labels", "adapters.ocp"):
        assert callable(importlib.import_module(f"loopmath.eval.{name}").run)
    importlib.import_module("loopmath.eval.specs")


def test_not_built_names_the_command_and_exits_3(capsys):
    assert commands.not_built(argparse.Namespace(eval_command="scores check")) == 3
    assert capsys.readouterr().err == "loopmath eval scores check: not built yet\n"
    assert commands.not_built(argparse.Namespace()) == 3
    assert capsys.readouterr().err == "loopmath eval: not built yet\n"


def test_help_does_not_load_numpy_or_any_stage():
    """`score fit --help` (since 0.5 the fit's command; `eval fit` went with the old command line)."""
    code = ("import sys\nfrom loopmath import cmd\n"
            "try:\n    cmd.main(['score', 'fit', '--help'])\nexcept SystemExit:\n    pass\n"
            "bad = [m for m in sys.modules if m.startswith('loopmath.eval.') and "
            "m not in ('loopmath.eval.commands', 'loopmath.eval.contracts')]\n"
            "bad += ['numpy'] if 'numpy' in sys.modules else []\n"
            "print('LOADED', bad)\n")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(ROOT / "src"), "LOOPMATH_NO_UPDATE_CHECK": "1", "NO_COLOR": "1"})
    assert run.stdout.strip().endswith("LOADED []")
