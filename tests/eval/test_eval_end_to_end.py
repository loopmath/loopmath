"""`loopmath eval` end to end: the walk of the guide on every catalog spec.

The walk, with `eval simulate` in place of the user's own runs and judges:

    eval simulate SPEC --out study/
    eval rubric check rubric.json --judges judges.json [--value value.json] [--items items.jsonl]
    eval scores check study/ --rubric rubric.json --judges judges.json
    eval fit study/ ...                      then  eval judges study/fit.json
    eval labels next ... --mode pilot --form labels-001.csv
    (a reviewer fills the form)              then  eval scores import --csv ... --labels ...
    eval fit study/ ...                      again, with the reviewer's new readings
    eval value, eval steps, eval labels next --mode active

Two versions:

- The default one runs every stage of the walk but the sampler, on every catalog spec, in a few
  seconds. Where the walk fits, it writes the fit file from the simulated truth with
  `testing.build_fit`, so each later stage reads a fit of that spec's own design. A separate test
  runs `eval fit --check-only` (the identification report, no sampling) on every spec.
- The full one, marked `slow`, runs the walk with `eval fit` itself, twice per spec. It runs only
  with LOOPMATH_EVAL_SLOW=1. LOOPMATH_EVAL_RECOVERY_DRAWS and LOOPMATH_EVAL_RECOVERY_INPUTS make it
  smaller; LOOPMATH_EVAL_RECOVERY_REPORT names a folder for its numbers. A reduced run reads a fit
  that did not converge with `--allow-unconverged` and says so in its numbers; a run at the
  command's own draws does not, as in the guide.

A test that needs `eval fit` skips with "not built" while that command is a stub, and with the
install line when the optional modelling extra is missing. Every study here is simulated.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from loopmath.eval import contracts as C
from loopmath.eval import fitfile as F
from loopmath.eval import quality as Q
from loopmath.eval import simulate, specs, testing

SMALL = Path(__file__).parent / "data" / "study-small"
REPO = Path(__file__).parents[2]
slow = pytest.mark.slow
STUDY_FILES = {"runs": C.RUNS_FILE, "scores": "scores.jsonl", "pairs": "pairs.jsonl", "items": "items.jsonl",
               "rubric": "rubric.json", "judges": "judges.json"}
FORM_COLUMNS = ["assignment", "run", "step", "component", "judge", "item", "of", "value", "observed_at"]


def env_int(name: str) -> int | None:
    """A whole number from the environment, or None when it is not set."""
    return int(os.environ[name]) if os.environ.get(name) else None


DRAWS = env_int("LOOPMATH_EVAL_RECOVERY_DRAWS")      # draws per chain of a slow fit (default: the command's own)
INPUTS = env_int("LOOPMATH_EVAL_RECOVERY_INPUTS")    # inputs per slow study (default: the catalog's own)


# ---------------------------------------------------------------------------------------------------
# A simulated study and its reviewer


def value_file(folder: Path) -> Path:
    """The study's value file. A spec without one gets equal weights on the final criteria that have scores."""
    path = folder / "value.json"
    if path.exists():
        return path
    rubric = C.read_document(folder / "rubric.json", C.SCHEMA_RUBRIC)
    relative = set(json.loads((folder / simulate.TRUTH_FILE).read_text(encoding="utf-8")).get("relative") or ())
    weights = {dim["component"]: 1.0 for dim in C.dimensions(rubric)
               if dim["step"] == "final" and dim["role"] == "criterion" and dim["id"] not in relative}
    assert weights, "the spec has no scored criterion on the final step"
    path = folder.parent / f"{folder.name}.value.json"
    path.write_text(json.dumps({"schema": C.SCHEMA_VALUE, "weights": weights, "gates": [],
                                "objective": {"kind": "best_value"}}), encoding="utf-8")
    return path


def reviewer_value(dim: dict, m: float, rng: np.random.Generator, item: bool) -> object:
    """What a reviewer writes for a target whose reported quality on this dimension is `m`."""
    kind, lower = dim["scale"]["kind"], dim.get("better", "higher") == "lower"
    if kind == "binary":
        verdict = int(m >= 0.5)
        return 1 - verdict if lower else verdict
    if kind == "items":
        passed = int(rng.random() < m)
        assert item, "an items row of a form names its item"
        return 1 - passed if lower else passed
    own = float(Q.own_scale(min(1.0, max(0.0, m)), dim))
    if kind == "levels":
        names = dim["scale"]["levels"]
        return names[min(len(names) - 1, max(0, int(round(own)) - 1))]
    return round(own, 3)


def fill_form(form: Path, folder: Path, seed: int = 0, noise: float = 0.0) -> list[dict]:
    """Fill a blank readings form as a reviewer who sees the true reported quality of each output.

    `noise` is the sd of the reviewer's own error on a `linear` or `fraction` reading, on the 0 to 1
    scale. The filled rows are written back to `form` and returned."""
    truth = json.loads((folder / simulate.TRUTH_FILE).read_text(encoding="utf-8"))
    rubric = C.read_document(folder / "rubric.json", C.SCHEMA_RUBRIC)
    dims = C.dimensions(rubric)
    place = {dim["id"]: d for d, dim in enumerate(dims)}
    runs = {run: r for r, run in enumerate(truth["index"]["runs"])}
    reported = truth["reported"]["runs"]
    rng = np.random.default_rng(seed)
    with form.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == FORM_COLUMNS, reader.fieldnames
        rows = list(reader)
    for row in rows:
        assert row["value"] == "", "the form comes blank"
        d = place[C.dimension_id(row["step"], row["component"])]
        m = float(reported[runs[row["run"]]][d])
        if noise and dims[d]["scale"]["kind"] in Q.UNIT_KINDS and dims[d]["scale"]["kind"] != "levels":
            m = m + noise * float(rng.standard_normal())
        row["value"] = reviewer_value(dims[d], m, rng, bool(row["item"]))
    with form.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FORM_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ---------------------------------------------------------------------------------------------------
# The two ways to get a fit file


def fit_from_truth(folder: Path, seed: int = 0) -> dict:
    """Write `fit.json` from the simulated truth, with no sampling: every draw is the truth plus a little noise.

    A parameter the design gives no reading for is null in the truth; `build_fit` needs a number there,
    so 0 stands in. The stages only have to run on this fit, not to report anything true from it."""
    truth = simulate.read_truth(folder / simulate.TRUTH_FILE)
    arrays = {}
    for name in F.DRAW_SHAPES:
        if name == "cuts" or truth.get(name) is None:
            continue
        value = np.asarray(truth[name], dtype=float)
        arrays[name] = np.nan_to_num(value, nan=0.0) if name in ("bias", "tau", "sigma") else value
    files = {role: folder / file for role, file in STUDY_FILES.items() if (folder / file).exists()}
    built = testing.build_fit(folder / "fit.json", rubric=C.read_document(folder / "rubric.json", C.SCHEMA_RUBRIC),
                              judges=C.read_document(folder / "judges.json", C.SCHEMA_JUDGES),
                              runs=C.read_study(folder).runs, truth=arrays, seed=seed,
                              relative=truth.get("relative") or (), inputs=C.input_digests(files))
    return {"converged": True, "seconds": 0.0, "flags": [], "fit": built.fit}


# ---------------------------------------------------------------------------------------------------
# The walk


def write_report(name: str, payload: dict) -> None:
    """Keep a slow test's numbers in the folder LOOPMATH_EVAL_RECOVERY_REPORT names, when it is set."""
    folder = os.environ.get("LOOPMATH_EVAL_RECOVERY_REPORT")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------
# The tests


def written_commands(text: str) -> list[str]:
    """Every `loopmath eval ...` line of the code blocks of a document."""
    found, inside = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            inside = not inside
        elif inside and line.lstrip("$ ").startswith("loopmath eval "):
            found.append(line.lstrip("$ ").strip())
    return found


def test_the_catalog_is_the_one_the_walk_covers():
    """Every spec the release names is in the catalog, so the parametrised tests below reach it."""
    named = {"one-component", "halo", "own-family", "reference-family", "gated", "cheap-vs-strong-judge",
             "levels-5", "levels-3", "binary-checks", "case-items", "pairs", "overall-vs-criteria",
             "panel-vs-per-component", "steps-swap", "mixed-rubric"}
    assert named <= set(specs.names())
