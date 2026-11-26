"""`loopmath flow init --from-ocp FILE... --from-rows FILE`: logged runs prefill the flow.

Runs that all declare one configuration give it exactly; plain logged runs (the row converter's `habit`
configuration, no flow) give their steps and models, and the answers give the rest. Every input is read and
checked before an answer is read or a file is written. The runs are synthetic, built here as the OCP round trip
builds them: two rows of one question, the second running synthesize and the critic again in round 2.

The command-facing tests import only what the build before prefill has; the unit tests import
`loopmath.flows.prefill` inside each test."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path


from loopmath.flows import load
from loopmath.harness_runs import ocp as hro
from loopmath.ocp import conformance

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "examples" / "flows" / "lit-brief"
EXAMPLE = FOLDER / "flow.ocp.json"
EXAMPLE_DOC = json.loads(EXAMPLE.read_text(encoding="utf-8"))
BASE_CFG = EXAMPLE_DOC["flow"]["configuration"]  # cfg_9bc4f6e876f9, source usual
ANSWERS = json.loads((FOLDER / "answers.json").read_text(encoding="utf-8"))
INFERRED_ANSWERS = {**ANSWERS, "steps": [{k: s[k] for k in ("id", "reads", "writes")} for s in ANSWERS["steps"]]}
AT = "2026-11-03T11:06:00-08:00"
ORDER = "scout, extract, synthesize, critic, in that order"


def _stage(piece: str, role: str, model: str, effort: str, rnd: int = 1, usd: float = 0.1) -> dict:
    return {"role": role, "piece": piece, "agent": "api", "model": model, "effort": effort, "round": rnd,
            "cost": {"usd": usd}}


BASE = [_stage("scout", "worker", "claude-sonnet-5-5", "default", usd=0.3),
        _stage("extract", "worker", "claude-opus-5-5", "high", usd=1.0),
        _stage("synthesize", "worker", "gpt-6-astra", "high", usd=0.6),
        _stage("critic", "reviewer", "claude-haiku-5-5", "default", usd=0.05)]
AGAIN = BASE + [_stage("synthesize", "worker", "gpt-6-astra", "high", 2, 0.4),
                _stage("critic", "reviewer", "claude-haiku-5-5", "default", 2, 0.05)]


def _row(rid: str, stages: list[dict], task: str = "q07", **more) -> dict:
    return {"schema": "loopmath.harness-runs/0.1", "id": rid, "task_id": task, "arm": "base", "status": "done",
            "workflow": "lit-brief", "stages": stages,
            "outcome": {"name": "quality", "score": 0.78, "scale": "fraction"},
            "started_at": "2026-11-03T11:00:00-08:00", "ended_at": AT, **more}


ROWS = [_row("q07-r1", BASE), _row("q07-r2", AGAIN)]


def _plain(row: dict) -> dict:
    return hro.to_ocp(row, observed_default=AT)


def _stamped(doc: dict, cfg: dict | None = None) -> dict:
    out = copy.deepcopy(doc)
    out["run"]["configuration"] = copy.deepcopy(BASE_CFG if cfg is None else cfg)
    return out


def _flow_row(source: str) -> dict:
    """A row of the example flow converted with it (OCP 0.4, `run.flow`), its configuration's source set."""
    row = _row("q07-f1", BASE, task="q01", flow={"id": "lit-brief", "version": 1, "arm": "base"})
    del row["arm"], row["workflow"]
    doc = hro.to_ocp(row, observed_default=AT, flow=load(EXAMPLE))
    doc["run"]["configuration"]["source"] = source
    return doc


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class _Pipe(io.StringIO):
    def isatty(self) -> bool:
        return False


class _Trap(io.StringIO):
    """A terminal no answer may be read from."""

    def isatty(self) -> bool:
        return True

    def readline(self, *_) -> str:
        raise AssertionError("an answer was read")


def _write(tmp_path: Path, name: str, value) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _ids(docs: list[dict]) -> list[str]:
    return [d["run"]["id"] for d in docs]


# ------------------------------------------------------------------ the fixtures

def test_the_fixtures_validate():
    plain = [_plain(r) for r in ROWS]
    for doc in plain + [_stamped(d) for d in plain] + [_flow_row("habit")]:
        assert [f.code for f in conformance.validate_doc(doc) if f.level == "error"] == []
    assert [d["run"]["configuration"]["source"] for d in plain] == ["habit", "habit"]
    assert [d["run"]["configuration"]["id"] for d in plain] == ["cfg_bc3dc128bdce", "cfg_0d694ee87d78"]
    assert BASE_CFG["id"] == "cfg_9bc4f6e876f9" and BASE_CFG["source"] == "usual"


# ------------------------------------------------------------------ combining inferred runs


def _setting(p, step: str) -> tuple:
    s = next(s for s in p.steps if s["id"] == step)
    return s["model"], s["effort"]


# ------------------------------------------------------------------ option values as the runs give them

OPTIONS = {"temperature": 0.2, "stream": True, "seed": None, "tools": ["a", "b"], "limits": {"n": 1}, "prompt": "v3"}
