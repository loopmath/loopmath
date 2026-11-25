"""One generation of the store: what a fold of the log made, as files.

`pack` folds and gives the files. `unpack` reads them back. A store that has just folded serves what `unpack` reads from
the bytes `pack` made, as one that starts from the files does, so a warm store and a cold one hold the same.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Iterable

from ..contracts import SOFTWARE
from ..contracts import experiment as experiments
from ..contracts.canon import sha256, short
from ..contracts.fold import Folded, fold
from ..contracts.lines import Attached, Snapshot, line_id, line_order, named_files
from ..ocp import finite
from ..store.run_names import file_stem

LAYOUT = 1  # changes when the files of a generation do
RUNS, STATE = "runs", "state.json"


def name_of(log: str, prices: str) -> str:
    """The name of the generation of a stamp of the log and a digest of the price table. The software and the layout
    are part of it, since another version may make other documents of the same log."""
    return short("gen-", [log, prices, SOFTWARE, LAYOUT], 32)


def file_names(runs: Iterable[str]) -> dict[str, str]:
    """The file name of each run. An id that `run_names` gives no name, and ids whose names differ in case alone, which
    are one file on some disks, get a name that is a hash. No other name starts with `_`."""
    stems = {run: file_stem(run) for run in runs}
    shared = Counter(stem.lower() for stem in stems.values() if stem is not None)
    return {run: f"{stem if stem is not None and shared[stem.lower()] == 1 else _hashed(run)}.ocp.json"
            for run, stem in stems.items()}


def _hashed(run: str) -> str:
    return "_" + sha256(run.encode("utf-8", "surrogatepass"))


def _bytes(value: Any, sort: bool) -> bytes:
    return json.dumps(value, sort_keys=sort, separators=(",", ":")).encode("ascii")


def pack(snapshot: Snapshot, attached: Attached, prices: Any) -> dict[str, bytes]:
    """The files of the generation of a snapshot, by their names in its folder. The last one is the state."""
    seen: dict[str, bytes | None] = {}

    def once(sha: str) -> bytes | None:
        if sha not in seen:
            seen[sha] = attached(sha)
        return seen[sha]

    made = fold(snapshot, once, prices)
    names = file_names(made.documents)
    # A line may be there twice with its members in another order, and which is read first depends on the files' names.
    files = {f"{RUNS}/{names[run]}": _bytes(document, sort=True) for run, document in made.documents.items()}
    refused = {ident for found in made.experiments.values() for ident in found.refused}
    files[STATE] = _bytes({
        "layout": LAYOUT, "as_of": made.as_of,
        "runs": [{"id": run, "file": names[run], "sha256": sha256(files[f"{RUNS}/{names[run]}"])}
                 for run in made.documents],
        "of": made.of, "decisions": made.decisions, "setup": made.setup, "report": made.report,
        "refused": [line for line in snapshot.of(["experiment"]) if line_id(line) in refused],
        "experiments": {ident: _document(ident, made, once) for ident in made.experiments}}, sort=False)
    return files


def _document(ident: str, made: Folded, attached: Attached) -> str:
    """The flow document of an experiment, as the text that was attached."""
    define = next(s for s in made.setup if s["event"] == "define" and s["experiment"] == ident)
    return (attached(named_files(define)[0]) or b"").decode("utf-8")


def unpack(get: Callable[[str], bytes]) -> Folded:
    """What a generation holds, from its files by their names. Raises OSError or ValueError when a file is missing or is
    not what was written."""
    state = json.loads(get(STATE))
    try:
        if state["layout"] != LAYOUT:
            raise ValueError(f"layout {state['layout']!r}")
        documents = {}
        for run in state["runs"]:
            data = get(f"{RUNS}/{run['file']}")
            if sha256(data) != run["sha256"]:
                raise ValueError(f"{run['file']} is not what was written")
            documents[run["id"]] = json.loads(data)
        # `experiment.read` refuses a line and says why, so it is given the lines that it refused too
        lines = [*state["setup"], *state["refused"]]
        return Folded(state["as_of"], {ident: _experiment(ident, text, lines)
                                       for ident, text in state["experiments"].items()},
                      documents, state["of"], state["decisions"], state["setup"], state["report"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{STATE} is not what was written: {exc!r}") from None


def _experiment(ident: str, text: str, lines: list[dict[str, Any]]) -> experiments.Experiment:
    own = [line for line in lines if line.get("experiment") in (None, ident)]
    return experiments.read(finite.loads(text), sorted(own, key=line_order))
