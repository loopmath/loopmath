"""One generation of the store: what a fold of the log made, as files.

`captured` reads the log, `pack` folds it and gives the files, and `unpack` reads them back. A store that has just
folded serves what `unpack` reads from the bytes `pack` made, as one that starts from the files does, so a warm store
and a cold one hold the same.

Beside its files a generation has a list of them with their sha256. It is written first, so it says what the store made
also where a generation was cut short: only what it names is ever deleted. The pointer to the generation has the sha256
of the list, so nothing in it can be changed unseen.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable, Iterable, Mapping

from ..contracts import SOFTWARE
from ..contracts import experiment as experiments
from ..contracts.canon import sha256, short
from ..contracts.fold import Folded, fold
from ..contracts.lines import Attached, Snapshot, line_id, line_order, named_files
from ..ocp import finite
from ..store.run_names import file_stem

LAYOUT = 4  # refold recorded scores that formerly lost their metadata on an embedded ID match
RUNS, STATE = "runs", "state.json"
MADE = "made.json"  # the list of the other files
NAME = re.compile("(gen-[0-9a-f]{32})(-[0-9]+)?")  # of the folder of a generation
_FILE = re.compile(rf"{re.escape(STATE)}|{RUNS}/[^/\0]+\.ocp\.json")  # what a list can name
TRIES = 3  # how often the log is read again when a file it names is gone meanwhile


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


def captured(log: Any) -> tuple[Snapshot, Attached]:
    """A snapshot of a log, and the attached files that its lines name. Every one of them was there when the log was
    stamped. When one is not there after that, or is not what its name says, the log is read again, since a fold without
    it is not of that stamp. Raises OSError when it does not come back."""
    lost: list[str] = []
    for _ in range(TRIES):
        snapshot = log.snapshot()
        files = {sha: log.attached(sha) for line in snapshot.lines for sha in named_files(line)}
        lost = [sha for sha, data in files.items() if data is None or sha256(data) != sha]
        if not lost:
            return snapshot, files.get
    raise OSError(f"a file that the log names could not be read: {lost[0]}")


def pack(snapshot: Snapshot, attached: Attached, prices: Any) -> dict[str, bytes]:
    """The files of the generation of a snapshot, by their names in its folder. The last one is the state."""
    made = fold(snapshot, attached, prices)
    names = file_names(made.documents)
    # A line may be there twice with its members in another order, and which is read first depends on the files' names.
    files = {f"{RUNS}/{names[run]}": _bytes(document, sort=True) for run, document in made.documents.items()}
    refused = {ident for found in made.experiments.values() for ident in found.refused}
    files[STATE] = _bytes({
        "as_of": made.as_of,
        "runs": [{"id": run, "file": names[run]} for run in made.documents],
        "of": made.of, "decisions": made.decisions, "setup": made.setup, "report": made.report,
        "refused": [line for line in snapshot.of(["experiment"]) if line_id(line) in refused],
        "experiments": {ident: _document(ident, made, attached) for ident in made.experiments}}, sort=False)
    return files


def _document(ident: str, made: Folded, attached: Attached) -> str:
    """The flow document of an experiment, as the text that was attached."""
    define = next(s for s in made.setup if s["event"] == "define" and s["experiment"] == ident)
    return (attached(named_files(define)[0]) or b"").decode("utf-8")


def list_of(place: str, files: Mapping[str, bytes]) -> bytes:
    """The list of the files of the generation in a folder."""
    return _bytes({"generation": place, "files": {file: sha256(data) for file, data in files.items()}}, sort=False)


def listed(place: str, data: bytes) -> dict[str, str]:
    """The files of the generation in a folder with their sha256, from its list. None at all when the list is not one
    that the store wrote for this folder."""
    try:
        made = json.loads(data)
        files = made["files"] if made["generation"] == place else {}
        return files if all(_FILE.fullmatch(file) for file in files.keys()) else {}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {}


def checked(place: str, sha: str, get: Callable[[str], bytes]) -> Callable[[str], bytes]:
    """`get`, for the files of the generation in a folder whose list has this sha256. Raises ValueError for one that is
    not what was written."""
    data = get(MADE)
    files = listed(place, data) if sha256(data) == sha else {}

    def checked_get(file: str) -> bytes:
        held = get(file)
        if sha256(held) != files.get(file):
            raise ValueError(f"{file} is not what was written")
        return held

    return checked_get


def unpack(get: Callable[[str], bytes]) -> Folded:
    """What a generation holds, from its files by their names. Raises OSError or ValueError when a file is missing or is
    not what was written."""
    state = json.loads(get(STATE))
    try:
        documents = {run["id"]: json.loads(get(f"{RUNS}/{run['file']}")) for run in state["runs"]}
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
