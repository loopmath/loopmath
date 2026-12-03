"""`score study`: take a judge study from a folder into the log, write it back as a folder, and check it.

What the commands about a study share is here too, below: the study they are about, the folder that the tools read, the
fit and the value file.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping

IMPORT_SCHEMA = "loopmath.score-study-import/1"
EXPORT_SCHEMA = "loopmath.score-study-export/1"
STUDY_HELP = "the study (default: the only one in the log)"


def add(group: Any) -> None:
    """Add the command."""
    from ..entry import common

    parser = group.command("study", run, "take a judge study from a folder or an experiment, write it back, and "
                                         "check it")
    parser.set_defaults(_verb=None)
    verbs = parser.add_subparsers(dest="verb", metavar="verb")

    def verb(name: str, call: Any, says: str) -> Any:
        made = verbs.add_parser(name, help=says, description=says)
        common(made)
        made.set_defaults(_verb=call, _name=f"score study {name}")
        return made

    one = verb("import", import_, "write the lines of a study folder to the log")
    one.add_argument("folder", metavar="FOLDER", help="the folder: runs.jsonl, scores.jsonl, and what else it has")
    one.add_argument("--study", metavar="ID", required=True, help="the id of the study in the log")
    for name, says in (("rubric", "the rubric"), ("judges", "the judges"), ("value", "the value file")):
        one.add_argument(f"--{name}", metavar="FILE", help=f"{says} (default: {name}.json of the folder)")
    one.add_argument("--allow-simulated", action="store_true", help="take simulated runs")
    one = verb("from-experiment", from_experiment,
               "make a study from an experiment's runs and score lines, so each run is recorded once")
    one.add_argument("experiment", metavar="EXPERIMENT", help="the experiment whose runs and score lines it reads")
    one.add_argument("--study", metavar="ID", required=True, help="the id of the study in the log")
    one.add_argument("--rubric", metavar="FILE", required=True, help="the rubric: its steps and components")
    one.add_argument("--judges", metavar="FILE", required=True, help="the judges whose score lines it takes")
    one.add_argument("--value", metavar="FILE", help="the value file")
    one.add_argument("--step", metavar="STEP=PIECE", action="append", default=[],
                     help="the stage piece that makes a step of the rubric (default: the piece of the step's name, "
                          "and for final the piece most runs of the arm end on; name it when runs can stop "
                          "early, such as final=classifier); repeat for more steps")
    one.add_argument("--allow-simulated", action="store_true", help="take simulated runs")
    one = verb("export", export, "write a study as a folder")
    one.add_argument("study", nargs="?", metavar="STUDY", help=STUDY_HELP)
    one.add_argument("--out", metavar="FOLDER", required=True, help="the folder to write, new or empty")
    one = verb("check", check, "check a study against its rubric and its judges, and say what it can tell")
    one.add_argument("study", nargs="?", metavar="STUDY", help=f"{STUDY_HELP}, or a study folder")
    one.add_argument("--rubric", metavar="FILE", help="another rubric than the study's")
    one.add_argument("--judges", metavar="FILE", help="other judges than the study's")
    one.add_argument("--require-assignment", action="store_true",
                     help="refuse a person's reading that names no assignment of score labels")


def run(args: Any, app: Any) -> int:
    """Run the verb."""
    from ..common import Stop

    if args._verb is None:
        raise Stop("score study needs a verb: import, from-experiment, export, check")
    return args._verb(args, app)


def import_(args: Any, app: Any) -> int:
    """Take the study of a folder. It is taken whole or refused, and what the log has already is not written again."""
    from ...contracts import pipeline
    from ...contracts.lines import is_name
    from ...output import EXIT_USER
    from ...score import study
    from ..common import Stop, emit, now

    if not is_name(args.study):
        raise Stop(f"{args.study!r} is no id: at most 200 characters in one line", EXIT_USER)
    with refusals():
        given = study.read_folder(Path(args.folder).expanduser(), args.rubric, args.judges, args.value)
        table = pipeline.refresh(app)
        plan = study.plan(app.store, app.log, args.study, given, now(), args.allow_simulated, app.store.as_of["log"])
        report = append(app, plan, table)
    payload = {"schema": IMPORT_SCHEMA, "study": args.study, "new": plan.counts, "log": report.to_dict()}
    text = [f"study {args.study}: " + ", ".join(f"{n} new {name}" for name, n in plan.counts.items()),
            f"written {report.count('written')}, unchanged {report.count('unchanged')}"]
    return emit(args, payload, "\n".join(text))


def from_experiment(args: Any, app: Any) -> int:
    """Make a study from an experiment's own lines. What the log has of the study already is not written again, so it
    can run again as more runs and scores come in."""
    from ...contracts import pipeline
    from ...contracts.lines import is_name
    from ...eval import contracts as C
    from ...output import EXIT_NOT_FOUND, EXIT_USER
    from ...score import from_experiment as made
    from ...score import study
    from ..common import Stop, emit, now

    if not is_name(args.study):
        raise Stop(f"{args.study!r} is no id: at most 200 characters in one line", EXIT_USER)
    with refusals():
        table = pipeline.refresh(app)
        if args.experiment not in {e.id for e in app.store.experiments()}:
            raise Stop(f"there is no experiment {args.experiment!r}", EXIT_NOT_FOUND)
        given = made.tables(app.store, args.experiment, C.load_json(args.rubric), C.load_json(args.judges),
                            C.load_json(args.value) if args.value else None, made.step_map(args.step))
        plan = study.plan(app.store, app.log, args.study, given, now(), args.allow_simulated,
                          app.store.as_of["log"])
        report = append(app, plan, table)
    payload = {"schema": IMPORT_SCHEMA, "study": args.study, "experiment": args.experiment, "new": plan.counts,
               "log": report.to_dict()}
    text = [f"study {args.study} from {args.experiment}: " +
            ", ".join(f"{n} new {name}" for name, n in plan.counts.items()),
            f"written {report.count('written')}, unchanged {report.count('unchanged')}"]
    return emit(args, payload, "\n".join(text))


def append(app: Any, plan: Any, prices: Any) -> Any:
    """Append a plan to the log that it was made of, whole or not at all. It was read at a price table."""
    from ...output import EXIT_LOCKED
    from ...score import study
    from ..common import Stop

    report = study.append(app.log, plan, prices)
    if report.moved:
        raise Stop("the log moved while the study was read, so nothing was written", EXIT_LOCKED, "try again")
    return report


def export(args: Any, app: Any) -> int:
    """Write a study as a folder that holds what an import took, and what was read since."""
    from ...score import study
    from ..common import Stop, emit

    folder = Path(args.out).expanduser()
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise Stop(f"{folder} is there already and not empty", hint="name a new folder")
    with refusals():
        name = the_study(app, args.study)
        found = study.tables(app.store, app.log, name)
        written = study.write_folder(folder, found)
    counts = study.counts_of(found)
    payload = {"schema": EXPORT_SCHEMA, "study": name, "out": str(folder), "files": written, "counts": counts,
               "not_used": found.not_used}
    text = [f"study {name} in {folder}: " + ", ".join(f"{n} {what}" for what, n in counts.items()),
            f"files: {', '.join(written)}"]
    return emit(args, payload, "\n".join(text + _lines(found.not_used)))


def check(args: Any, app: Any) -> int:
    """Check a study of the log, or one of a folder."""
    from ...contracts import pipeline
    from ...score import study

    pipeline.refresh(app)
    if args.study is not None and args.study not in study.known(app.store) and Path(args.study).is_dir():
        with refusals():
            return _check(args, Path(args.study), args.study, [])
    with study_folder(args, app) as (name, found, folder):
        return _check(args, folder, name, found.not_used)


def _check(args: Any, folder: Path, name: str, not_used: list[dict]) -> int:
    from dataclasses import replace

    from ...score import study, tools

    said = tools.run("scores", "study check", args.json, eval_command="scores check", study=str(folder),
                     rubric=args.rubric or str(folder / study.RUBRIC), judges=args.judges or str(folder / study.JUDGES),
                     require_assignment=args.require_assignment)
    said = replace(said, text=said.text.replace(f"study {folder}: ", f"study {name}: "))
    return print_said(args, said, {"study": name, "not_used": not_used}, "".join(map("{}\n".format, _lines(not_used))))


def _lines(not_used: list[dict]) -> list[str]:
    out = [f"not used: {entry['id']}: {entry['reason']}" for entry in not_used[:10]]
    return out + ([f"not used: {len(not_used) - 10} more"] if len(not_used) > 10 else [])


# What the commands about a study share.

@contextlib.contextmanager
def refusals() -> Iterator[None]:
    """A tool's refusal, said as every command says one."""
    from ...eval.contracts import ContractError
    from ...output import EXIT_NOT_FOUND
    from ...score import study, tools
    from ..common import Stop

    try:
        yield
    except ContractError as exc:
        raise Stop(tools.say(str(exc))) from None
    except study.NoStudy as exc:
        raise Stop(f"there is no study {exc.args[0]!r}", EXIT_NOT_FOUND) from None
    except study.Refused as exc:
        more = f"{len(exc.problems)} problems; " if len(exc.problems) > 1 else ""
        raise Stop("\n".join(map(tools.say, exc.problems)), hint=f"{more}nothing was written") from None


def the_study(app: Any, named: str | None) -> str:
    """The study a command is about: the one named, or the only one there is."""
    from ...contracts import pipeline
    from ...contracts.values import near
    from ...output import EXIT_NOT_FOUND, EXIT_USER
    from ...score import study
    from ..common import Stop

    pipeline.refresh(app)
    known = list(study.known(app.store))
    if named is None and len(known) == 1:
        return known[0]
    if named is None:
        raise Stop("name the study", EXIT_USER, f"the log has {', '.join(known)}" if known else
                   "there is none yet: score study import FOLDER --study ID")
    if named not in known:
        raise Stop(f"there is no study {named!r}{near(named, known)}", EXIT_NOT_FOUND)
    return named


@contextlib.contextmanager
def study_folder(args: Any, app: Any) -> Iterator[tuple[str, Any, Path]]:
    """The study of a command, its tables, and the folder that the tools read."""
    from ...score import study

    with refusals():
        name = the_study(app, args.study)
        found = study.tables(app.store, app.log, name)
        with study.work(app.home, name, found) as folder:
            yield name, found, folder


def fit_of(args: Any, app: Any, name: str, folder: Path) -> str:
    """The fit that a command reads: the one named, or the study's own."""
    from ...output import EXIT_NOT_FOUND
    from ...score.study import FIT
    from ..common import Stop

    path = Path(args.fit).expanduser() if args.fit is not None else folder / FIT
    if not path.is_file():
        raise Stop(f"there is no fit {path}", EXIT_NOT_FOUND, None if args.fit else f"make one: score fit {name}")
    return str(path)


def value_of(args: Any, folder: Path) -> str:
    """The value file that a command reads: the one named, or the study's own."""
    from ...score.study import VALUE
    from ..common import Stop

    if args.value is None and not (folder / VALUE).is_file():
        raise Stop("the study has no value file", hint="give one with --value FILE, or import one with the study")
    return args.value or str(folder / VALUE)


def study_argument(parser: Any) -> None:
    """The study, as a command's argument."""
    parser.add_argument("study", nargs="?", metavar="STUDY", help=STUDY_HELP)


def fit_options(parser: Any, strict: bool = True) -> None:
    """The options of a command that reads a fit."""
    parser.add_argument("--fit", metavar="FILE", help="the fit (default: the one that score fit made of the study)")
    parser.add_argument("--allow-unconverged", action="store_true", help="read a fit that did not converge")
    if strict:
        parser.add_argument("--strict", action="store_true",
                            help="refuse when the study changed since the fit read it (default: warn)")


def print_said(args: Any, said: Any, more: Mapping[str, Any] | None = None, text: str = "") -> int:
    """Print what a tool gave, with more members and more text of the command's own, and return its exit code."""
    from ..common import Stop, emit

    if said.code and said.payload is None and not said.text:
        raise Stop(said.beside.strip(), said.code)
    sys.stderr.write(said.beside)
    emit(args, {**(said.payload or {}), **(more or {})}, said.text + text)
    return said.code
