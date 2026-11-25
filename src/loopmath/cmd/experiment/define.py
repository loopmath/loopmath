"""`experiment define`: start an experiment from an input file, or from another experiment."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("define", run, "start an experiment from an input file, or from another experiment")
    parser.add_argument("--file", metavar="FILE", help="the input file, or - for standard input; with --from, the "
                        "members of the input that are new")
    parser.add_argument("--from", dest="old", metavar="ID", help="the experiment whose input the new one starts from")
    parser.add_argument("--id", metavar="NEW", help="the id of the new experiment, with --from")
    parser.set_defaults(_usage=parser.error)


def run(args: Any, app: Any) -> int:
    """Check the input, attach the flow document and write the define line."""
    from ...contracts import prices
    from ...contracts.experiment import BadInput
    from ...experiment import define, show
    from ...output import EXIT_LOCKED, EXIT_USER, counted
    from ..common import Stop, emit, experiment_of, now, read_json

    if args.old is None and args.file is None:
        args._usage("give the input with --file FILE, or an experiment to start from with --from ID")
    if (args.old is None) != (args.id is None):
        args._usage("--from ID and --id NEW go together")
    given = {} if args.file is None else read_json(args.file)
    old, missing = args.old, None
    if old is not None:
        args.experiment = old
        old = experiment_of(args, app)
    try:
        if old is None:
            line, data = define.define_line(given, at=now(), prices=prices.load(app.prices))
            line, written = define.put(app.log, line, data)
        else:
            line, written, missing = define.clone(app.log, old, args.id, given, at=now(),
                                                  prices=prices.load(app.prices))
    except BadInput as exc:
        raise Stop("; ".join(exc.problems), EXIT_USER) from None
    except define.Taken as exc:
        raise Stop(str(exc), EXIT_USER, "give the new input an id of its own") from None
    except define.Pending as exc:
        files = " and ".join(f"docs/{sha}.json" for sha in exc.waits)
        again = "define it again; or give the new input an id of its own" if exc.own else "run this again"
        raise Stop(str(exc), EXIT_USER, f"copy {files} from the log it was defined in, then {again}") from None
    except define.LogMoved as exc:
        raise Stop(str(exc), EXIT_LOCKED, "try again") from None
    except define.NotWritten as exc:
        raise Stop(str(exc), EXIT_USER) from None
    ident, what = line["experiment"], "defined" if written else "defined already"
    held = {"schema": "loopmath.define/1", "experiment": ident, "line": line["id"],
            "document": line["document"]["sha256"], "written": written}
    text = [f"{ident} is {what}{'' if old is None else f', from {old}'}; ask what to run with: {show.ask_next(ident)}"]
    if missing is not None:
        held.update({"from": old, "left_out": missing})
        text += [f"left out    candidate {name}, which joined {old} later; "
                 + (f"{ident} has another candidate of that name" if name in missing["conflicting"]
                    else "let it join with: experiment add") for name in missing["candidates"]]
        if missing["priors"]:
            text.append(f"left out    {counted(missing['priors'], 'prior')} stated for {old}")
    return emit(args, held, "\n".join(text))
