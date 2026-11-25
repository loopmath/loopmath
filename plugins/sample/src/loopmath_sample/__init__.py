"""A tiny plugin for loopmath: one command, one generator and one adapter."""

import json


def join(host):
    """What the entry point names. It is called once, with the host."""
    host.add_command("record", "count", count)
    host.add_generator("sample", Switch)
    host.add_adapter("sample", Lines)


def count(parser):
    """say how many lines of each kind the log has"""
    parser.add_argument("--kind", metavar="KIND", help="only the lines of this kind")
    return run_count


def run_count(args, app):
    from loopmath.cmd.common import emit
    from loopmath.contracts.lines import kind_of

    kinds = [kind_of(line) for line in app.log.read([args.kind] if args.kind else None)]
    counts = {kind: kinds.count(kind) for kind in sorted(set(kinds))}
    text = "\n".join(f"{kind} {n}" for kind, n in counts.items()) or "no lines"
    return emit(args, {"schema": "sample.count/1", "counts": counts}, text)


class Switch:
    """A generator: the base with one part changed, for each value that a part may take."""

    def propose(self, experiment, report, options):
        from loopmath.contracts.experiment import Candidate

        if experiment.base is None:
            return []
        base, known = experiment.candidate(experiment.base), [c.parts for c in experiment.candidates]
        made = [Candidate(name=f"{base.name}+{part}={value}", parts={**base.parts, part: value})
                for part, values in sorted((options.get("parts") or {}).items()) for value in values]
        return [c for c in made if c.parts not in known and c.name not in experiment.names][:options.get("count", 5)]


class Lines:
    """An adapter: the rows of a file that has one JSON object on a line."""

    def rows(self, path):
        with open(path, encoding="utf-8") as lines:
            return [json.loads(line) for line in lines if line.strip()]
