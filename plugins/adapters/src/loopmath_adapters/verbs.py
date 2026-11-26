"""The adapters plugin's commands: `loopmath adapters analyze|graph|adapt|onboard`.

Each was a command of loopmath's old command line, at its top: `analyze`, `graph`, `adapt` and `onboard`. The handlers
are the ones it ran. Each add function runs in every loopmath process, so none imports more than this module and the
plugin's `handlers` and `clihelp`, which load nothing at import beside the standard library; a handler imports its
modules when it runs. The options every command takes (`--json`, `--home`, `--log`) come from
loopmath; `--home` also moves the log parse cache, as it did."""

from __future__ import annotations

import argparse
import sys

LABELER_KINDS = ("claude", "codex", "command")


def join(host) -> None:
    for name, add in COMMANDS.items():
        host.add_command("adapters", name, add)


def _window(parser: argparse.ArgumentParser) -> None:
    """The options that pick which local log files are read, shared by analyze and graph."""
    from .handlers import DEFAULT_SINCE_DAYS

    parser.add_argument("--logs", default=None, help="parse this path instead of the default log roots")
    parser.add_argument("--since", type=float, default=DEFAULT_SINCE_DAYS,
                        help=f"only read log files modified in the last N days (default {DEFAULT_SINCE_DAYS:g})")
    parser.add_argument("--all", action="store_true", help="read every log file, ignoring --since")
    parser.add_argument("--limit", type=int, default=None, help="stop after N files per harness")
    parser.add_argument("--no-cache", action="store_true", help="reparse everything, ignoring the cache")
    parser.add_argument("--prices", default=None, help="price table to use instead of the packaged one")


# adapters analyze ------------------------------------------------------------------------------------------------


def analyze(parser: argparse.ArgumentParser):
    """cost per accepted run from your local harness logs"""
    parser.add_argument("--ocp", action="append", default=[], metavar="FILE", help="analyze an OCP v0.2 document "
                        "(repeatable; use with --logs to combine sources)")
    _window(parser)
    parser.add_argument("--min-n", type=int, default=5, help="minimum runs per configuration")
    parser.add_argument("--boot", type=int, default=1000, help="resampling draws for the bands")
    parser.add_argument("--seed", type=int, default=20260831, help="resampling seed (recorded)")
    parser.add_argument("--ci", type=float, default=0.80, help="confidence band width (default 0.80)")
    parser.add_argument("--tokens", action="store_true", help="rank by output tokens instead of dollars")
    parser.add_argument("--grading", action="store_true", help="print which rule graded what")
    parser.add_argument("--quiet", action="store_true", help="suppress progress and timing on stderr")
    return run_analyze


def run_analyze(args: argparse.Namespace, app=None) -> int:
    from .handlers import analyze as handler

    return handler(args)


# adapters graph --------------------------------------------------------------------------------------------------


def graph(parser: argparse.ArgumentParser):
    """emit the workflow graph of one or more workspaces"""
    from .clihelp import GRAPH_FORMATS

    parser.add_argument("--workspace", action="append", default=[], help="native workspace name to include "
                        "(repeatable; required unless --ocp is used)")
    parser.add_argument("--ocp", action="append", default=[], metavar="FILE", help="read an OCP document (v0.2 or "
                        "later) as a graph source (repeatable)")
    parser.add_argument("--format", choices=GRAPH_FORMATS, default="ocp", help="ocp (OCP v0.3, default), json "
                        "(internal dagr_graph), dot (Graphviz), run (herdr-dagr contract v3 run file), html "
                        "(self-contained interactive HTML viewer)")
    parser.add_argument("--out", default=None, help="write here instead of stdout (any path; missing folders are "
                        "created; an existing file is replaced)")
    parser.add_argument("--privacy", choices=("metadata_only", "full"), default="metadata_only",
                        help="OCP privacy profile (default metadata_only)")
    _window(parser)
    parser.add_argument("--quiet", action="store_true", help="suppress progress output on stderr")
    parser.add_argument("--verbose", action="store_true", help="also print every count of what was skipped, excluded "
                        "or could not be placed")
    return run_graph


def run_graph(args: argparse.Namespace, app=None) -> int:
    if not args.workspace and not args.ocp:  # a usage error, as the parser gives one
        print("loopmath adapters graph: error: loopmath adapters graph requires --workspace or --ocp", file=sys.stderr)
        raise SystemExit(2)
    from .handlers import graph_verb

    return graph_verb(args)


# adapters adapt --------------------------------------------------------------------------------------------------


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def adapt(parser: argparse.ArgumentParser):
    """emit OCP v0.2 from an ADE store (experimental), or import runs"""
    parser.description = (
        "Emit OCP v0.2 from an ADE store (experimental; loopmath ocp-old migrate converts it to v0.3), or import "
        "rollouts as OCP v0.3 runs with a run importer: `loopmath adapters adapt harness2 RUNS --out DIR` reads a "
        "harness2 runs folder, `loopmath adapters adapt harness-runs FILE --out DIR` reads a "
        "loopmath.harness-runs/0.1 file (spec/harness-runs.md), and `loopmath adapters adapt plugin-eval RESULT "
        "--out DIR` reads a `claude plugin eval` result (docs/plugin-eval.md). `loopmath adapters adapt openevolve "
        "PATH` and `loopmath adapters adapt shinkaevolve PATH` read an evolution run: one mutator run per LLM call "
        "whose model was recorded. Experimental: the ADE adapters and the harness2 importer, and the openevolve and "
        "shinkaevolve importers, which are tested on synthetic fixtures written from each tool's format, not yet on "
        "real data, and the plugin-eval importer, tested on results written from Claude Code's docs. With --json a "
        "run importer prints its import summary as one JSON object (loopmath.adapt.runs/1); without --out the "
        "documents go inside it, under documents.")
    parser.add_argument("name", metavar="NAME", help="registered adapter name (experimental), or a run importer: "
                        "harness2 (experimental), harness-runs, plugin-eval (experimental), openevolve "
                        "(experimental), shinkaevolve (experimental)")
    parser.add_argument("path", nargs="?", default=None, metavar="PATH",
                        help="the input: the same as --store PATH for an adapter; the runs folder (harness2), rows "
                             "file (harness-runs), aggregate-result.json or its results folder (plugin-eval), output "
                             "folder, checkpoint or evolution_trace.jsonl (openevolve), or results folder or "
                             "programs.sqlite (shinkaevolve) for a run importer")
    parser.add_argument("--out", default=None, help="write here instead of stdout (any path; missing folders are "
                        "created; an existing file is replaced). Run importers: a folder, one <run id>.ocp.json per "
                        "rollout")
    parser.add_argument("--store", action="append", default=[], metavar="PATH", help="use this store path instead "
                        "of discovery (repeatable)")
    parser.add_argument("--session", action="append", default=[], metavar="ID", help="include this session id "
                        "(repeatable; default: all)")
    parser.add_argument("--workspace", action="append", default=[], metavar="WORKSPACE", help="include this "
                        "workspace (repeatable; default: all)")
    parser.add_argument("--since", default=None, metavar="RFC3339", help="include sessions at or after this timestamp")
    parser.add_argument("--until", default=None, metavar="RFC3339", help="include sessions at or before this "
                        "timestamp")
    parser.add_argument("--limit", type=_positive_int, default=None, metavar="N", help="emit at most N selected "
                        "sessions")
    parser.add_argument("--rows", default=None, metavar="FILE", help="run importers: also write the "
                        "loopmath.harness-runs/0.1 rows here")
    parser.add_argument("--experiment", default=None, metavar="ID", help="run importers: label this experiment, to "
                        "tell repeats of one configuration apart")
    parser.add_argument("--accept-at", type=float, default=None, metavar="X", help="run importers: accept a run whose "
                        "score reaches X (default: the tests rule)")
    parser.add_argument("--type", default=None, metavar="TYPE", help="run importers: the task type for rows that give "
                        "none (default research)")
    parser.add_argument("--repo", default=None, metavar="REPO", help="run importers: the task repo for rows that give "
                        "none")
    parser.add_argument("--cost-from", default=None, metavar="FILE", help="plugin-eval: each run's cost from your own "
                        "JSON lines file, one {case, arm, run, usd and/or tokens, model} per run (plugin eval records "
                        "the suite's cost only, and it is never split)")
    parser.add_argument("--outcome", default=None, choices=["accept", "score"], help="plugin-eval: accept a run whose "
                        "grade reaches the threshold (default; --accept-at X sets it, default 1.0, as plugin eval's "
                        "--threshold), or keep the grade as score plugin-eval")
    parser.add_argument("--model", default=None, metavar="M", help="plugin-eval: the model the suite ran on, which "
                        "the result does not record; openevolve: the model that wrote children whose token usage "
                        "names none")
    parser.add_argument("--plugin", default=None, metavar="NAME", help="plugin-eval: the plugin's name, when no "
                        "plugin.json sits where plugin eval keeps its results")
    parser.add_argument("--keep-text", action="store_true", help="plugin-eval: keep prompts, grader names and other "
                        "free text in the runs (default: dropped, and listed in the summary)")
    parser.add_argument("--task", default=None, metavar="NAME", help="openevolve, shinkaevolve: the task id (default: "
                        "the folder holding the run's output)")
    parser.add_argument("--min-delta", type=float, default=None, metavar="X", help="openevolve, shinkaevolve: "
                        "improved means the child beat its parent by more than X (default 0)")
    parser.add_argument("--metric", default=None, metavar="NAME", help="openevolve: score programs by this metric "
                        "instead of OpenEvolve's fitness")
    parser.add_argument("--prices", default=None, metavar="FILE", help="openevolve: price tokens with this TOML price "
                        "table (the packaged format)")
    parser.add_argument("--children-only", action="store_true", help="shinkaevolve: one run per evaluated child from "
                        "its applied reply, when the per-query records are missing")
    parser.add_argument("--privacy", choices=("metadata_only", "full"), default="metadata_only",
                        help="adapt harness2: full also keeps harness2's own records and error text, which hold text "
                             "a model wrote, and makes those runs privacy full (default metadata_only)")
    return run_adapt


def run_adapt(args: argparse.Namespace, app=None) -> int:
    from .handlers import adapt_verb

    return adapt_verb(args)


# adapters onboard ------------------------------------------------------------------------------------------------


def labeler_spec(value: str) -> str:
    """`--labeler`: `claude:<model>`, `codex:<model>`, `command:<cmd>` or `none`."""
    kind, sep, rest = value.partition(":")
    if value == "none" or (sep and kind in LABELER_KINDS and rest.strip()):
        return value
    raise argparse.ArgumentTypeError(
        f"expected claude:<model>, codex:<model>, command:<cmd> or none, not {value!r}"
    )


def onboard(parser: argparse.ArgumentParser):
    """turn your Claude Code and Codex history into runs and a first fit"""
    parser.description = (
        "Reads your Claude Code and Codex history (read only), groups sessions, has the labeller you choose name each "
        "task type, records one habit run per group, saves your usual workflow per task type and repo, and runs a "
        "first fit. Reading the history uses up to 8 worker processes (one per CPU); set LOOPMATH_WORKERS=1 to keep "
        "it in one process.")
    parser.add_argument("--since", default="90d", metavar="D", help="how far back to read: 90d, 12w, 36h or a date "
                        "(default 90d)")
    parser.add_argument("--labeler", default=None, type=labeler_spec, metavar="claude:MODEL|codex:MODEL|command:CMD|none",
                        help="what labels task types: a model through your own claude or codex CLI, your own command, "
                             "or none; there is no default, and your choice is saved as config onboard.labeler")
    parser.add_argument("--yes", action="store_true", help="go ahead without asking, after showing the expected "
                        "labelling cost")
    parser.add_argument("--dry-run", action="store_true", help="show what it would do: no labelling calls, no runs or "
                        "fit written")
    return run_onboard


def run_onboard(args: argparse.Namespace, app=None) -> int:
    from .onboard.commands import onboard as handler

    return handler(args)


COMMANDS = {"analyze": analyze, "graph": graph, "adapt": adapt, "onboard": onboard}
