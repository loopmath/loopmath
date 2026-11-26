"""The research plugin's commands: `loopmath research fit|transfer-test|analyze-e0|prior-build|verify-receipts`.

Each was a command of loopmath's old command line: `research fit`, `research transfer-test`, `research analyze-e0`
(also `analyze-e0` at the top), the hidden `prior build`, and `verify-receipts LEDGER`. The handlers are the ones it
ran. Each add function runs in every loopmath process, so none imports more than the light defaults; a handler
imports its module when it runs.

The folders a command reads are resolved once, against the root folder of the command (`--home`, else
`LOOPMATH_HOME`, else ~/.loopmath), whose config names them. Under `--json` a command that succeeds prints one object
on standard output and nothing else."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import sys

FOLDERS = ("They read research data folders that are not part of the package. Name a folder with --sweep-dir or "
           "--corpus, LOOPMATH_SWEEP_DIR or LOOPMATH_E0_CORPUS, or config research.sweep_dir or research.e0_corpus.")
E0_HINT = "analyze-e0 draws figures and needs the e0 extra: pip install 'loopmath-research[e0]'"


def join(host) -> None:
    for name, add in COMMANDS.items():
        host.add_command("research", name, add)


def _store(app):
    """The root folder of the command, or None for loopmath's default (LOOPMATH_HOME, else ~/.loopmath)."""
    return getattr(app, "home", None)


def _one_object(args: argparse.Namespace, schema: str, handler, **fields) -> int:
    """Run a handler that prints text. Under --json its lines go into one object on standard output, with `ok` and
    `fields`; when it fails they go to standard error, and loopmath prints the error object."""
    if not getattr(args, "json", False):
        return handler()
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            code = handler()
    except BaseException:
        sys.stderr.write(buffer.getvalue())
        raise
    if code:
        sys.stderr.write(buffer.getvalue())
        return code
    from loopmath.output import emit_json

    emit_json(schema, {"ok": True, **fields, "lines": buffer.getvalue().splitlines()})
    return 0


def _sweep_root(args: argparse.Namespace, app):
    """The sweep folder: --sweep-dir, LOOPMATH_SWEEP_DIR, or research.sweep_dir in the config of the command's root
    folder; None after printing why there is none."""
    from .research_paths import ResearchPathError, sweep_dir

    try:
        return sweep_dir(args.sweep_dir, _store(app))
    except ResearchPathError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


# research fit, research transfer-test --------------------------------------------------------------------------


def _sweep_flags(parser: argparse.ArgumentParser) -> None:
    from .research_defaults import E1A_OBSERVE, SEED

    parser.add_argument("--sweep-dir", default=None, help="sweep run records directory (default: LOOPMATH_SWEEP_DIR, "
                        "then research.sweep_dir in config)")
    parser.add_argument("--observe", default=E1A_OBSERVE, help="observed cells, model:effort,effort;...")
    parser.add_argument("--holdout", default="rest", help="held-out cells, or 'rest'")
    parser.add_argument("--reveal", default=None, help="extra observed cells within a task group")
    parser.add_argument("--draws", type=int, default=500, help="NUTS draws per chain (default 500)")
    parser.add_argument("--tune", type=int, default=500, help="NUTS tuning steps per chain (default 500)")
    parser.add_argument("--chains", type=int, default=2, help="MCMC chains (default 2)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed")


def fit(parser: argparse.ArgumentParser):
    """fit the research cost model on sweep run records (needs the bayes extra)"""
    parser.description = f"Fit the research cost model on sweep run records; it needs the bayes extra. {FOLDERS}"
    _sweep_flags(parser)
    parser.add_argument("--out", default=None, help="write the fit here")
    return run_fit


def transfer_test(parser: argparse.ArgumentParser):
    """fit on some cells of the sweep and score the held-out ones (needs the bayes extra)"""
    parser.description = (f"Fit on some cells of the sweep and score the held-out ones; it needs the bayes extra. "
                          f"{FOLDERS}")
    _sweep_flags(parser)
    parser.add_argument("--ci", type=float, default=0.80, help="central interval for held-out coverage "
                        "(default 0.80)")
    return run_transfer_test


def sweep_error(sweep_dir, args: argparse.Namespace | None = None) -> str | None:
    """Why the sweep folder cannot be fitted (no folder named, not a folder, no usable run
    records) or, given the verb's `args`, why its mask cannot (malformed, or no run to observe);
    checked before any sampling and before run_fit prints its data notes."""
    from . import fit_assembly, research_paths

    try:
        root = research_paths.sweep_dir(sweep_dir)
    except research_paths.ResearchPathError as exc:
        return str(exc)
    if not root.is_dir():
        return f"the sweep folder {root} does not exist"
    df = fit_assembly.assemble_table(sweep_dir=root)
    if df.empty:
        seen = df.attrs.get("assembly", {}).get("files_seen", 0)
        return (f"no sweep run records in {root} ({seen} file(s) read, none usable): the research verbs "
                "read the result folders of a model sweep, which are not part of the package")
    if args is not None:
        from .fit_masks import apply_mask, parse_mask

        try:  # the mask is the flags' to get right, so its ValueError is the user's to fix
            observed, _ = apply_mask(df, parse_mask(args.observe, holdout=args.holdout, reveal=args.reveal))
        except ValueError as exc:
            return str(exc)
        if observed.empty:
            flags = ", ".join(f"--{name} {value!r}" for name in ("observe", "holdout", "reveal")
                              if (value := getattr(args, name)) is not None)
            return (f"the mask selected 0 of {len(df)} runs to observe ({flags}); check it against the models "
                    "and efforts in this sweep")
    return None


def run_fit(args: argparse.Namespace, app=None) -> int:
    from . import fit as fit_mod

    fit_mod.require_bayes()
    root = _sweep_root(args, app)
    if root is None:
        return 1
    why = sweep_error(root, args)
    if why:
        print(f"error: {why}", file=sys.stderr)
        return 1
    return _one_object(args, "loopmath.research.fit/1", lambda: _fit(args, root), out=args.out)


def _fit(args: argparse.Namespace, root) -> int:
    from . import fit as fit_mod
    from .research_paths import ResearchPathError

    try:
        result = fit_mod.run_fit(sweep_dir=root, observe=args.observe, holdout=args.holdout,
                                 reveal=args.reveal, draws=args.draws, tune=args.tune, chains=args.chains,
                                 seed=args.seed, out=args.out)
    except (RuntimeError, ResearchPathError) as exc:
        # run_fit raises RuntimeError only for conditions it has already turned into an actionable sentence (a
        # missing NetCDF backend, for one). Print that sentence, not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"assembled {result['n_rows']} runs from {result['sweep_dir']}")
    print(f"observed cells: {result['n_observed']} runs, held out: {result['n_heldout']} runs")
    print(f"mask: {result['mask_spec']}")
    print(f"sampled {args.draws} draws, {args.tune} tuning, {args.chains} chain(s), seed {args.seed}")
    if args.out:
        print(f"wrote the fit to {args.out}")
    return 0


def run_transfer_test(args: argparse.Namespace, app=None) -> int:
    from . import fit as fit_mod

    fit_mod.require_bayes()
    root = _sweep_root(args, app)
    if root is None:
        return 1
    why = sweep_error(root, args)
    if why:
        print(f"error: {why}", file=sys.stderr)
        return 1
    return _one_object(args, "loopmath.research.transfer-test/1", lambda: _transfer_test(args, root))


def _transfer_test(args: argparse.Namespace, root) -> int:
    from . import fit as fit_mod
    from . import scoring
    from .research_paths import ResearchPathError

    try:
        result = fit_mod.run_fit(sweep_dir=root, observe=args.observe, holdout=args.holdout,
                                 reveal=args.reveal, draws=args.draws, tune=args.tune, chains=args.chains,
                                 seed=args.seed, out=None)
    except ResearchPathError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    scores = fit_mod.run_transfer_test(result, ci=args.ci)
    print(f"scored {scores['n_heldout']} held-out runs against {scores['n_observed']} observed")
    for line in scoring.summarize(scores):
        print(f"  {line}")
    # SPEC section 7: descriptive only. The disclaimer is worded to match `fit.TRANSFER_TEST_NOTE` so the two never
    # drift apart, and it states what the output IS rather than reaching for verdict words to deny.
    print(f"\nThese numbers describe how the estimate transferred: {fit_mod.TRANSFER_TEST_NOTE}.")
    return 0


# research analyze-e0 ---------------------------------------------------------------------------------------------


def analyze_e0(parser: argparse.ArgumentParser):
    """walkdown of a session corpus: tokens per accepted run for each workflow configuration (needs the e0 extra)"""
    parser.description = ("Walkdown of a session corpus: tokens per accepted run for each workflow configuration. "
                          f"It draws figures and needs the e0 extra. {FOLDERS}")
    parser.add_argument("--corpus", default=None, help="corpus directory, read only (default: LOOPMATH_E0_CORPUS, "
                        "then research.e0_corpus in config)")
    parser.add_argument("--out", required=True, help="output directory for report.md and figures")
    parser.add_argument("--min-n", type=int, default=20, help="minimum sessions per eligible workflow configuration")
    parser.add_argument("--boot", type=int, default=2000, help="bootstrap draws (design: 2000)")
    parser.add_argument("--seed", type=int, default=20260830, help="bootstrap seed (recorded)")
    return run_analyze_e0


def run_analyze_e0(args: argparse.Namespace, app=None) -> int:
    if importlib.util.find_spec("matplotlib") is None:
        print(f"error: {E0_HINT}", file=sys.stderr)
        return 1
    from .e0.cli_e0 import analyze
    from .research_paths import ResearchPathError, e0_corpus

    try:
        args.corpus = str(e0_corpus(args.corpus, _store(app)))
    except ResearchPathError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return _one_object(args, "loopmath.research.analyze-e0/1", lambda: analyze(args), out=args.out)


# research prior-build --------------------------------------------------------------------------------------------


def prior_build(parser: argparse.ArgumentParser):
    """rebuild the packaged prior bundle from the sweep, E0, RQ1 and lane inputs"""
    parser.description = ("Rebuild the packaged prior bundle from the sweep, E0 and RQ1 inputs. It needs research "
                          "data folders that do not ship with the package.")
    parser.add_argument("--out", default=None, metavar="DIR", help="where to write the bundle (required)")
    parser.add_argument("--sweep-dir", action="append", default=None, metavar="PATH", help="sweep results, one "
                        "folder per batch; repeatable (default: LOOPMATH_SWEEP_DIR, one folder)")
    parser.add_argument("--e0-corpus", default=None, metavar="PATH", help="E0 corpus (default: LOOPMATH_E0_CORPUS)")
    parser.add_argument("--rq1-dir", default=None, metavar="PATH", help="RQ1 OCP documents (default: "
                        "LOOPMATH_PRIOR_RQ1)")
    parser.add_argument("--lanes-dir", default=None, metavar="PATH", help="build lane rows (default: "
                        "LOOPMATH_PRIOR_LANES)")
    return run_prior_build


def run_prior_build(args: argparse.Namespace, app=None) -> int:
    from .priors.commands import build

    args.json = bool(getattr(args, "json", False))
    return build(args)


# research verify-receipts ----------------------------------------------------------------------------------------


def verify_receipts(parser: argparse.ArgumentParser):
    """verify a research receipt ledger against its frozen checksum file"""
    parser.description = ("Verify a research receipt ledger: the preregistration's checksum, the order of the "
                          "receipts and each task-arm's spend against its cap. The receipts in your store are "
                          "checked by loopmath's own verify-receipts.")
    parser.add_argument("ledger", help="the research receipt ledger to verify (e.g. e2-receipts.jsonl)")
    parser.add_argument("--frozen", default=None, help="its checksum file (default: FROZEN.txt beside the ledger)")
    return run_verify_receipts


def run_verify_receipts(args: argparse.Namespace, app=None) -> int:
    from loopmath.output import emit_json

    from .receipts import ReceiptViolation, verify_receipts as verify

    schema, as_json = "loopmath.verify-receipts/1", bool(getattr(args, "json", False))
    try:
        result = verify(args.ledger, args.frozen)
    except ReceiptViolation as exc:
        if as_json:
            emit_json(schema, {"ok": False, "ledger_path": str(args.ledger), "message": f"FAIL: {exc}",
                               "error": str(exc), "exit": 1})
        else:
            print(f"FAIL: {exc}")
        return 1
    if as_json:
        emit_json(schema, {"ok": True, "ledger_path": str(args.ledger), "message": result.message(),
                           "ledger": {"receipts": result.receipts, "task_arms": result.task_arms,
                                      "spend_usd": float(result.spend_usd), "prereg": str(result.prereg)}})
    else:
        print(result.message())
    return 0


COMMANDS = {"fit": fit, "transfer-test": transfer_test, "analyze-e0": analyze_e0, "prior-build": prior_build,
            "verify-receipts": verify_receipts}
