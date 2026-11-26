"""The handlers of the plugin's `analyze`, `graph` and `adapt` commands, as loopmath's old command line ran them
(`cli.py`, `cli_graph.py`): `analyze` reads local harness logs or OCP documents into the cost surface and its report,
`graph` emits the workflow graph of one or more workspaces, and `adapt` runs an ADE adapter or a run importer."""

from __future__ import annotations

import argparse
import sys
import time

from .clihelp import (
    _GRAPH_META_TOTALS,
    _OUT_EXAMPLES,
    _empty_graph_error,
    _extremes_ratio,
    _pipeline_counters,
    _resolve_out,
    _scan_snapshot_id,
    analyze_payload,
)

DEFAULT_SINCE_DAYS = 14.0
_ANALYZE_SCHEMA = "loopmath.analyze/1"
_ADAPT_SCHEMA = "loopmath.adapt/1"  # under --json, what an ADE adapter wrote
_GRAPH_SCHEMA = "loopmath.graph/1"  # under --json, what `adapters graph` wrote


def _counted_noun(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def analyze(args: argparse.Namespace) -> int:
    """Read native logs and/or OCP, then build the cost surface and report."""
    from loopmath import ingest, price as price_mod
    from loopmath.ingest.ocp import OCPError, read_document, records_from_ocp

    from . import grade as grade_mod
    from . import surface as surface_mod
    from .ocp_analysis import coverage_from_records
    from .report import terminal

    t0 = time.time()
    ocp_paths = list(args.ocp or [])
    ocp_records: list[dict] = []
    try:
        for path in ocp_paths:
            ocp_records.extend(records_from_ocp(read_document(path)))
    except OCPError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Supplying only --ocp is deliberately bounded and must not also scan the
    # machine's default log roots.  An explicit --logs opts into a mixed run.
    use_native = not ocp_paths or args.logs is not None
    since = None if args.all else args.since
    if args.logs is not None:
        # An explicit --logs path is a deliberate, bounded choice; do not also
        # narrow it by mtime behind the user's back.
        since = None

    def _progress(harness: str, i: int, n: int) -> None:
        if not args.quiet and n:
            print(f"  parsing {harness}: {i}/{n}", end="\r", file=sys.stderr)

    records: list[dict] = []
    diag: dict = {}
    coverage: dict = {}
    price_lines: list[str] = []
    native_coverage: dict = {}
    if use_native:
        found = ingest._discovery_manifest(
            ingest.discover(args.logs, since_days=since)
        )
        n_found = len(found)
        print(
            f"scan snapshot: {_scan_snapshot_id(found, limit=args.limit)}",
            file=sys.stderr,
        )
        if not args.quiet:
            print(f"scanning {_counted_noun(n_found, 'session file')} ...", file=sys.stderr)

        records, diag = ingest.parse_all(
            args.logs,
            limit=args.limit,
            use_cache=not args.no_cache,
            progress=_progress,
            since_days=since,
            discovered=found,
        )
        if not args.quiet:
            print(" " * 60, end="\r", file=sys.stderr)
        diag["since_days"] = since
        if since is not None:
            # SPEC section 0: exclusions print, never hide. A default time window
            # silently drops most of the local estate, so count what it dropped and
            # let beat 1 say so. One extra directory listing, no extra parsing.
            every = ingest.discover(args.logs, since_days=None)
            diag["files_outside_window"] = max(0, sum(len(v) for v in every.values()) - n_found)
        diag["logs"] = str(args.logs) if args.logs else "default local log roots"
        diag["parse_seconds"] = round(time.time() - t0, 2)

        records, native_coverage = grade_mod.grade_all(records)
        table = price_mod.load_prices(args.prices)
        records, price_warnings = price_mod.price_all(records, table)
        price_lines.extend(price_mod.warning_lines(price_warnings, table))

    if ocp_paths:
        records.extend(ocp_records)
        diag["ocp_documents"] = len(ocp_paths)
        diag["ocp_attempts"] = len(ocp_records)
        coverage = coverage_from_records(records)
        if native_coverage:
            coverage["unevaluable_heuristic"] = native_coverage.get("unevaluable_heuristic", 0)
            coverage["n_synthetic_excluded"] = native_coverage.get("n_synthetic_excluded", 0)
            coverage["n_total_parsed"] = coverage["n_total"] + coverage["n_synthetic_excluded"]
        price_lines.append(
            f"OCP costs from {len(ocp_paths)} document(s) were "
            "preserved as supplied; "
            "loopmath did not re-price imported attempts."
        )
    else:
        coverage = native_coverage

    df = surface_mod.build_frame(records)
    result = surface_mod.cost_surface(
        df,
        cost_col=surface_mod.COST_TOKENS if args.tokens else surface_mod.COST_DOLLARS,
        min_n=args.min_n,
        n_boot=args.boot,
        seed=args.seed,
        ci=args.ci,
    )
    result["min_n"] = args.min_n
    result["ratio_pair"] = _extremes_ratio(df, result, price_mod)

    if getattr(args, "json", False):
        from loopmath.output import emit_json

        grading = list(grade_mod.grading_report(records, coverage)) if args.grading else None
        emit_json(_ANALYZE_SCHEMA, {"ok": True, **analyze_payload(
            result, diag=diag, coverage=coverage, price_lines=price_lines, grading=grading,
            walkdown=surface_mod.walkdown(result))})
        if not args.quiet:
            print(f"ran in {time.time() - t0:.1f} s", file=sys.stderr)
        return 0

    print(
        terminal.render(
            ingest_diag=diag,
            coverage=coverage,
            coverage_line=grade_mod.coverage_line(coverage),
            surface=result,
            walkdown_line=surface_mod.walkdown_line(result),
            price_warnings=price_lines,
        )
    )

    if args.grading:
        print()
        for line in grade_mod.grading_report(records, coverage):
            print(line)

    if not args.quiet:
        # cache_hits counts session FILES served from the cache, and a file may
        # yield one record or none, so it must not be printed against the record
        # count: that produced lines like "4,389 of 4,387 runs from cache".
        if use_native:
            files_seen = (diag.get("files_seen") or {}).get("total", 0)
            print(
                f"\nran in {time.time() - t0:.1f} s "
                f"({diag.get('cache_hits', 0)} of "
                f"{_counted_noun(files_seen, 'session file')} from cache)",
                file=sys.stderr,
            )
        else:
            print(
                f"\nran in {time.time() - t0:.1f} s "
                f"({_counted_noun(len(ocp_records), 'attempt')} from "
                f"{len(ocp_paths)} OCP document(s))",
                file=sys.stderr,
            )
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def adapt_verb(args: argparse.Namespace) -> int:
    """Run one registered ADE adapter and serialize its OCP v0.2 document, or one of the run importers."""
    import json
    from pathlib import Path

    if args.name in ("harness2", "harness-runs", "plugin-eval", "openevolve", "shinkaevolve"):  # run importers
        from .runs import adapt_runs

        return adapt_runs(args)
    if args.privacy == "full":
        print(f"error: adapt {args.name}: --privacy full applies to adapt harness2 only", file=sys.stderr)
        return 2
    if args.path:
        args.store.append(args.path)
    from .adapters import Selection, UnknownAdapterError, lookup

    out_path = None
    if args.out:
        out_path, err = _resolve_out(args.out, "out.ocp.json")
        if err:
            print(err, file=sys.stderr)
            return 2

    try:
        adapter_type = lookup(args.name)
    except UnknownAdapterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    selection = Selection(
        stores=tuple(Path(value).expanduser() for value in args.store),
        session_ids=tuple(args.session),
        workspaces=tuple(args.workspace),
        since=args.since,
        until=args.until,
        limit=args.limit,
    )
    from .adapter_host import default_adapter_services

    adapter = adapter_type()
    adapter.configure_services(default_adapter_services())
    try:
        doc = adapter.emit(selection)
    except (OSError, ValueError) as exc:  # a store path it cannot read: say so, no traceback
        print(f"error: adapt {args.name}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(doc, dict):
        raise TypeError(f"adapter {args.name!r} emit() must return a dict")
    if not doc.get("nodes") and not doc.get("attempts") and not doc.get("events"):  # atrium emits events only
        where = ", ".join(str(p) for p in selection.stores) if selection.stores else "its default location"
        print(f"error: adapt {args.name} found no sessions in {where}; nothing written. Point --store at the "
              f"{args.name} data, or widen --since, --until, --session and --workspace", file=sys.stderr)
        return 1
    from loopmath.ocp import version_at_least

    if not version_at_least(doc, "0.2"):
        raise ValueError(f"adapter {args.name!r} emitted OCP {doc.get('ocp')!r}, expected '0.2' or later")
    text = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"

    if out_path is None and not getattr(args, "json", False):
        sys.stdout.write(text)
    elif out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"wrote {out_path} (OCP v0.2)", file=sys.stderr)
    if getattr(args, "json", False):  # one result object; the document goes in it when no file is named
        from loopmath.output import emit_json

        where = {"out": str(out_path)} if out_path is not None else {"out": None, "document": doc}
        emit_json(_ADAPT_SCHEMA, {"ok": True, "adapter": args.name, **where})
    return 0


def graph_verb(args: argparse.Namespace) -> int:
    """discover -> parse -> grade -> price -> extract the workflow graph -> emit.

    `--format ocp` is the extractor's native output (OCP v0.3, spec section 5);
    `json` is the internal `dagr_graph` form; `dot` is Graphviz; `run` is the
    herdr-dagr contract v3 run file built from the OCP document; `html` is the
    self-contained interactive visualizer. Everything the
    pipeline excluded (files skipped, cut by `--limit` or the time window,
    records ungraded or unpriced) and everything the extractor could not place
    is counted in the graph's meta, which every format carries; `--verbose`
    prints every counter on stderr, and by default only a summary prints.
    `--quiet` silences progress only.
    """
    import json

    from loopmath import ingest, price as price_mod
    from loopmath.graph import extract, sanitize, to_ocp
    from loopmath.graph.ocp import EXT_KEY, RUN_EXT_KEY
    from loopmath.ingest.ocp import OCPError, from_ocp, read_document

    from . import grade as grade_mod
    from .graph.render import to_dot
    from .ocp_analysis import merge_graphs

    t0 = time.time()
    since = None if args.all else args.since
    if args.logs is not None:
        since = None

    out_path = None
    if args.out:
        out_path, err = _resolve_out(args.out, _OUT_EXAMPLES.get(args.format, "out.json"))
        if err:
            print(err, file=sys.stderr)
            return 2

    # The count rewrites itself with \r, so it only goes to a terminal; in a
    # log or a pipe it would run into the next line (dogfood).
    live = not args.quiet and sys.stderr.isatty()

    def _progress(harness: str, i: int, n: int) -> None:
        if live and n:
            print(f"  parsing {harness}: {i}/{n}", end="\r", file=sys.stderr)

    graphs = []
    ocp_attempt_count = 0
    try:
        for path in args.ocp:
            document = read_document(path)
            graphs.append(from_ocp(document))
            attempts = document.get("attempts")
            if isinstance(attempts, list):
                ocp_attempt_count += len(attempts)
    except OCPError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    records: list[dict] = []
    diag: dict = {}
    native_graph = None
    found = ()
    if args.workspace:
        found = ingest._discovery_manifest(
            ingest.discover(args.logs, since_days=since)
        )
        print(
            f"scan snapshot: {_scan_snapshot_id(found, limit=args.limit)}",
            file=sys.stderr,
        )
        records, diag = ingest.parse_all(
            args.logs,
            limit=args.limit,
            use_cache=not args.no_cache,
            progress=_progress,
            since_days=since,
            discovered=found,
        )
        if live:
            print(" " * 60, end="\r", file=sys.stderr)
        files_outside_window = 0
        if since is not None:
            # The time window drops files before parsing; count them like `analyze` does.
            in_window = len(found)
            every = sum(
                len(v) for v in ingest.discover(args.logs, since_days=None).values()
            )
            files_outside_window = max(0, every - in_window)
        records, coverage = grade_mod.grade_all(records)
        table = price_mod.load_prices(args.prices)
        records, price_warnings = price_mod.price_all(records, table)

        native_graph = extract(records, workspaces=list(args.workspace))
        native_graph.meta.update(
            _pipeline_counters(
                diag,
                coverage,
                price_warnings,
                since=since,
                limit=args.limit,
                files_outside_window=files_outside_window,
            )
        )
        if records and not native_graph.nodes:
            print(
                sanitize(_empty_graph_error(records, list(args.workspace))),
                file=sys.stderr,
            )
            return 1
        graphs.insert(0, native_graph)
    try:
        g = merge_graphs(graphs)
    except OCPError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    emitter: dict = {}
    if args.format == "ocp":
        doc = to_ocp(g, producer=None, privacy=args.privacy)
        emitter = doc["ext"][EXT_KEY]["emitter"]
        text = json.dumps(doc, indent=1, sort_keys=False) + "\n"
    elif args.format == "run":
        from .graph.runfile import codex_thread_files, read_finish_markers, to_runfile

        doc = to_ocp(g, producer=None, privacy=args.privacy)
        # A session-level clean-finish marker in the harness log (read from the
        # last file of a resumed codex thread) plus the record's grading signals
        # decide done against settled_unverified; a session without either is
        # unknown, never clean.
        if native_graph is not None and any(
            n.harness == "codex" for n in native_graph.nodes
        ):
            thread_files = codex_thread_files(ingest._manifest_paths(found, "codex"))
        else:
            thread_files = {}
        finish = read_finish_markers(g, session_files=thread_files)
        signals = {
            str(r["run_id"]): r.get("_signals")
            for r in records
            if isinstance(r, dict) and r.get("run_id")
        }
        run_doc = to_runfile(g, ocp=doc, signals=signals, finish=finish)
        run_ext = run_doc["ext"][RUN_EXT_KEY]
        emitter = {
            **doc["ext"][EXT_KEY]["emitter"],
            **{f"run.{k}": v for k, v in run_ext["exporter"].items()},
        }
        for harness, slot in run_ext["harnesses_without_finish_marker"].items():
            emitter[f"run.sessions_without_finish_marker.{harness}"] = (
                f"{slot['sessions']} ({slot['reason']})"
            )
        text = json.dumps(run_doc, indent=1, sort_keys=False, ensure_ascii=False) + "\n"
    elif args.format == "html":
        from .graph.html_render import to_html

        text = to_html(g)
    elif args.format == "json":
        text = json.dumps(g.to_dict(), indent=1) + "\n"
    else:
        text = to_dot(g)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    elif getattr(args, "json", False):  # one result object; the document goes in it when no file is named
        from loopmath.output import emit_json

        body = {"document": json.loads(text)} if args.format in ("ocp", "json", "run") else {"text": text}
        emit_json(_GRAPH_SCHEMA, {"ok": True, "format": args.format, "out": None, **body})
    else:
        sys.stdout.write(text)

    ws = (
        ", ".join(args.workspace)
        if args.workspace
        else ", ".join(str(path) for path in args.ocp)
    )
    window = (
        "every log file"
        if since is None
        else f"log files modified in the last {since:g} days"
    )
    m = g.meta
    native_meta = native_graph.meta if native_graph is not None else {}

    def say(line: str) -> None:
        # Every summary line passes the emitter's vocabulary choke point (spec section 0, rule 4).
        print(sanitize(line), file=sys.stderr)

    def n(key: str) -> str:
        # A number the stage did not report prints as unknown, never as 0.
        v = m.get(key)
        return "unknown" if v is None else str(v)

    source_count = len(records) + ocp_attempt_count
    source_note = (
        f"{len(args.ocp)} OCP document(s)" if not args.workspace else window
    )
    say(
        f"graph of {ws}: {n('n_nodes')} nodes, {len(g.edges)} edges, "
        f"{n('n_artifacts')} artifacts from {source_count} records ({source_note})"
    )
    if native_graph is not None:

        def nn(key: str) -> str:
            value = native_meta.get(key)
            return "unknown" if value is None else str(value)

        say(
            f"  read {nn('ingest_files_seen')} session files: "
            f"{nn('ingest_files_skipped')} skipped, "
            f"{nn('ingest_files_omitted_by_limit')} omitted by --limit, "
            f"{nn('ingest_files_outside_window')} outside the time window"
        )
        say(
            f"  graded {nn('grading_records_graded')} of "
            f"{nn('grading_records_total')} records: {nn('grading_ungraded')} "
            f"ungraded, {nn('grading_synthetic_excluded')} zero-token synthetic "
            "sessions excluded"
        )
        say(
            f"  priced: {nn('pricing_unpriced_runs')} records unpriced, "
            f"{nn('pricing_todo_priced_runs')} priced from placeholder rates"
        )
    if args.ocp:
        say(
            f"  imported {len(args.ocp)} OCP document(s); "
            "costs and evidence tiers kept as supplied"
        )
    counters: list[str] = []
    for key in sorted(m):
        value = m[key]
        if key.endswith("_reason"):
            continue
        if value is None and f"{key}_reason" in m:
            counters.append(f"  {key}: unknown ({m[f'{key}_reason']})")
        elif (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value
            and key not in _GRAPH_META_TOTALS
        ):
            counters.append(f"  {key}: {value}")
    for key in sorted(emitter):
        # The run exporter is a full honesty ledger: print every one of its
        # counters, including zero, so a collision class is never silent.
        if emitter[key] or (args.format == "run" and key.startswith("run.")):
            counters.append(f"  emitter.{key}: {emitter[key]}")
    # The counters are for whoever debugs the extractor; every format carries them in its meta.
    if getattr(args, "verbose", False):
        for line in counters:
            say(line)
    elif counters:
        say(f"  {len(counters)} more counts of what was skipped or could not be placed: add --verbose")
    if out_path is not None:
        say(f"wrote {out_path} ({args.format}) in {time.time() - t0:.1f} s")
        if getattr(args, "json", False):
            from loopmath.output import emit_json

            emit_json(_GRAPH_SCHEMA, {"ok": True, "format": args.format, "out": str(out_path)})
    return 0
