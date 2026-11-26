"""The handler of `loopmath research prior-build` (until the research plugin, the hidden `loopmath prior build`).

`research prior-build --out DIR [--sweep-dir P ...] [--e0-corpus P] [--rq1-dir P] [--lanes-dir P]`
rebuilds the shipped bundle from our sources. The inputs are read only; each
is its flag, else `LOOPMATH_SWEEP_DIR`, `LOOPMATH_E0_CORPUS`,
`LOOPMATH_PRIOR_RQ1` or `LOOPMATH_PRIOR_LANES`, and there is no default folder.
`--sweep-dir` is repeatable, one results folder per sweep batch;
`LOOPMATH_SWEEP_DIR` stays one folder, since `research fit` reads it too.
`LOOPMATH_PRIOR_SOURCES` (comma list) limits the sources, and
`LOOPMATH_PRIOR_SALT` fixes the repo-hash salt for a reproducible build. A
missing input is an error, never a silently smaller bundle.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from loopmath.output import EXIT_NOT_FOUND, EXIT_OK, emit_json, fail


def _selected() -> list[str]:
    from .build import RUNNERS

    raw = os.environ.get("LOOPMATH_PRIOR_SOURCES", "")
    names = [s.strip() for s in raw.split(",") if s.strip()] or list(RUNNERS)
    unknown = [n for n in names if n not in RUNNERS]
    if unknown:
        raise ValueError(f"unknown prior source(s): {', '.join(unknown)}; known: {', '.join(RUNNERS)}")
    return names


def build(args: argparse.Namespace) -> int:
    from .build import RUNNERS, BundleError, build_bundle
    from .registry import ENV_INPUTS, INPUT_FLAGS, LANES, SWEEP, E0, RQ1, MissingInput, input_path

    try:
        names = _selected()
    except ValueError as exc:
        return fail(str(exc))
    if not args.out:  # never the installed package's bundle folder by default
        return fail("research prior-build needs --out DIR, the folder to write the new bundle to")
    out_dir = Path(args.out).expanduser()
    flags = {SWEEP: getattr(args, "sweep_dir", None), E0: getattr(args, "e0_corpus", None),
             RQ1: getattr(args, "rq1_dir", None), LANES: getattr(args, "lanes_dir", None)}
    results = []
    try:
        for name in names:
            given = flags.get(name)
            try:
                paths = [input_path(name, g) for g in (given if isinstance(given, list) else [given])]
            except MissingInput as exc:
                return fail(f"{exc}, or leave {name} out of LOOPMATH_PRIOR_SOURCES")
            for path in paths:
                if not path.exists():
                    return fail(f"input for {name} not found at {path}; pass {INPUT_FLAGS[name]} PATH or set "
                                f"{ENV_INPUTS[name]}, or leave {name} out of LOOPMATH_PRIOR_SOURCES", EXIT_NOT_FOUND)
                print(f"converting {name} from {path}", file=sys.stderr)
            results.append(RUNNERS[name](paths if name == SWEEP else paths[0]))
        manifest = build_bundle(out_dir, results, salt=os.environ.get("LOOPMATH_PRIOR_SALT") or None)
    except BundleError as exc:
        return fail(f"bundle not written: {exc}")
    if args.json:
        emit_json("loopmath.prior.build/1", {"ok": True, "out": str(out_dir), "manifest": manifest})
        return EXIT_OK
    print(f"wrote {out_dir} ({manifest['size_bytes'] / 1e6:.2f} MB of {manifest['size_cap_bytes'] / 1e6:.0f} MB)")
    for name, entry in manifest["sources"].items():
        v = entry["validation"]
        print(f"  {name:<13} {entry['runs']:>5} runs  {entry['bytes'] / 1e3:>7.0f} kB  "
              f"errors {v['errors']}, warnings {v['warnings']}")
    return EXIT_OK
