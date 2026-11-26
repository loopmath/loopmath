"""The commands of `loopmath ui`: pages for people. A page shows and never decides.

A page command writes one HTML file and prints its path. With `--json` it prints one object, `loopmath.ui/1`: the
page, the file, and the data the page holds; the path goes to standard error then. `ui builder` serves its page on
127.0.0.1 until it is stopped.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Any

SCHEMA = "loopmath.ui/1"


def options(parser: argparse.ArgumentParser, experiment: str) -> None:
    """The options of a page command: where to write it, and the experiment it is about."""
    parser.add_argument("--out", metavar="FILE",
                        help="write the page to this file (default: views/PAGE-TIME.html under the root folder)")
    parser.add_argument("--experiment", metavar="ID", help=experiment)


def where(args: argparse.Namespace, app: Any, page: str) -> Path:
    """The file of a page: the one `--out` names, else a new one under the root folder."""
    from ..common import Stop

    if getattr(args, "out", None):
        return Path(args.out).expanduser()
    if app.home is None:
        raise Stop("name the file of the page with --out", hint="there is no root folder to put it in")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(app.home) / "views"
    path, n = folder / f"{page}-{stamp}.html", 1
    while path.exists():  # a second page in the same second does not take the place of the first
        n += 1
        path = folder / f"{page}-{stamp}-{n}.html"
    return path


def show(args: argparse.Namespace, app: Any, page: str, data: Any, html: str) -> int:
    """Write a page, and print its path, or with `--json` the object that holds its data."""
    from ...output import EXIT_OK
    from ...views.common import write_page
    from ..common import emit

    path = write_page(where(args, app, page), html, json_mode=args.json)
    if args.json:
        return emit(args, {"schema": SCHEMA, "page": page, "path": str(path), "data": data}, "")
    return EXIT_OK
