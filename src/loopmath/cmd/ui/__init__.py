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


def where(app: Any, page: str) -> tuple[Path, str]:
    """The folder and the name, without `.html`, of a page `--out` does not name: `views/PAGE-TIME` under the root
    folder. The page takes the next number when the name is taken, as late as it is written."""
    from ..common import Stop

    if app.home is None:
        raise Stop("name the file of the page with --out", hint="there is no root folder to put it in")
    return Path(app.home) / "views", f"{page}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"


def show(args: argparse.Namespace, app: Any, page: str, data: Any, html: str) -> int:
    """Write a page, and print its path, or with `--json` the object that holds its data. `--out` names the file;
    else the page goes under a name no other file has, and never over another file."""
    from ...output import EXIT_OK
    from ...views.common import write_new_page, write_page
    from ..common import emit

    if getattr(args, "out", None):
        path = write_page(Path(args.out).expanduser(), html, json_mode=args.json)
    else:
        path = write_new_page(*where(app, page), html, json_mode=args.json)
    if args.json:
        return emit(args, {"schema": SCHEMA, "page": page, "path": str(path), "data": data}, "")
    return EXIT_OK
