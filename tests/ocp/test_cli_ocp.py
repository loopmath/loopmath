"""`loopmath ocp validate` (spec 02 section 7). `ocp migrate` left with plugin ocp-old, and its tests with it."""

from __future__ import annotations


from ._common import ROOT, V03_EXAMPLES


def _env():
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env
