"""The plugin's tests run on loopmath's own test set-up, its `tests/conftest.py`: one scratch root folder and cache for
the session, no colour, no daily update check. The plugin's package is first on the path, as an installed one is, and
so is the research plugin it needs (analyze's cost surface uses the E0 estimators). loopmath's test folder comes after
this one: its helpers by name, and the repository for `tests.<module>` imports."""

import importlib.util
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
REPO = PLUGIN.parents[1]
sys.path.insert(0, str(REPO / "plugins" / "research" / "src"))
sys.path.insert(0, str(PLUGIN / "src"))
sys.path.append(str(REPO / "tests"))  # loopmath's test helpers, after this folder so that its names win
sys.path.append(str(REPO))

_spec = importlib.util.spec_from_file_location("loopmath_tests_conftest", REPO / "tests" / "conftest.py")
_core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _core
_spec.loader.exec_module(_core)
globals().update({name: value for name, value in vars(_core).items() if not name.startswith("__")})

_HERE = "plugins/adapters/tests/"


def pytest_collection_modifyitems(config, items):
    """loopmath's own rules, and the same rules for the tests that moved here, under the names they had in loopmath's
    test folder: a test that needs a part of the private tree skips without it, and a test pinned to a page of 0.4
    (tests/old_pages.py) is expected to fail."""
    import os

    import old_pages
    import pytest

    _core.pytest_collection_modifyitems(config, items)
    for item in items:
        if not item.nodeid.startswith(_HERE):
            continue
        was = "tests/" + item.nodeid[len(_HERE):]
        for prefix, need in _core.NEEDS_PRIVATE_PATH.items():
            if was.startswith(prefix) and not os.path.exists(os.path.join(_core._ROOT, need)):
                item.add_marker(pytest.mark.skip(reason=f"needs {need}, which the public tree leaves out"))
        if old_pages.pins(was):
            item.add_marker(pytest.mark.xfail(reason=old_pages.REASON, strict=False))
