"""The plugin's tests run on loopmath's own test set-up, its `tests/conftest.py`: one scratch root folder and cache for
the session, no colour, no daily update check. The plugin's package is first on the path, as an installed one is."""

import importlib.util
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
REPO = PLUGIN.parents[1]
sys.path.insert(0, str(PLUGIN / "src"))
sys.path.append(str(REPO / "tests"))  # loopmath's test helpers, after this folder so that its names win

_spec = importlib.util.spec_from_file_location("loopmath_tests_conftest", REPO / "tests" / "conftest.py")
_core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _core
_spec.loader.exec_module(_core)
globals().update({name: value for name, value in vars(_core).items() if not name.startswith("__")})
