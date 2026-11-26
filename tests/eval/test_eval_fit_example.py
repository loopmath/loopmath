"""The example at the top of `loopmath.eval.fit`, run as written on a copy of the small study."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

from loopmath.cmd import main
from loopmath.eval import fit as FT

STUDY = Path(__file__).resolve().parent / "data" / "study-small"


def test_the_example_imports_the_folder_then_fits_it(tmp_path, capsys):
    folder = tmp_path / "study"
    shutil.copytree(STUDY, folder)
    lines = [ln.strip() for ln in FT.__doc__.splitlines() if ln.startswith("    loopmath ")]
    assert lines and lines[-1].startswith("loopmath score fit ")
    for line in lines:
        argv = shlex.split(line.replace("FOLDER", str(folder)).replace("NAME", "sample"))[1:]
        if argv[:2] == ["score", "fit"]:
            argv.append("--check-only")  # the identification report, no engine run
        code = main([*argv, "--home", str(tmp_path / "home")])
        assert code == 0, (line, capsys.readouterr().err)
    assert not (folder / "fit.json").exists()
