"""Who may import whom."""

import ast
from pathlib import Path

import pytest

import loopmath

ROOT = Path(loopmath.__file__).parent
STATIONS = ("log", "logstore", "experiment", "score", "engines", "decide", "describe", "prior", "generate", "route",
            "ui", "selfcmd", "plugin", "errors")
OLD = ("cli", "cli_graph", "cli_registry", "cli_support", "update")  # today's command line


def imports(path):
    """The loopmath modules a file imports, without the leading `loopmath.`."""
    package = ["loopmath", *path.relative_to(ROOT).parts[:-1]]
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            found = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            whole = ".".join([*base, *([node.module] if node.module else [])])
            found = [whole] if node.module else [f"{whole}.{a.name}" for a in node.names]
            if whole == "loopmath":
                found = [f"loopmath.{a.name}" for a in node.names]
        else:
            continue
        for name in found:
            if name == "loopmath" or name.startswith("loopmath."):
                yield name.partition(".")[2]


def within(name, allowed):
    return any(name == a or name.startswith(f"{a}.") for a in allowed)


def folder(name):
    """The files of a new folder. A file or folder of today under the same name is not ours."""
    path = ROOT / name
    return sorted(path.rglob("*.py")) if path.is_dir() else []


def bad_imports(files, refused):
    """Each import of a file that `refused(file, module)` refuses."""
    return [f"{path.relative_to(ROOT)}: {used}" for path in files for used in imports(path) if refused(path, used)]


@pytest.mark.parametrize("name", STATIONS)
def test_a_station_imports_no_other_station(name):
    others = [s for s in STATIONS if s != name]
    bad = bad_imports(folder(name), lambda _, used: within(used, (*others, "app", "cmd", "kit", *OLD)) or
                      used.endswith(".commands"))
    assert not bad, "\n".join(bad)


def test_the_contracts_import_no_station():
    def refused(path, used):
        more = () if path.name == "testing.py" else ("app",)  # the test classes drive an application
        return within(used, (*STATIONS, "cmd", "kit", *OLD, *more))

    bad = bad_imports(folder("contracts"), refused)
    assert not bad, "\n".join(bad)


def test_the_kit_and_the_command_line_import_no_station():
    """One module of today is carried by the command line itself: after a command its entry point asks `update`
    whether a newer loopmath is out."""
    for name, more, carried in (("kit", (), ()), ("cmd", ("kit",), ("update",))):
        skeleton = [p for p in folder(name) if name == "kit" or p.parent == ROOT / name or p.name == "__init__.py"]
        refused = (*STATIONS, *more, *(old for old in OLD if old not in carried))
        bad = bad_imports(skeleton, lambda _, used: within(used, refused))
        assert not bad, "\n".join(bad)


def test_a_command_imports_one_station_at_most():
    for path in folder("cmd"):
        used = {s for s in STATIONS for name in imports(path) if within(name, (s,))}
        assert len(used) <= 1, f"{path.relative_to(ROOT)}: {sorted(used)}"


def test_the_code_of_today_imports_nothing_new():
    """The package entry point loads the command line. Carried modules still work without the new folders."""
    new = {*STATIONS, "contracts", "app", "cmd", "kit"}
    entry = ROOT / "__main__.py"
    assert list(imports(entry)) == ["cmd"]
    files = [p for p in sorted(ROOT.rglob("*.py"))
             if p != entry and p.relative_to(ROOT).parts[0].removesuffix(".py") not in new]
    assert len(files) > 100
    bad = bad_imports(files, lambda _, used: within(used, ("contracts", "app", "cmd", "kit")))
    assert not bad, "\n".join(bad)


def test_app_imports_the_contracts_and_stations():
    for used in imports(ROOT / "app.py"):
        assert within(used, ("contracts", *STATIONS)), used


def test_the_test_finds_an_import():
    found = set(imports(ROOT / "contracts" / "state.py"))
    assert {"contracts.canon", "contracts.experiment", "contracts.lines"} <= found
    assert "contracts.readings" in found or "contracts" in found
    assert "contracts.fakes" in set(imports(ROOT / "app.py")) or "contracts" in set(imports(ROOT / "app.py"))


@pytest.mark.parametrize("name", STATIONS)
def test_no_folder_of_today_has_the_name_of_a_station(name):
    """Else a station would be written into a folder that is there for something else."""
    path = ROOT / name
    assert not path.exists() or (path / "__init__.py").is_file()


def test_every_module_imports_on_its_own():
    import importlib

    for path in folder("contracts") + folder("cmd") + folder("kit"):
        name = ".".join(["loopmath", *path.relative_to(ROOT).with_suffix("").parts])
        if not name.endswith(("__main__",)):
            importlib.import_module(name.removesuffix(".__init__"))
