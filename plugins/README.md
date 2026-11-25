# Plugins

A plugin is a Python package of its own. Once it is installed beside loopmath, its commands are there. loopmath works
the same with no plugin.

```
loopmath self plugins list            which plugins are installed, what each adds, and which there are
loopmath self plugins add harness     print the command that installs one; loopmath installs nothing itself
```

A plugin runs inside loopmath, with all that you may do. Install only what you trust.

## loopmath's own

| Name | Package | For |
|---|---|---|
| `adapters` | `loopmath-adapters` | read the logs of other tools |
| `harness` | `loopmath-harness` | tune a harness |
| `ocp-old` | `loopmath-ocp-old` | read OCP 0.1 and 0.2 |
| `research` | `loopmath-research` | the older fits, and the tools that build the shipped priors |

None of them is published yet. Until one is, `self plugins add` says so and prints no command. The table in the code,
with a mark for what is published, is `loopmath.plugin.KNOWN`.

## How to write one

`sample/` is a whole plugin. Copy it.

**1. Name a function in the project file.** The group is `loopmath.plugins`. The name before the `=` is the plugin's own.

```toml
[project.entry-points."loopmath.plugins"]
sample = "loopmath_sample:join"
```

**2. Add what you have.** The function is called once, with the host.

```python
def join(host):
    """What the entry point names. It is called once, with the host."""
    host.add_command("record", "count", count)
    host.add_generator("sample", Switch)
    host.add_adapter("sample", Lines)
```

| Call | Adds |
|---|---|
| `host.add_command(group, name, add)` | the command `loopmath GROUP NAME`. A group that loopmath does not have is made |
| `host.add_generator(name, factory)` | a way to propose candidates. `factory()` gives a `Generator`, see `loopmath.contracts.interfaces` |
| `host.add_adapter(name, factory)` | a reader of another tool's logs. loopmath keeps it and calls none, so what it can do is yours to say |

A name starts with a lower case letter; lower case letters, digits and single hyphens follow. A name that you gave
already raises `ValueError`. The host is your plugin's own and does not show what others added. What you added is taken
when your function ends without an error.

**3. Write the command.** `add` gets the command's own `argparse` parser and gives the function to run. The first line
of its docstring is the help. `--json`, `--home` and `--log` are there already; do not add them.

```python
def count(parser):
    """say how many lines of each kind the log has"""
    parser.add_argument("--kind", metavar="KIND", help="only the lines of this kind")
    return run_count


def run_count(args, app):
    from loopmath.cmd.common import emit
    from loopmath.contracts.lines import kind_of

    kinds = [kind_of(line) for line in app.log.read([args.kind] if args.kind else None)]
    counts = {kind: kinds.count(kind) for kind in sorted(set(kinds))}
    text = "\n".join(f"{kind} {n}" for kind, n in counts.items()) or "no lines"
    return emit(args, {"schema": "sample.count/1", "counts": counts}, text)
```

The function to run gets the options and the application, and gives an exit code. `emit` prints the text, or with
`--json` the object, and gives 0. `raise loopmath.cmd.common.Stop(message)` ends the command with an error and exit 1.

`join` and `add` are each called once in a process, whatever loads the plugins and in whatever order. What they print
goes to standard error, or nowhere when that is closed. What your command prints when it runs goes where it says.

**Import inside the function that runs.** Every command of loopmath loads every plugin, so a slow import slows them all.

## What goes wrong

A plugin never breaks a command of loopmath. Each of these is one line on standard error, and the rest works:

| What | Then |
|---|---|
| The package is not there, or it raises when it is loaded | nothing of that plugin is used |
| Two plugins have one name | the first one on Python's path is used |
| Two plugins add one thing under one name | the second plugin, by its name, is not used |
| `add` raises, or gives no function | that command says so when it is run; the plugin's other commands work |
| loopmath has a command of that name | loopmath's own is used |
| The group is a command that takes a word of its own | the plugin's command is not added |

## Testing one

Nothing has to be installed. Give the plugin to an application and run a command on it:

```python
from importlib.metadata import EntryPoint

from loopmath.app import build
from loopmath.plugin import load_plugins

points = [EntryPoint("sample", "loopmath_sample:join", "loopmath.plugins")]
app = build({"plugins": lambda: load_plugins(points)}, home="a scratch folder")
assert not app.plugins.warnings
```

`loopmath.contracts.testing.GeneratorContract` tests a generator.
