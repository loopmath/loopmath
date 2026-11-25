"""The application: one implementation of every interface of `loopmath.contracts.interfaces`, put together."""

from __future__ import annotations

import inspect
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# How to make the real one of each interface. A line is added here when a station is merged.
REAL: dict[str, Callable[..., Any]] = {}

# What a factory of each interface is called with.
#   log           (folders) -> Log. It writes to the first folder and only reads the others
#   store         (home) -> Store. `home` is the root folder, or None
#   engine        it is itself the EngineFactory: (experiment, design, statements, prices) -> Engine
#   prior_source  (log, home) -> PriorSource. `home` is the root folder, or None
#   live_belief   (app) -> LiveBelief, made when it is asked for
#   everything    (app) -> the Engine of everything that the log holds, made when it is asked for, or None
#   plugins       () -> PluginHost
#   the others    () -> the station
INTERFACES = ("log", "store", "scorer", "designer", "engine", "live_belief", "everything", "policy", "describer",
              "generator", "prior_source", "plugins")


class NotReal(ValueError):
    """There is no real implementation of an interface yet."""


class BadConfig(ValueError):
    """The config file in the root folder cannot be used."""


def _log_in_config(home: Path) -> Any:
    """What `config.toml` in the root folder holds under `[log]`, or None."""
    path = home / "config.toml"
    try:
        return tomllib.loads(path.read_text("utf-8")).get("log")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise BadConfig(f"{path}: {exc}") from None


def folders_in_config(home: Path) -> tuple[Path, ...]:
    """The folders of the log that `config.toml` in the root folder names, as `folders` under `[log]`. A path that is not
    absolute starts at the root folder."""
    held = _log_in_config(home)
    named = held.get("folders", []) if isinstance(held, dict) else [] if held is None else None
    if not isinstance(named, list) or not all(isinstance(x, str) and x for x in named):
        raise BadConfig(f"{home / 'config.toml'}: [log] folders must be a list of folders")
    return tuple(home / Path(x).expanduser() for x in named)


def writer_in_config(home: Path) -> str | None:
    """The name of this machine's file of lines that `config.toml` in the root folder gives, as `writer` under `[log]`.
    It holds wherever the folders of the log are."""
    held = _log_in_config(home)
    name = held.get("writer") if isinstance(held, dict) else None
    if name is not None and not (isinstance(name, str) and name.strip()):
        raise BadConfig(f"{home / 'config.toml'}: [log] writer must be a name")
    return name


def _fakes() -> dict[str, Callable[..., Any]]:
    from .contracts import fakes

    return {"log": fakes.FakeLog, "store": fakes.FakeStore, "scorer": fakes.FakeScorer,
            "designer": fakes.FakeDesigner, "engine": fakes.FakeEngine, "live_belief": lambda app: fakes.FakeLiveBelief(),
            "everything": fakes.no_everything,
            "policy": fakes.FakePolicy, "describer": fakes.FakeDescriber, "generator": fakes.FakeGenerator,
            "prior_source": fakes.FakePriorSource, "plugins": fakes.FakePluginHost}


@dataclass
class App:
    """The application. `home` is the root folder. `logs` are the log's folders, the first one written to and the others
    only read; with none they are those in the config file, else `home/log`. A writer's name in the config file is
    given to the log as `writer`. `prices` is the path of a price table file, or None for the packaged one; it is read
    at every command, and by `prices.load` alone."""

    use: dict[str, Callable[..., Any]]
    home: Path | None = None
    logs: tuple[Path, ...] = ()
    prices: str | Path | None = None
    _made: dict[str, Any] = field(default_factory=dict, repr=False)
    _own: dict[str, str] = field(default_factory=dict, repr=False)  # the names of what was made on the spot

    def _get(self, name: str, *given: Any) -> Any:
        if name not in self._made:
            self._made[name] = self.use[name](*given)
        return self._made[name]

    def folders(self) -> tuple[Path, ...]:
        """The folders of the log. None of them when there is no root folder either."""
        if self.logs or self.home is None:
            return self.logs
        return folders_in_config(self.home) or (self.home / "log",)

    @property
    def log(self) -> Any:
        """The Log."""
        if "log" not in self._made:
            writer = writer_in_config(self.home) if self.home is not None else None
            self._made["log"] = self.use["log"](self.folders(), **({"writer": writer} if writer else {}))
        return self._made["log"]

    @property
    def store(self) -> Any:
        """The Store."""
        return self._get("store", self.home)

    @property
    def scorer(self) -> Any:
        """The Scorer."""
        return self._get("scorer")

    @property
    def designer(self) -> Any:
        """The Designer."""
        return self._get("designer")

    @property
    def engine(self) -> Any:
        """The EngineFactory."""
        return self.use["engine"]

    @property
    def policy(self) -> Any:
        """The Policy."""
        return self._get("policy")

    @property
    def describer(self) -> Any:
        """The Describer."""
        return self._get("describer")

    @property
    def generator(self) -> Any:
        """The Generator."""
        return self._get("generator")

    @property
    def prior_source(self) -> Any:
        """The PriorSource."""
        return self._get("prior_source", self.log, self.home)

    @property
    def plugins(self) -> Any:
        """The PluginHost."""
        return self._get("plugins")

    def live_belief(self) -> Any:
        """A LiveBelief of what the log holds now."""
        return self.use["live_belief"](self)

    def everything(self) -> Any:
        """The Engine of everything that the log holds now, or None where the application has none."""
        return self.use["everything"](self)

    def name_of(self, interface: str) -> str:
        """The name of the implementation of an interface, for the key of a cached answer. A class or a function of a
        module has one; what is made on the spot, such as a lambda, has a name that no other application shares."""
        made = self.use[interface]
        named = isinstance(made, type) or inspect.isfunction(made)
        name = getattr(made, "__qualname__", type(made).__qualname__)
        if not named or "<" in name:
            name += "#" + self._own.setdefault(interface, secrets.token_hex(8))
        return f"{getattr(made, '__module__', '')}.{name}"

    def at(self, home: str | Path | None = None, logs: Sequence[str | Path] = ()) -> "App":
        """The same application on another root folder and other log folders. With neither, it is this one."""
        if home is None and not logs:
            return self
        return App(dict(self.use), Path(home) if home is not None else self.home,
                   tuple(Path(x) for x in logs) or (self.logs if home is None else ()), self.prices, _own=self._own)


def build(use: Mapping[str, Any] | None = None, home: str | Path | None = None, logs: Sequence[str | Path] = (),
          prices: str | Path | None = None) -> App:
    """Put an application together. `use` gives, for an interface, "fake", "real" or a factory. One that is not named is
    real when there is a real one, and fake until then."""
    use = dict(use or {})
    unknown = sorted(set(use) - set(INTERFACES))
    if unknown:
        raise ValueError(f"no interface {', '.join(unknown)}; they are {', '.join(INTERFACES)}")
    fakes, made = _fakes(), {}
    for name in INTERFACES:
        wanted = use.get(name)
        if wanted is None:
            wanted = "real" if name in REAL else "fake"
        if wanted == "real" and name not in REAL:
            raise NotReal(f"there is no real {name} yet")
        made[name] = REAL[name] if wanted == "real" else fakes[name] if wanted == "fake" else wanted
        if not callable(made[name]):
            raise ValueError(f"{name}: \"fake\", \"real\" or a factory, got {wanted!r}")
    return App(made, Path(home) if home is not None else None, tuple(Path(x) for x in logs), prices)


# The real stations, each added when its lane was merged (plans/02-thin-path.md section 6.4). They stand at the
# end of the module, so that a station may import this one. Each of them imports the contracts and little else.
from .decide import Policy  # noqa: E402
from .describe import FullDescriber  # noqa: E402
from .engines.frontier import FrontierEngine  # noqa: E402
from .engines.main_fit import everything, live_belief  # noqa: E402
from .experiment import PartsDesigner  # noqa: E402
from .generate import Edits  # noqa: E402
from .log import FolderLog  # noqa: E402
from .logstore import LogStore  # noqa: E402
from .plugin import load_plugins  # noqa: E402
from .prior import Priors  # noqa: E402
from .score import JudgeScorer  # noqa: E402

REAL.update(designer=PartsDesigner, policy=Policy, describer=FullDescriber, scorer=JudgeScorer, log=FolderLog,
            store=LogStore, engine=FrontierEngine)
# Stage 3 (plans/03-widen.md section 6.2). The generator of the application makes the base with one edit, for each
# edit of a list; the commands `generate grid` and `generate screen` make their own.
REAL.update(generator=Edits, plugins=load_plugins, prior_source=Priors)
# The belief of everything that the log holds (plans/03-widen.md section 3.3): `describe` with no experiment reads
# it, and a route reads the live belief. The engine of one experiment stays the frontier's.
REAL.update(live_belief=live_belief, everything=everything)
