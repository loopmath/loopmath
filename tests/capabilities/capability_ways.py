"""How the capability tests drive a loop, and the limits they hold it to."""

import importlib
import math
import os

import numpy as np

from loopmath.app import build
from loopmath.contracts import answers, builders, pipeline, testing

# How many experiments a test of a rate plays. At full size the folder takes about two hours on the real modules, so
# the default run plays a fifth of them, and its limits are those of that number. A stage is done on the full size.
FULL = os.environ.get("LOOPMATH_SLOW") == "1"
PATHS, SEEDS = (100, 50) if FULL else (20, 10)


def application(home, **use):
    """An application on a root folder: what `use` and the environment name, else the real station where there is
    one."""
    named = {}
    for item in filter(None, (os.environ.get("LOOPMATH_TEST_USE") or "").split(",")):
        name, _, what = item.partition("=")
        module, _, attribute = what.partition(":")
        named[name] = getattr(importlib.import_module(module), attribute) if attribute else what
    return build({**named, **use}, home=home)


def at_most(share, n):
    """The most of `n` paths that a rate of `share` allows: the share and two standard errors."""
    return math.floor(n * (share + 2 * math.sqrt(share * (1 - share) / n)))


def tasks(n, sd=0.15, seed=0):
    return builders.task_shifts([f"t{i:02d}" for i in range(n)], sd, seed)


class Loop:
    """One experiment, driven as a customer drives it: ask, make the runs, write them, ask again."""

    def __init__(self, app, truth, plan=None, seed=0):
        self.app, self.truth, self.plan, self.seed = app, truth, plan or builders.Plan(), seed
        self.made, self.minute, self.held = 0, 1, []
        testing.define(app, truth, self.plan)

    def ask(self):
        answer = pipeline.next_answer(self.app, self.plan.id)
        assert not answers.next_problems(answer), answers.next_problems(answer)
        return answer

    def write(self, runs, late=True):
        """Make some runs and write them."""
        lines = []
        for run in runs:
            run = {**run, "experiment": self.plan.id}
            drawn = builders.draw_run(self.truth, self.plan, run, self.seed, self.minute)
            self.minute += 3
            self.made += 1
            lines += drawn.lines
            self.held += drawn.late if late else []
        self.put(lines)

    def put(self, lines):
        report = self.app.log.append(lines)
        assert report.ok, report.to_dict()

    def go(self, runs=None, each=None, most=600):
        """Drive it until it stops, or until some runs are made, and give the last answer."""
        for _ in range(most):
            answer = self.ask()
            if each is not None:
                each(answer)
            if answer["action"] == "stop" or (runs is not None and self.made >= runs):
                return answer
            if answer["action"] == "wait":
                if not self.held:
                    return answer
                self.put(self.held)
                self.held = []
                continue
            self.write(answer["runs"])
        raise AssertionError(f"no stop after {most} answers")

    def belief(self):
        return pipeline.look(self.app, self.plan.id).engine

    def at(self):
        return builders.at_minute(self.plan.start, self.minute)


def verdict(answer):
    return answer["stop"] and answer["stop"]["verdict"]


def paths(make_app, truth_of, plan_of, n=PATHS):
    """The last answer of each of `n` experiments, and the runs it took."""
    out = []
    for seed in range(n):
        loop = Loop(make_app(), truth_of(seed), plan_of(seed), seed)
        out.append((loop.go(), loop.made))
    return out


def adopted(found):
    """How many of some paths ended with adopt."""
    return sum(verdict(answer) == "adopt" for answer, _ in found)


def worth(engine, pairs, keys, dollars, draws=None):
    """What runs on some (key, task) pairs are worth: the gain they are expected to bring to the mean quality of the
    best candidate, over every outcome of all of them together."""
    mean, before = engine.normal(keys)
    moved = np.asarray(before) - np.asarray(engine.lookahead_block(pairs, keys))
    values, vectors = np.linalg.eigh((moved + moved.T) / 2)
    z = draws if draws is not None else normals(len(keys))
    after = np.asarray(mean) + z @ (vectors * np.sqrt(np.clip(values, 0, None))).T
    return dollars * float(after.max(axis=1).mean() - np.max(mean))


def normals(k, power=16):
    """Draws of a standard normal that fill the space evenly."""
    from scipy.stats import norm, qmc

    return norm.ppf(np.clip(qmc.Sobol(k, seed=0).random_base2(power), 1e-12, 1 - 1e-12))
