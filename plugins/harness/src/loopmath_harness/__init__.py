"""loopmath's harness plugin: `loopmath harness`, which tunes a Claude Code harness on your own task.

The harness record of a run (`loopmath.harness_record`: a tree's digest and factors, as a row or a run carries it)
stays in loopmath. This plugin holds the tune (`loopmath_harness.tune`), its Claude Code mod and its herdr plugin."""


def join(host):
    """What the entry point names: one command per verb of `loopmath harness`."""
    from .verbs import VERBS, adder

    for name in VERBS:
        host.add_command("harness", name, adder(name))
