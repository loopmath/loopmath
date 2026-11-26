"""loopmath's research plugin: our own research code, out of the package that users install.

It holds the E1 research fit and its scoring (`fit*.py`, `scoring*.py`, `research_*.py`), the E0 walkdown (`e0/`),
the tools that build the shipped prior bundle from our data (`priors/`), the research receipt ledger (`receipts.py`)
and the gap report (`gaps.py`). Its commands are `loopmath research fit|transfer-test|analyze-e0|prior-build|
verify-receipts`.

The bundle it builds ships in loopmath itself (`loopmath/priors/bundle`), beside the code that reads it."""


def join(host):
    """What the entry point names."""
    from .verbs import join as add

    add(host)
