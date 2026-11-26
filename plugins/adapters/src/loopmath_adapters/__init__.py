"""loopmath's adapters plugin: reading other tools' logs, out of the package that users install.

It holds the ADE adapters and the run importers (`adapters/`, `adapter_host.py`, `runs.py`), the local log analysis
with its cost surface, grading and report (`surface*.py`, `grade*.py`, `report/`), the parts of the workflow graph that
only its commands use (`graph/`: the labelling dataset, the labeller, the run file and the HTML page) and onboarding
(`onboard/`). Its commands are `loopmath adapters analyze|graph|adapt|onboard`.

The tool log readers (`loopmath.ingest`), the graph extractor and the OCP readers stay in loopmath, which uses them
to match sessions to runs and to read documents."""


def join(host):
    """What the entry point names."""
    from .verbs import join as add

    add(host)
