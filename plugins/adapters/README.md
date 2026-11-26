# The adapters plugin

loopmath's readers of other tools' logs, as the package `loopmath-adapters`. It needs the research plugin,
`loopmath-research`, beside it. Its commands are under `loopmath adapters`:

| Command | Does | Page |
|---|---|---|
| `loopmath adapters adapt NAME` | reads one tool's logs or results; the run importers write rows that `loopmath record add` takes | [ADE adapters](../../docs/adapters.md) |
| `loopmath adapters adapt plugin-eval` | reads a `claude plugin eval` result: does the plugin pay | [Does my plugin pay?](../../docs/plugin-eval.md) |
| `loopmath adapters graph` | the workflow graph of one or more workspaces | [The workflow graph](../../docs/graph.md) |
| `loopmath adapters analyze` | cost per accepted run from your local harness logs | [The workflow graph](../../docs/graph.md) |
| `loopmath adapters onboard` | your Claude Code and Codex history as runs | |

It is not published yet. From a clone of loopmath with loopmath in its `.venv`:

```sh
.venv/bin/python -m pip install -e plugins/research -e plugins/adapters
loopmath self plugins list
```
