# llamahs

A harness that runs a local `llama-server` and gives its model one tool: bash commands in a locked-down Docker
container.

The model works in an Ubuntu container with a persistent `/workspace`, a scratch `/tmp` of at most 1 GB and a read-only
root filesystem: no network, no capabilities, and at most 4 GB of memory and 512 processes, so a runaway command stops
there. `workspace/AGENTS.md` is available to the model by default. Context is compacted automatically, following
`prompts/compact.md`, or on request with `compact`.

## Usage

From this directory copy `profiles/command.example` to `profiles/<name>` and put your `llama-server` command there.

Run `src/main.py <name>` with Python (Docker 20.10+ and Python 3.12+ are required).

`src/settings.py` contains the harness defaults if you want to review or change them.

A command the model runs is stopped inside the container once it outlives its timeout (60 s by default, at most 600 s).
Of its output the model reads the first and the last 4 KB of each stream, told how much was left out between them. A
request to the server that fails ends only that turn: the conversation goes back to before it, and the session goes on.

## Development

The harness uses the standard library only. The checks run with [uv](https://docs.astral.sh/uv/):

```
uv run ruff check
uv run ruff format --check
uv run mypy
uv run coverage run -m pytest
uv run coverage report
```

The tests stand in for Docker and `llama-server`, so they need neither.

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to report a bug, set up, test and propose a
change.

## Licence

llamahs is free software, under the [MIT License](LICENSE).
