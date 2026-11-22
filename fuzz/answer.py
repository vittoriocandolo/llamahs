# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: MIT

"""Fuzz the reading of the server's answers: any JSON is read as a chat answer or refused with a TypeError.

An answer read gives its tool calls, each written back as JSON and turned into a command and a timeout, or refused as a
tool other than bash_exec; nothing else is raised.

    uv run --group fuzz python fuzz/answer.py [-max_total_time=SECONDS]

Linux on x86-64 only, where Atheris has wheels. Answers of every shape the harness handles seed the corpus.
"""

import json
import sys
import tempfile
from pathlib import Path

import atheris

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

with atheris.instrument_imports():
    from main import read_answer, tool_call_message
    from tool import command_of

SEEDS = [
    {"choices": [{"message": {"content": "done"}}], "timings": {"cache_n": 1, "prompt_n": 2, "predicted_n": 3}},
    {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "1",
                            "function": {"name": "bash_exec", "arguments": '{"command": "ls", "timeout_sec": 5}'},
                        },
                    ],
                },
            },
        ],
    },
    {"choices": [{"message": {"tool_calls": [{"id": "2", "function": {"name": "bash_exec", "arguments": "pwd"}}]}}]},
    {"choices": [{"message": {"tool_calls": [{"id": "3", "function": {"name": "other", "arguments": {"a": [1]}}}]}}]},
    {"choices": []},
]


def test_one(data: bytes) -> None:
    """Read one input as the server's answer, as the harness reads it."""
    try:
        response = json.loads(data)
    except (ValueError, RecursionError):  # not JSON: the request fails, as request_json makes it
        return
    try:
        answer = read_answer(response)
    except TypeError:  # refused, with the reason
        return
    tool_call_message(answer.text, answer.calls)
    for call in answer.calls:
        asked = command_of(call)
        if asked is not None:
            assert asked[1] > 0  # a timeout the model leaves out, or gives as nothing usable, is the default


def main() -> None:
    """Fuzz from answers of every shape, with libFuzzer's own options from the command line."""
    corpus = Path(tempfile.mkdtemp())
    for i, seed in enumerate(SEEDS):
        (corpus / f"{i}.json").write_text(json.dumps(seed), encoding="utf-8")
    atheris.Setup([*sys.argv, str(corpus)], test_one)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
