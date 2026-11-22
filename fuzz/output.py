# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: MIT

"""Fuzz the formatting of a command's output: any bytes, cut or not, become text the model reads, of bounded length.

    uv run --group fuzz python fuzz/output.py [-max_total_time=SECONDS]

Linux on x86-64 only, where Atheris has wheels.
"""

import sys
from pathlib import Path

import atheris

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

with atheris.instrument_imports():
    from runtime import Kept
    from tool import format_result

LABELS = 200  # the most characters the exit status, the headings and the counts add


def kept(fdp: atheris.FuzzedDataProvider) -> Kept:
    """Return a stream as the tool keeps it: its first and last bytes, and a total at least their length."""
    head, tail = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 64)), fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 64))
    return Kept(head, tail, len(head) + len(tail) + fdp.ConsumeIntInRange(0, 2**40))


def test_one(data: bytes) -> None:
    """Format one command's result, and check it holds no more than its kept bytes and its labels."""
    fdp = atheris.FuzzedDataProvider(data)
    code, out, err = fdp.ConsumeIntInRange(-255, 255), kept(fdp), kept(fdp)
    note = fdp.ConsumeUnicodeNoSurrogates(fdp.ConsumeIntInRange(0, 32))
    text = format_result(code, out, err, note)
    kept_bytes = len(out.head) + len(out.tail) + len(err.head) + len(err.tail)
    assert len(text) <= kept_bytes + len(note) + LABELS


def main() -> None:
    """Fuzz, with libFuzzer's own options from the command line."""
    atheris.Setup(sys.argv, test_one)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
