"""The program in README.md, run as someone who copied it would run it."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"


@pytest.mark.semantic
def test_the_program_in_the_readme_saves_and_finds(tmp_path):
    (program,) = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    for placeholder, real in (
        ("/path/to/skink-memory/.venv/bin/skink-memory", Path(sys.executable).parent / "skink-memory"),
        ("/path/to/a/private/folder", tmp_path / "store"),
    ):
        assert placeholder in program
        program = program.replace(f'"{placeholder}"', repr(str(real)))
    copied = tmp_path / "copied.py"
    copied.write_text(program, encoding="utf-8")

    done = subprocess.run([sys.executable, copied], capture_output=True, text=True, timeout=300, env=os.environ)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "I live in Lisbon.\n"
