"""The wheel the packaged app installs carries HEAMS's licence and NOTICE, and
the note of what changed, as Apache-2.0 asks of a derivative."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_the_wheel_carries_the_engines_licence_notice_and_origin(tmp_path):
    uv = shutil.which("uv")
    assert uv is not None, "uv must be on PATH to build the wheel"
    # Builds from a copy: setuptools writes build/ and *.egg-info/ into the
    # source directory, and a leftover *.egg-info would decide what goes in.
    # prepare-memory-runtime.mjs leaves the same things out.
    source = tmp_path / "source"
    shutil.copytree(PROJECT_DIR / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build"))
    shutil.copy(PROJECT_DIR / "pyproject.toml", source / "pyproject.toml")
    out = tmp_path / "dist"
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(out), str(source)], check=True, capture_output=True)

    (wheel,) = out.glob("skink_memory-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    for name in ("LICENSE", "NOTICE", "ORIGIN.md"):
        assert f"skink_memory/engine/{name}" in names
    assert not any(name.startswith(("heams/", "heams_memory_")) for name in names)
