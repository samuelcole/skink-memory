from __future__ import annotations

import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

HF_CACHE_DIR = Path.home() / ".skink-dev" / "cache" / "skink-memory-hf"
SERVER_COMMAND = str(Path(sys.executable).parent / "skink-memory")
CHECKOUT = Path(__file__).resolve().parents[1]


def pytest_sessionstart(session):
    """The server is started from the environment, which can be installed from
    another checkout. Its tests would then pass or fail for that one."""
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    found = subprocess.run(
        [sys.executable, "-c", "import skink_memory; print(skink_memory.__file__)"],
        env=env, cwd=Path(sys.executable).parent, capture_output=True, text=True,
    ).stdout.strip()
    if not found or not Path(found).resolve().is_relative_to(CHECKOUT):
        pytest.exit(f"The server under test is {found or 'not installed'}, not this checkout's. Run uv sync here.", 1)
    print(f"server under test: {found}")


@pytest.fixture(autouse=True, scope="session")
def shared_hf_cache():
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(HF_CACHE_DIR)


@asynccontextmanager
async def mcp_client(
    *,
    backend: str,
    storage: Path,
    llm: str = "none",
    embedding: str | None = None,
    sampling_callback=None,
):
    args = ["--backend", backend, "--storage", str(storage), "--llm", llm]
    if embedding is not None:
        args += ["--embedding", embedding]
    server = StdioServerParameters(
        command=SERVER_COMMAND,
        args=args,
        env={"HF_HOME": str(HF_CACHE_DIR), "SENTENCE_TRANSFORMERS_HOME": str(HF_CACHE_DIR)},
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write, sampling_callback=sampling_callback) as session:
            await session.initialize()
            yield session
