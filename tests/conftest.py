from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

HF_CACHE_DIR = Path.home() / ".skink-dev" / "cache" / "skink-memory-hf"
SERVER_COMMAND = str(Path(sys.executable).parent / "skink-memory")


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
