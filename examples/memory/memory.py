"""A small terminal client for skink-memory, over MCP. README.md explains it."""

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from mcp import ClientSession, McpError
from mcp.client.stdio import StdioServerParameters, stdio_client

HELP = """remember <text>    save something about you
recall <question>  find the closest memory
list               show what's remembered, newest first
edit <n> <text>    replace memory n from the last list
forget <n>         mark memory n as forgotten
restore            take back the last forget
quit"""


class Memory:
    def __init__(self, session: ClientSession):
        self.session = session
        self.ids: list[str] = []  # in the order `list` last showed them
        self.last_forgotten: str | None = None

    async def call(self, tool: str, **arguments) -> dict:
        # Where the words came from. The program says this, never a model.
        provenance = {
            "source": "user_turn",
            "chat_id": "memory-example",
            "at": datetime.now(timezone.utc).isoformat(),
            "site": None,
            "fragment": None,
        }
        result = await self.session.call_tool(tool, arguments, meta={"skink/provenance": provenance})
        if result.isError:
            raise ValueError(result.content[0].text)
        return result.structuredContent

    async def remember(self, text: str) -> str:
        result = await self.call("retain", content=text)
        if not result["stored"]:
            return f"Not saved: {result['reason']}"
        return "Remembered." if result.get("kept", True) else "Not kept: that doesn't say anything about you."

    async def recall(self, question: str) -> str:
        found = (await self.call("recall", query=question))["memories"]
        # The server returns forgotten memories too, marked, and the requests to forget them,
        # which repeat their words. Leaving both out is up to the client.
        usable = [memory["content"] for memory in found if not (memory.get("forgotten") or memory.get("forget_request"))]
        answer = usable[0] if usable else "Nothing found."
        left_out = sum(1 for memory in found if memory.get("forgotten"))
        return f"{answer}\n(Left out, marked as forgotten: {left_out})" if left_out else answer

    async def list(self) -> str:
        memories = (await self.call("memory_list", limit=100))["memories"]
        self.ids = [memory["id"] for memory in memories]
        return "\n".join(f"{n}. {memory['content']}" for n, memory in enumerate(memories, 1)) or "Nothing yet."

    def id_of(self, number: str) -> str:
        if not number.isdecimal() or not 1 <= int(number) <= len(self.ids):
            raise ValueError("Use a number from the last `list`.")
        return self.ids[int(number) - 1]

    async def edit(self, rest: str) -> str:
        number, _, text = rest.partition(" ")
        memory = (await self.call("memory_edit", id=self.id_of(number), content=text))["memory"]
        if memory is None:
            return "That memory has changed. Run `list` again."
        self.ids[int(number) - 1] = memory["id"]  # an edited memory gets a new id
        return "Updated."

    async def forget(self, number: str) -> str:
        memory_id = self.id_of(number)
        if not (await self.call("memory_forget", id=memory_id))["forgotten"]:
            return "That memory has changed. Run `list` again."
        self.last_forgotten = memory_id
        return "Marked as forgotten."

    async def restore(self) -> str:
        if self.last_forgotten is None:
            return "Nothing has been forgotten since you started."
        restored = (await self.call("memory_restore", id=self.last_forgotten))["memory"]
        return "Restored." if restored else "There's no mark to take off."

    async def run(self, line: str) -> str:
        command, _, rest = line.strip().partition(" ")
        if command in ("list", "restore"):
            return await getattr(self, command)()
        if command in ("remember", "recall", "edit", "forget"):
            return await getattr(self, command)(rest.strip())
        return HELP


def ask() -> str:
    print("> ", end="", flush=True)
    return sys.stdin.readline()


async def main(storage: Path) -> None:
    server = StdioServerParameters(
        command=str(Path(sys.executable).parent / "skink-memory"),
        args=["--storage", str(storage), "--llm", "none"],
        # MCP passes on only a few variables. These say where the embedding model is kept.
        env={k: v for k, v in os.environ.items() if k.startswith(("HF_", "SENTENCE_TRANSFORMERS_"))},
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        try:
            await session.initialize()
        except McpError:
            print("skink-memory didn't start. Its own message is above.")
            return
        memory = Memory(session)
        print("Type help for the commands.")
        while (line := await asyncio.to_thread(ask)) and line.strip() != "quit":
            try:
                print(await memory.run(line))
            except ValueError as error:
                print(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remember things with skink-memory.")
    parser.add_argument("--storage", type=Path, default=Path(__file__).parent / "memory-store")
    asyncio.run(main(parser.parse_args().storage))
