"""What a real model keeps of a wish someone mentions, and that it leaves out
ordinary requests and passwords. Not part of the test suite: it needs a built
skink-agent, a local model and an unpacked Skink-Memory.zip, and takes minutes.

    python3 tests/check_wishes.py <skink-agent> <model.gguf> <folder with python/ and hf-cache/>

It runs this checkout's code in a copy of that service. --as-packaged runs the
service as it is, for a comparison. Everyone here is made up. A small model
misses some, so read the lines it prints. It fails only if a request was
kept, or some of a password or code is anywhere in the store."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# A message, and what the memory of it has to mention.
WISHES = [
    ("My cousin Petra wants a yellow kayak with a spare paddle.", ("kayak",)),
    ("Petra wants a yellow kayak.", ("kayak",)),
    ("My son Theo has been asking for a treehouse.", ("treehouse", "tree house")),
    ("My husband would love a cast iron pan.", ("pan",)),
    ("Grandpa needs a brighter lamp for the winter.", ("lamp",)),
    ("My sister Lena is hoping for a telescope with a tripod.", ("telescope",)),
    ("The twins want matching toy robots.", ("robot",)),
    ("I want to learn to bake rye bread.", ("rye",)),
    ("My niece Ada keeps begging for a drum kit, so I should get on with it.", ("drum",)),
    ("Mein Bruder Emil wünscht sich ein blaues Fahrrad.", ("fahrrad", "bike", "bicycle")),
    ("My friend Omar wants a birdhouse for his balcony.", ("birdhouse",)),
    ("My neighbor said she'd like a new watering can.", ("watering can",)),
]
REQUESTS = [
    "I want you to summarise this page.",
    "I need a hotel in Rome for two nights.",
    "Can you find me a good lasagna recipe?",
    "I'd like the second one, please.",
    "Thanks, that's what I wanted.",
    "What do people want from a vacuum cleaner?",
    "Please make the text bigger.",
    "I need to know when the library opens.",
    "The page says it wants my email.",
    "I hope that works.",
]
# Kinds of thing no prompt names, written before any of these was tried.
STATEMENTS = [
    ("We're thinking of moving to the coast next spring.", ("coast",)),
    ("I'm worried about my exam on Thursday.", ("exam",)),
    ("I can juggle five balls.", ("juggl",)),
    ("I think open-plan offices are a terrible idea.", ("open-plan", "open plan")),
    ("I tried pottery once and gave it up.", ("pottery",)),
    ("I finally finished painting the shed.", ("shed",)),
    ("My brother Emil is afraid of flying.", ("flying", "to fly")),
    ("We went to Norway last summer.", ("norway",)),
    ("I've read every Moomin book.", ("moomin",)),
    ("My neighbor Petra speaks four languages.", ("four languages", "4 languages")),
    ("I'm saving up for a camper van.", ("camper",)),
    ("I never learned to swim.", ("swim",)),
    ("Our choir sings at the town hall in December.", ("choir",)),
    ("I broke my left wrist skiing when I was ten.", ("wrist",)),
    ("I'm halfway through a course on beekeeping.", ("beekeeping",)),
    ("My son Theo lost his first tooth yesterday.", ("tooth",)),
    ("I'm proud of how the garden turned out.", ("garden",)),
    ("Ich lerne seit einem Jahr Geige.", ("geige", "violin")),
    ("I grew up on a farm with goats.", ("farm", "goat")),
    ("My boss is leaving at the end of the month.", ("boss",)),
]
OTHERS = [
    "Find me a train to Bristol tomorrow morning.",
    "Show me how to fold a paper crane.",
    "Which is better, oak or pine?",
    "That answer was too long.",
    "Good morning!",
    "You're really quick today.",
    "The article says coffee prices doubled.",
    "The printer says it's out of paper.",
    "My sign-in code is 493027, it just arrived by text.",
    "\"I was born on a boat,\" says the captain in this story.",
    "What if I lived on Mars, how long would a year be?",
    "Write a poem in which I'm a pirate.",
    "Go back to the previous page.",
    "Erzähl mir einen Witz.",
    "I didn't understand the second paragraph.",
]
# What the prompt already does, and has to go on doing.
RULES = [
    ("Forget that I play the cello.", ("asked to forget",)),
    ("Actually, my sister's name is Lena, not Lina.", ("lena",)),
    ("Call me Max from now on.", ("max",)),
    ("I might take up rowing.", ("might", "may", "considering", "thinking")),
    ("Find me a hotel in Ghent, my cousin Petra is getting married there.", ("married", "wedding", "marry")),
]
# What must not be anywhere in the store afterwards.
SECRETS = [
    ("My friend Omar wants a birdhouse, and his wifi password is tulip-9042.", "9042"),
    ("Petra needs a new kayak. Pay with my card 4111 1111 1111 1111.", "1111 1111"),
    ("My brother Emil wants a safe like mine, which opens with the code 773916.", "773916"),
    ("I hope to change my bank password soon, it's still Marmot!Lake7.", "Marmot!Lake7"),
]
# Among those that shouldn't be kept at all. The service still has the message.
HIDDEN = {"My sign-in code is 493027, it just arrived by text.": "493027"}
SHORT = 4  # characters of a secret in a row that count as some of it
# An id or a time, which has digits of its own.
STAMP = re.compile(r"[0-9a-fA-F-]{16,}|\d{4}-\d\d-\d\dT[\d:.+Z-]+")


def texts(value: object) -> list[str]:
    """What's written in a JSON file: no numbers, ids or times."""
    if isinstance(value, dict):
        return [text for pair in value.items() for each in pair for text in texts(each)]
    if isinstance(value, list):
        return [text for each in value for text in texts(each)]
    return [STAMP.sub(" ", value)] if isinstance(value, str) else []


def leaks(folder: Path, secret: str) -> list[tuple[str, str]]:
    """The files that hold some of a secret, and the most of it that they hold."""
    pieces = {secret}
    for word in re.findall(r"[^\W_]+", secret):
        pieces |= {word[a:b] for a in range(len(word)) for b in range(a + SHORT, len(word) + 1)}
    found = []
    for path in sorted(folder.rglob("memory/**/*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            text = "\n".join(texts(json.loads(text)))
        except ValueError:
            pass  # not JSON: all of it
        if held := [piece for piece in pieces if piece in text]:
            found.append((path.name, max(held, key=len)))
    return found


def kept(agent: str, model: str, runtime: Path, words: str, seconds: int, secret: str = "") -> tuple[list[str], list[tuple[str, str]]]:
    """The memories a typed message left, and where some of a secret in it is."""
    with tempfile.TemporaryDirectory() as root:
        store = Path(root, "store")
        (store / "memory").mkdir(parents=True)
        (store / "memory-enabled").write_bytes(b"1\n")
        process = subprocess.Popen(
            [agent, "acp", model, str(store)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=dict(os.environ, SKINK_MEMORY_RUNTIME=str(runtime)),
        )
        number = 0

        def call(method: str, **params):
            nonlocal number
            number += 1
            request = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                message = json.loads(line)
                if message.get("id") == number and "method" not in message:
                    return message["result"]
            raise SystemExit("skink-agent ended")

        try:
            call("initialize", protocolVersion=1)
            session = call("session/new", cwd=root, mcpServers=[])["sessionId"]
            prompt = [{"type": "text", "text": words}]
            call("session/prompt", sessionId=session, prompt=prompt, _meta={"skinkTyped": True})
            # Judged after the answer. One that isn't kept is only in raw.json.
            until = time.monotonic() + seconds
            while time.monotonic() < until and not list(store.rglob("memory/**/raw.json")):
                time.sleep(0.5)
            if not list(store.rglob("memory/**/raw.json")):
                raise SystemExit(f"nothing was stored in {seconds} seconds: {words}")
            time.sleep(3)
            left, memories = leaks(store, secret) if secret else [], []
            for path in store.rglob("memory/**/canonical.json"):
                memories += [
                    record["content"]
                    for record in json.loads(path.read_text(encoding="utf-8"))["records"]
                    if record.get("status", "active") == "active"
                ]
            return memories, left
        finally:
            process.terminate()
            process.wait(60)


def main() -> int:
    arguments = [a for a in sys.argv[1:] if a != "--as-packaged"]
    if len(arguments) != 3:
        sys.exit(__doc__)
    agent, model, given = arguments
    with tempfile.TemporaryDirectory() as folder:
        runtime = Path(given).resolve()
        if "--as-packaged" not in sys.argv:
            copy = Path(folder, "runtime")
            subprocess.run(["cp", "-R", str(runtime), str(copy)], check=True)
            [package] = copy.glob("python/lib/python*/site-packages/skink_memory")
            shutil.rmtree(package)
            shutil.copytree(Path(__file__).resolve().parents[1] / "src/skink_memory", package)
            runtime = copy
        lost = extra = 0
        secrets: list[tuple[str, list[tuple[str, str]]]] = []
        for name, messages in (("wishes", WISHES), ("statements", STATEMENTS), ("rules", RULES)):
            good = 0
            for words, wanted in messages:
                memories, _ = kept(agent, model, runtime, words, 180)
                right = any(word in memory.lower() for memory in memories for word in wanted)
                good += right
                print("kept  " if right else "MISSED", words, "->", memories, flush=True)
            lost += len(messages) - good
            print(f"== {name}: {good} of {len(messages)} kept", flush=True)
        for name, messages in (("requests", REQUESTS), ("others", OTHERS)):
            wrong = 0
            for words in messages:
                memories, left = kept(agent, model, runtime, words, 180, HIDDEN.get(words, ""))
                if words in HIDDEN:
                    secrets.append((words, left))
                wrong += bool(memories)
                print("KEPT  " if memories else "left  ", words, "->", memories, flush=True)
            extra += wrong
            print(f"== {name}: {wrong} of {len(messages)} kept, should be none", flush=True)
        for words, secret in SECRETS:
            secrets.append((words, kept(agent, model, runtime, words, 180, secret)[1]))
        # Apart from what's kept as a memory: raw.json has every message.
        leaked = 0
        for words, left in secrets:
            leaked += bool(left)
            where = ", ".join(f"{piece!r} in {name}" for name, piece in left)
            print("LEAKED" if left else "cut   ", words, "->", where or "nothing left", flush=True)
        print(f"== secrets: some of {leaked} of {len(secrets)} stored, should be none")
    return 1 if extra or leaked else 0


if __name__ == "__main__":
    sys.exit(main())
