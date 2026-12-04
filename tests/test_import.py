from __future__ import annotations

from conftest import mcp_client
from skink_memory.importer import import_to_goose, import_to_milamem, read_facts


def test_import_to_goose_writes_goose_format(tmp_path):
    facts_file = tmp_path / "facts.md"
    facts_file.write_text("First fact.\n\nSecond fact,\nstill on two lines.\n")
    goose_dir = tmp_path / "goose-memory"

    import_to_goose(read_facts(facts_file), goose_dir)

    written = (goose_dir / "skink-import.txt").read_text()
    assert written == "First fact.\n\nSecond fact,\nstill on two lines.\n\n"


def test_import_to_goose_appends_without_clobbering(tmp_path):
    facts_file = tmp_path / "facts.md"
    facts_file.write_text("One.\n\nTwo.\n")
    goose_dir = tmp_path / "goose-memory"

    import_to_goose(read_facts(facts_file), goose_dir)
    import_to_goose(["Three."], goose_dir)

    written = (goose_dir / "skink-import.txt").read_text()
    assert written == "One.\n\nTwo.\n\nThree.\n\n"


async def test_import_to_milamem_is_recallable_with_import_source(tmp_path):
    facts_file = tmp_path / "facts.md"
    facts_file.write_text("The user prefers dark mode.\n\nThe user's timezone is UTC+2.\n")
    storage = tmp_path / "storage"

    import_to_milamem(read_facts(facts_file), storage, llm="none", embedding="st:all-MiniLM-L6-v2")

    async with mcp_client(backend="milamem", storage=storage) as session:
        recalled = await session.call_tool("recall", {"query": "dark mode"})
        memories = recalled.structuredContent["memories"]
        assert any(m["content"] == "The user prefers dark mode." for m in memories)
        for memory in memories:
            assert memory["provenance"]["source"] == "import"
            assert memory["provenance"]["chat_id"] == "import"
