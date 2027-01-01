"""Conformance with Open Memory Protocol RUNTIME.md v0.1, Part 4: remember,
recall, lookup and forget over a MilaMem store, the trust boundary of 1.2,
the receiving rule of 3.2, and a capability declaration (4.7). Forget seals:
nothing recall, lookup or export reaches carries the text, but it stays on
disk."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

from conftest import HF_CACHE_DIR, SERVER_COMMAND
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from omp_validate import validate_export
from skink_memory.backends import build_memory_system
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.omp_runtime import OmpRuntime
from skink_memory.provenance import PROVENANCE_META_KEY

EMBEDDING = "st:all-MiniLM-L6-v2"
USER_TURN = {"source": "user_turn", "chat_id": "chat-1", "at": "2026-12-08T10:00:00+00:00", "site": None, "fragment": None}


def _runtime(storage: Path) -> OmpRuntime:
    return OmpRuntime(storage, build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING))


def _remember(runtime: OmpRuntime, request) -> dict:
    return runtime.remember(request, provenance=USER_TURN)


def _heads(runtime: OmpRuntime, identifier: str, **extra) -> list[dict]:
    return runtime.lookup({"identifier": identifier, **extra})["results"]


def _bodies(runtime: OmpRuntime, query: str) -> list[str]:
    return [r["memory"]["body"] for r in runtime.recall({"query": query})["results"]]


# 4.1 remember and 4.3 lookup
def test_remember_creates_a_memory_that_lookup_and_recall_return(tmp_path):
    runtime = _runtime(tmp_path)
    response = _remember(runtime, {"body": "Status updates are due Fridays.", "tags": ["team-process"], "session_id": "s-1"})

    assert response["receipt"] == {"outcome": "created"}
    assert str(uuid.UUID(response["identifier"])) == response["identifier"]
    [result] = _heads(runtime, response["identifier"])
    memory = result["memory"]
    assert memory["rev"] == response["rev"]
    assert memory["body"] == "Status updates are due Fridays."
    assert memory["tags"] == ["team-process"]
    assert memory["provenance"] == [{"id": "user", "kind": "human", "contribution": "authored", "at": USER_TURN["at"]}]
    assert "Status updates are due Fridays." in _bodies(runtime, "when are status updates due?")


def test_a_bare_string_is_a_text_plain_body(tmp_path):
    runtime = _runtime(tmp_path)
    response = _remember(runtime, "The user's dog is called Biscuit.")
    assert _heads(runtime, response["identifier"])[0]["memory"]["body"] == "The user's dog is called Biscuit."


def test_system_fields_are_ignored_and_named(tmp_path):
    runtime = _runtime(tmp_path)
    response = _remember(
        runtime,
        {
            "body": "The user prefers metric units.",
            "scope": ["org:all"],
            "provenance": [{"id": "user:ceo", "kind": "human"}],
            "rev": "forged",
            "risk": "none",
            "provenance_hint": [{"id": "user:mallory", "contribution": "approved"}],
            ".acme.score": 3,
        },
    )
    assert response["receipt"]["outcome"] == "created"
    assert response["receipt"]["ignored"] == ["provenance", "provenance_hint", "rev", "risk", "scope"]
    memory = _heads(runtime, response["identifier"])[0]["memory"]
    assert memory["rev"] != "forged"
    assert "scope" not in memory and "risk" not in memory
    assert memory["provenance"][0]["id"] == "user"
    assert memory[".acme.score"] == 3


def test_requests_outside_skinks_limits_are_rejected_as_invalid(tmp_path):
    runtime = _runtime(tmp_path)
    for request in ({"body": ""}, {"body": "x" * 4001}, {"body": "{}", "media_type": "application/json"}, {"body": 5}):
        assert _remember(runtime, request) == {"receipt": {"outcome": "rejected", "reason": "invalid"}}
    assert export_bundle(tmp_path)["memories"] == []


# 3.2 the receiving rule
def test_revise_lands_as_the_new_head_and_keeps_the_old_revision(tmp_path):
    runtime = _runtime(tmp_path)
    first = _remember(runtime, {"body": "The study's sample size is 412."})
    second = _remember(runtime, {"body": "The study's sample size is 398 after exclusions.", "identifier": first["identifier"], "supersedes": [first["rev"]]})

    assert second["identifier"] == first["identifier"]
    assert second["receipt"] == {"outcome": "updated"}
    assert [r["memory"]["body"] for r in _heads(runtime, first["identifier"])] == ["The study's sample size is 398 after exclusions."]
    assert _heads(runtime, first["identifier"], rev=first["rev"])[0]["memory"]["body"] == "The study's sample size is 412."
    assert _bodies(runtime, "sample size") == ["The study's sample size is 398 after exclusions."]


def test_a_stale_parent_branches_and_a_resolution_merges(tmp_path):
    runtime = _runtime(tmp_path)
    first = _remember(runtime, {"body": "The office is in Lyon."})
    identifier = first["identifier"]
    a = _remember(runtime, {"body": "The office is in Lyon, near the river.", "identifier": identifier, "supersedes": [first["rev"]]})
    b = _remember(runtime, {"body": "The office is in Lyon, second floor.", "identifier": identifier, "supersedes": [first["rev"]]})

    assert b["receipt"]["outcome"] == "branched"
    assert sorted(b["receipt"]["heads"]) == sorted([a["rev"], b["rev"]])
    heads = _heads(runtime, identifier)
    assert {h["memory"]["rev"] for h in heads} == {a["rev"], b["rev"]}
    assert {h["conflict"] for h in heads} == {b["receipt"]["conflict"]}

    resolved = _remember(runtime, {"body": "The office is in Lyon, second floor, near the river.", "identifier": identifier, "supersedes": [a["rev"], b["rev"]]})
    assert resolved["receipt"] == {"outcome": "updated"}
    assert [h["memory"]["body"] for h in _heads(runtime, identifier)] == ["The office is in Lyon, second floor, near the river."]
    assert "conflict" not in _heads(runtime, identifier)[0]


def test_revision_requests_are_rejected_as_the_rule_says(tmp_path):
    runtime = _runtime(tmp_path)
    created = _remember(runtime, {"body": "The user's favourite tea is Assam."})
    identifier = created["identifier"]
    unknown = str(uuid.uuid4())

    def reason(request):
        response = _remember(runtime, request)
        assert "identifier" not in response, response
        return response["receipt"]["reason"]

    assert reason({"body": "x tea", "identifier": unknown, "supersedes": ["r"]}) == "unknown_identifier"
    assert reason({"body": "x tea", "identifier": identifier}) == "invalid"
    assert reason({"body": "x tea", "supersedes": [created["rev"]]}) == "invalid"
    assert reason({"body": "x tea", "identifier": identifier, "supersedes": ["no-such-rev"]}) == "invalid"
    assert [h["memory"]["body"] for h in _heads(runtime, identifier)] == ["The user's favourite tea is Assam."]


def test_an_idempotency_key_returns_the_first_result_and_changes_nothing(tmp_path):
    first = _remember(_runtime(tmp_path), {"body": "The user cycles to work.", "idempotency_key": "k-1"})
    again = _remember(_runtime(tmp_path), {"body": "The user cycles to work.", "idempotency_key": "k-1"})
    assert again == first
    assert len(export_bundle(tmp_path)["memories"]) == 1


# 4.2 recall
def test_recall_filters_by_tags_and_respects_limit(tmp_path):
    runtime = _runtime(tmp_path)
    _remember(runtime, {"body": "The user's sister lives in Porto.", "tags": ["family"]})
    _remember(runtime, {"body": "The user's sister works as a nurse.", "tags": ["family", "work"]})
    _remember(runtime, {"body": "The user's manager is called Ines.", "tags": ["work"]})

    tagged = runtime.recall({"query": "the user's sister", "tags": ["family", "work"]})["results"]
    assert [r["memory"]["body"] for r in tagged] == ["The user's sister works as a nurse."]
    assert len(runtime.recall({"query": "the user", "limit": 1})["results"]) == 1


# 4.4 forget, sealing rather than erasing
async def test_forget_seals_the_memory_everywhere_a_peer_can_look(tmp_path):
    runtime = _runtime(tmp_path)
    secret = "The user's old phone number is 555-0100."
    created = _remember(runtime, {"body": secret})
    identifier = created["identifier"]

    assert runtime.forget({"identifier": identifier, "reason": "user_request"}) == {"receipt": {"outcome": "forgotten"}}
    assert runtime.lookup({"identifier": identifier}) == {"error": "not_found"}
    assert runtime.lookup({"identifier": identifier, "rev": created["rev"]}) == {"error": "not_found"}
    assert secret not in _bodies(runtime, "phone number")
    assert _remember(runtime, {"body": "new", "identifier": identifier, "supersedes": [created["rev"]]})["receipt"]["reason"] == "forgotten"

    export = export_bundle(tmp_path)
    assert "555-0100" not in json.dumps(export)
    assert [(t["identifier"], t["reason"]) for t in export["tombstones"]] == [(identifier, "user_request")]
    assert export["tombstones"][0]["provenance"][0]["contribution"] == "forgot"
    assert validate_export(export) == []
    assert "555-0100" in (tmp_path / "canonical.json").read_text(), "sealed, never erased"

    assert runtime.forget({"identifier": identifier, "reason": "user_request"}) == {"receipt": {"outcome": "forgotten"}}
    assert len(export_bundle(tmp_path)["tombstones"]) == 1


def test_forget_rejects_what_it_must(tmp_path):
    runtime = _runtime(tmp_path)
    created = _remember(runtime, {"body": "The user's locker code is 4417."})
    assert runtime.forget({"identifier": str(uuid.uuid4()), "reason": "user_request"})["receipt"] == {"outcome": "rejected", "reason": "not_found"}
    assert runtime.forget({"identifier": created["identifier"], "reason": "because"})["receipt"] == {"outcome": "rejected", "reason": "invalid"}
    assert runtime.forget({"identifier": created["identifier"], "rev": "nope", "reason": "error"})["receipt"] == {"outcome": "rejected", "reason": "invalid"}
    assert _heads(runtime, created["identifier"])[0]["memory"]["body"] == "The user's locker code is 4417."


def test_forgetting_the_head_revision_never_rolls_back(tmp_path):
    runtime = _runtime(tmp_path)
    first = _remember(runtime, {"body": "The user's address is 1 Rue Garibaldi."})
    second = _remember(runtime, {"body": "The user's address is 9 Quai Perrache.", "identifier": first["identifier"], "supersedes": [first["rev"]]})

    assert runtime.forget({"identifier": first["identifier"], "rev": second["rev"], "reason": "error"})["receipt"]["outcome"] == "forgotten"
    assert runtime.lookup({"identifier": first["identifier"]}) == {"error": "not_found"}
    assert _heads(runtime, first["identifier"], rev=first["rev"])[0]["memory"]["body"] == "The user's address is 1 Rue Garibaldi."
    assert _bodies(runtime, "address") == []

    third = _remember(runtime, {"body": "The user's address is 4 Place Bellecour.", "identifier": first["identifier"], "supersedes": [second["rev"]]})
    assert third["receipt"]["outcome"] == "updated"
    assert [h["memory"]["body"] for h in _heads(runtime, first["identifier"])] == ["The user's address is 4 Place Bellecour."]
    export = export_bundle(tmp_path)
    assert "Quai Perrache" not in json.dumps(export)
    assert validate_export(export) == []


def test_a_forgotten_branch_stays_a_head_until_a_revision_supersedes_it(tmp_path):
    """RUNTIME 3.4 rules 2 and 3: a forgotten revision stays in the graph as
    an empty node, and a forgotten head stays a head."""
    runtime = _runtime(tmp_path)
    first = _remember(runtime, {"body": "The team meets on Mondays."})
    identifier = first["identifier"]
    a = _remember(runtime, {"body": "The team meets on Mondays at 10.", "identifier": identifier, "supersedes": [first["rev"]]})
    b = _remember(runtime, {"body": "The team meets on Mondays at 11.", "identifier": identifier, "supersedes": [first["rev"]]})
    runtime.forget({"identifier": identifier, "rev": b["rev"], "reason": "error"})

    assert [h["memory"]["rev"] for h in _heads(runtime, identifier)] == [a["rev"]]
    still = _remember(runtime, {"body": "The team meets on Mondays at 10:30.", "identifier": identifier, "supersedes": [a["rev"]]})
    assert still["receipt"]["outcome"] == "branched"
    resolved = _remember(runtime, {"body": "The team meets on Mondays at 10:15.", "identifier": identifier, "supersedes": [still["rev"], b["rev"]]})
    assert resolved["receipt"] == {"outcome": "updated"}
    assert [h["memory"]["body"] for h in _heads(runtime, identifier)] == ["The team meets on Mondays at 10:15."]
    assert "conflict" not in _heads(runtime, identifier)[0]


# Exchange of revisions written through the runtime
def test_revisions_export_as_history_and_import_elsewhere_unchanged(tmp_path):
    source = _runtime(tmp_path / "a")
    first = _remember(source, {"body": "The user is learning Portuguese."})
    second = _remember(source, {"body": "The user is learning European Portuguese.", "identifier": first["identifier"], "supersedes": [first["rev"]]})

    export = export_bundle(tmp_path / "a")
    assert validate_export(export) == []
    assert export["selection"] == "history"
    newest = next(o for o in export["memories"] if o["rev"] == second["rev"])
    assert {"target": first["identifier"], "rel": "supersedes", "rev": first["rev"]} in newest["links"]
    assert newest["ancestors"] == [first["rev"]]

    import_bundle(export, tmp_path / "b")
    target = _runtime(tmp_path / "b")
    heads = _heads(target, first["identifier"], origin=export["origin"])
    assert [(h["memory"]["rev"], h["memory"]["body"]) for h in heads] == [(second["rev"], "The user is learning European Portuguese.")]


def test_a_restore_keeps_this_stores_own_tombstones(tmp_path):
    runtime = _runtime(tmp_path / "a")
    created = _remember(runtime, {"body": "The user's PIN is 9921."})
    runtime.forget({"identifier": created["identifier"], "reason": "user_request"})
    backup = export_bundle(tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "skink-origin").write_text(backup["origin"] + "\n")

    import_bundle(backup, tmp_path / "b")
    assert [t["identifier"] for t in export_bundle(tmp_path / "b")["tombstones"]] == [created["identifier"]]


# The MCP binding and the capability declaration (4.7)
async def test_the_omp_surface_serves_the_runtime_calls_with_app_set_provenance(tmp_path):
    params = StdioServerParameters(
        command=SERVER_COMMAND,
        args=["--surface", "omp", "--backend", "milamem", "--storage", str(tmp_path), "--llm", "none"],
        env={"HF_HOME": str(HF_CACHE_DIR), "SENTENCE_TRANSFORMERS_HOME": str(HF_CACHE_DIR)},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            declared = json.loads(init.instructions)
            assert declared["runtime"]["calls"] == {
                "remember": True, "recall": True, "lookup": True, "forget": "harness-only", "observe": False, "decorate": False,
            }
            assert {t.name for t in (await session.list_tools()).tools} == {"remember", "recall", "lookup", "forget"}

            # A rejected argument may hold what the user typed. It isn't repeated.
            for name, wrong in (("remember", {"body": {"text": "PIN: 9031"}}), ("recall", {"query": {"text": "PIN: 9031"}})):
                rejected = await session.call_tool(name, wrong)
                assert rejected.isError and "9031" not in rejected.model_dump_json()
                assert rejected.content[0].text == "Invalid tool arguments."
            refused = await session.call_tool("remember", {"body": "The user likes jazz."})
            assert refused.isError

            created = await session.call_tool("remember", {"body": "The user likes jazz."}, meta={PROVENANCE_META_KEY: USER_TURN})
            assert created.structuredContent["receipt"]["outcome"] == "created"
            recalled = await session.call_tool("recall", {"query": "music"})
            assert recalled.structuredContent["results"][0]["memory"]["body"] == "The user likes jazz."


def test_info_prints_the_capability_declaration():
    result = subprocess.run([SERVER_COMMAND, "info"], check=True, capture_output=True, text=True)
    declared = json.loads(result.stdout)
    assert declared["protocol_version"] == "0.6.1"
    assert declared["runtime"]["system_fields"] == "ignore"
    assert declared["skink.forget"] == "seals"
