"""Learned agent maps in an OMP bundle, beside the memories.

Each kept revision of a site's map is one OMP object, so an export carries
every revision the store keeps. The OMP `identifier` is the revision; the map's
own identifier, which stays the same for a site, travels as
`skink.map_identifier`, and each revision `supersedes` the one before it. The
site is `skink.origin`, not OMP `path`, whose segments can't be empty (I-19).

Import puts maps in the map store, never among memories, so recall can't
return one. Maps come back as the user's own only when the store had nothing
in it; any other import's maps arrive as `community`, labelled so in the body
too, because the app tells the agent who wrote each entry from there. An
import never touches a site that already has a map here."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from typing import Any

from skink_memory.agent_maps import MAX_BODY_CHARS, AgentMapStore, valid_origin
from skink_memory.provenance import validate_map_provenance

KIND = "agent_map"
MEDIA_TYPE = "application/json"


def is_map_object(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("skink.kind") == KIND


def import_envelope(obj: dict[str, Any], local_origin: str, now: datetime) -> dict[str, Any]:
    """The object as it arrived, minus what's kept elsewhere, with this store's
    import added to its OMP provenance, so a later export carries it again."""
    envelope = {k: v for k, v in obj.items() if k not in ("body", "origin")}
    envelope["provenance"] = [
        *(obj.get("provenance") or []),
        {"id": f"skink-memory:{local_origin}", "kind": "system", "contribution": "imported", "at": _iso(now)},
    ]
    return envelope


def export_maps(store: AgentMapStore, local_origin: str, protocol_version: str) -> list[dict[str, Any]]:
    objects = []
    for record in store.records():
        origins = {r["id"]: (r.get("imported") or {}).get("origin", local_origin) for r in record["revisions"]}
        for revision in record["revisions"]:
            objects.append(_export_revision(record, revision, origins, local_origin, protocol_version))
    return objects


def _export_revision(record, revision, origins, local_origin, protocol_version) -> dict[str, Any]:
    body = json.dumps(revision["body"], ensure_ascii=False)
    imported = revision.get("imported")
    if imported is not None:
        # Provenance and body are what this store decided on import, not what
        # the object claimed, so a community map can't come back as learned.
        obj = {**imported["object"], "body": body, "skink.provenance": revision["provenance"]}
        if imported["origin"] != local_origin:
            obj["origin"] = imported["origin"]
        if revision["valid_until"] is not None:
            obj["valid_until"] = revision["valid_until"]
        return obj

    obj: dict[str, Any] = {
        "identifier": revision["id"],
        "protocol_version": protocol_version,
        "media_type": MEDIA_TYPE,
        "created_at": revision["created_at"],
        "body": body,
    }
    if revision["valid_until"] is not None:
        obj["valid_until"] = revision["valid_until"]
    if revision["supersedes"] is not None:
        link = {"target": revision["supersedes"], "rel": "supersedes"}
        target_origin = origins.get(revision["supersedes"], local_origin)
        if target_origin != local_origin:
            link["origin"] = target_origin
        obj["links"] = [link]
    obj["skink.kind"] = KIND
    obj["skink.origin"] = record["origin"]
    obj["skink.map_identifier"] = record["identifier"]
    obj["skink.provenance"] = revision["provenance"]
    return obj


def import_maps(
    objects: list[tuple[int, dict[str, Any]]],
    bundle_origin: str | None,
    store: AgentMapStore,
    *,
    local_origin: str,
    restoring_into_empty_store: bool,
    now: datetime,
) -> dict[int, dict[str, Any]]:
    """Imports map objects, keyed by their place in the bundle, and returns a
    receipt entry for each under the same key."""
    receipt: dict[int, dict[str, Any]] = {}
    groups: dict[str, list[_Revision]] = {}
    for index, obj in objects:
        parsed = _parse(obj, bundle_origin)
        if isinstance(parsed, str):
            receipt[index] = {**_entry(obj, bundle_origin), "outcome": "rejected", "reason": parsed}
        else:
            parsed.index = index
            groups.setdefault(parsed.map_identifier, []).append(parsed)

    maps_per_site: dict[str, int] = {}
    for group in groups.values():
        for site in {r.site for r in group}:
            maps_per_site[site] = maps_per_site.get(site, 0) + 1

    for group in groups.values():
        reason = _group_problem(group, maps_per_site)
        chain = _chain(group) if reason is None else None
        if reason is None and chain is None:
            reason = "the map's revisions don't form one chain of supersedes links"
        if reason is not None:
            for r in group:
                receipt[r.index] = {**r.entry, "outcome": "rejected", "reason": reason}
            continue
        for r, outcome in _import_chain(chain, store, local_origin, restoring_into_empty_store, now):
            receipt[r.index] = {**r.entry, **outcome}
    return receipt


class _Revision:
    def __init__(self, obj, origin, site, map_identifier, body, supersedes):
        self.obj = obj
        self.origin = origin
        self.site = site
        self.map_identifier = map_identifier
        self.body = body
        self.supersedes = supersedes
        self.id = obj["identifier"]
        self.index = -1
        self.entry = {"identifier": self.id, "origin": origin, "kind": KIND, "site": site}


def _entry(obj: dict[str, Any], bundle_origin: str | None) -> dict[str, Any]:
    return {"identifier": obj.get("identifier"), "origin": obj.get("origin", bundle_origin), "kind": KIND}


def _parse(obj: dict[str, Any], bundle_origin: str | None) -> _Revision | str:
    if not isinstance(obj.get("identifier"), str):
        return "not a map object with a string identifier"
    origin = obj.get("origin", bundle_origin)
    if not isinstance(origin, str):
        return "no origin in the manifest or the map"
    media_type = obj.get("media_type")
    if not isinstance(media_type, str) or media_type.split(";")[0].strip().lower() != MEDIA_TYPE:
        return f"a map's media type must be {MEDIA_TYPE}"
    site = obj.get("skink.origin")
    if not isinstance(site, str) or not valid_origin(site):
        return "`skink.origin` must be a bare http(s) origin, such as https://example.com"
    map_identifier = obj.get("skink.map_identifier")
    if not isinstance(map_identifier, str) or not map_identifier:
        return "`skink.map_identifier` must be a string"
    raw_body = obj.get("body")
    if not isinstance(raw_body, str):
        return "`body` must be the map as a JSON string"
    if len(raw_body) > MAX_BODY_CHARS:
        return f"body is {len(raw_body)} characters; a map's limit is {MAX_BODY_CHARS}"
    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError:
        return "`body` isn't JSON"
    if not isinstance(body, dict):
        return "`body` must be a JSON object"
    for field in ("created_at", "valid_until"):
        if field in obj and _parse_time(obj[field]) is None:
            return f"`{field}` isn't an ISO 8601 time"
    links = obj.get("links") or []
    if not isinstance(links, list) or not all(isinstance(l, dict) and isinstance(l.get("target"), str) for l in links):
        return "`links` must be a list of objects with a string `target`"
    supersedes = [l["target"] for l in links if l.get("rel") == "supersedes"]
    if len(supersedes) > 1:
        return "a map revision supersedes at most one other"
    return _Revision(obj, origin, site, map_identifier, body, supersedes[0] if supersedes else None)


def _group_problem(group: list[_Revision], maps_per_site: dict[str, int]) -> str | None:
    sites = {r.site for r in group}
    if len(sites) > 1:
        return "one map identifier names more than one site"
    if maps_per_site[next(iter(sites))] > 1:
        return "the bundle has more than one map for this site"
    return None


def _chain(group: list[_Revision]) -> list[_Revision] | None:
    """The revisions oldest first, or None unless they form one chain. The
    oldest may supersede a revision the exporting store no longer kept."""
    by_id = {r.id: r for r in group}
    if len(by_id) != len(group):
        return None
    successor: dict[str, _Revision] = {}
    roots = []
    for r in group:
        if r.supersedes in by_id:
            if r.supersedes in successor:
                return None
            successor[r.supersedes] = r
        else:
            roots.append(r)
    if len(roots) != 1:
        return None
    chain = [roots[0]]
    while chain[-1].id in successor:
        chain.append(successor[chain[-1].id])
    return chain if len(chain) == len(group) else None


def _import_chain(chain, store, local_origin, restoring_into_empty_store, now):
    site, map_identifier = chain[0].site, chain[0].map_identifier
    existing = store.record(site)
    if existing is not None:
        here = {r["id"] for r in existing["revisions"]} if existing["identifier"] == map_identifier else set()
        return [
            (r, {"outcome": "unchanged"} if r.id in here else {"outcome": "conflict", "reason": "this site already has a map here"})
            for r in chain
        ]
    if not restoring_into_empty_store and any(r.origin == local_origin for r in chain):
        return [(r, {"outcome": "rejected", "reason": "claims to come from this store, which never made it"}) for r in chain]

    revisions = []
    for r in chain:
        if restoring_into_empty_store:
            provenance = r.obj.get("skink.provenance")
            reason = validate_map_provenance(provenance)
            if reason is not None:
                return [(each, {"outcome": "rejected", "reason": reason}) for each in chain]
            body = r.body
        else:
            provenance = {"source": "community", "chat_id": "import", "at": _iso(now)}
            body = _as_community(r.body, now)
        revisions.append(
            {
                "id": r.id,
                "supersedes": r.supersedes,
                "created_at": r.obj.get("created_at") or _iso(now),
                "valid_until": r.obj.get("valid_until"),
                "provenance": provenance,
                "body": body,
                "imported": {"origin": r.origin, "object": import_envelope(r.obj, local_origin, now)},
            }
        )
    store.restore({"identifier": map_identifier, "origin": site, "revisions": revisions})
    return [(r, {"outcome": "accepted"}) for r in chain]


def _as_community(body: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Relabels every entry and the site's guide as a shared map's, and drops
    the marks of what was seen, as the app does when it imports someone else's
    map."""
    body = copy.deepcopy(body)
    label = {"source": "community", "at": int(now.timestamp() * 1000)}
    for key in ("sections", "workflows"):
        entries = body.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            entry["x-skink"] = dict(label)
            steps = entry.get("steps") if key == "workflows" else None
            for step in steps if isinstance(steps, list) else []:
                if isinstance(step, dict) and isinstance(step.get("x-skink"), dict):
                    step["x-skink"] = {k: v for k, v in step["x-skink"].items() if k != "seen"}
                    step["x-skink"]["source"] = "community"
    ext = body.get("x-skink")
    if isinstance(ext, dict) and isinstance(ext.get("guide"), dict):
        ext["guide"] = {**ext["guide"], **label}
    return body


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
