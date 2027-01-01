"""The other agent may not know that someone already saved a Forget."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import mcp.types as types
import pytest
import test_forget_on_request
from conftest import mcp_client
from test_forget_on_request import FORGET_JOB, JOB
from test_no_secrets import ASKED, _asks, _said

from skink_memory.memory_list import MemoryList
from skink_memory.omp_exchange import export_bundle, import_bundle

memory = test_forget_on_request.memory


@pytest.mark.parametrize('forgot, repeated, visible', [
    ('2026-11-03T10:00:00Z', '2026-11-03T10:00:01Z', True),
    ('2026-11-03T10:00:00Z', '2026-11-03T12:00:00+02:00', False),
    ('2026-11-03T10:00:00Z', '2026-11-02T10:00:00Z', False),  # clock moved back
    ('2026-11-03T10:00:00Z', None, False),
    ('2026-11-03T10:00:00Z', 'unknown', False),
    (None, '2026-11-04T10:00:00Z', False),
    ('unknown', '2026-11-04T10:00:00Z', False),
])
def test_repetition_must_be_provably_newer(memory, forgot, repeated, visible):
    def say(content, at):
        source = {'source': 'user_turn'}
        if at is not None:
            source['at'] = at
        memory.engine.retain(content, metadata={'skink/provenance': source})

    memory.say(JOB)
    say(FORGET_JOB, forgot)
    assert memory.recalled()[JOB]
    say(JOB, repeated)
    assert memory.recalled()[JOB] is not visible


def test_a_late_repeat_after_undo_and_a_second_forget(memory):
    memory.say(JOB)
    listed = MemoryList(memory.folder)
    row, = listed.list()['memories']
    memory.say(FORGET_JOB)
    assert memory.recalled()[JOB]
    with patch('skink_memory.engine.forgotten.datetime') as clock:
        clock.fromtimestamp = datetime.fromtimestamp
        clock.now.return_value = datetime(2026, 11, 3, tzinfo=UTC)
        assert listed.restore(row['id'])['memory']['content'] == JOB
        clock.now.return_value = datetime(2026, 11, 5, tzinfo=UTC)
        assert listed.forget(row['id'])['forgotten']
    # Typed on day four, after the undo but before the list Forget.
    memory.day = 3
    memory.say(JOB)
    assert memory.recalled()[JOB]
    assert listed.list()['memories'] == []


def test_a_forget_tied_with_the_fact_counts_from_when_it_was_typed(memory):
    def say(content, chat, day):
        source = {'source': 'user_turn', 'chat_id': chat, 'at': f'2026-11-0{day}T00:00:00Z'}
        memory.engine.retain(content, metadata={'skink/provenance': source})

    say(JOB, 'a', 1)
    with patch('skink_memory.engine.forgotten.datetime') as clock:
        clock.fromtimestamp = datetime.fromtimestamp
        clock.now.return_value = datetime(2026, 11, 3, tzinfo=UTC)
        say(FORGET_JOB, 'b', 1)
    assert memory.recalled()[JOB]
    # A third message between the request and its processing wins.
    say(JOB, 'a', 2)
    assert not memory.recalled()[JOB]


@pytest.mark.parametrize('at, visible', [
    (None, False), ('bad', False), ('2026-11-03T00:00:00Z', False),
    ('2026-11-02T02:00:00+02:00', False),  # same instant as the repeat
    ('2026-11-01T12:00:00Z', True),
])
def test_an_imported_mark_without_a_linked_request(memory, at, visible):
    memory.say(JOB)
    store = memory.engine._load_canonical_store()
    record, = store.records
    record.metadata['skink/provenance']['source'] = 'import'
    record.metadata['skink/forgotten'] = {} if at is None else {'at': at}
    memory.engine._save_canonical_store(store)
    memory.say(JOB)
    assert memory.recalled()[JOB] is not visible
    if not visible:
        raw, = memory.engine._load_raw_store().records
        canonical, = memory.engine._load_canonical_store().records
        assert raw.metadata['skink/provenance']['at'] == '2026-11-01T00:00:00Z'
        assert 'skink/forgotten' in canonical.metadata


@pytest.mark.parametrize('edited', [False, True])
async def test_a_delayed_save_cannot_undo_forget_from_the_list(tmp_path, edited):
    # Agent A has already been given this sentence when the person uses the
    # list. Its retain arrives only afterwards, with no late flag.
    fact = 'My dog is called Biscuit.'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        async def listed():
            return (await session.call_tool('memory_list', {})).structuredContent['memories']

        async def retain(meta):
            result = await session.call_tool('retain', {'content': fact}, meta=meta)
            assert not result.isError, result

        await retain(_said(1))
        row, = await listed()
        if edited:
            fact = 'My dog is called Waffle.'
            result = await session.call_tool('memory_edit', {'id': row['id'], 'content': fact}, meta=_said(2))
            row = result.structuredContent['memory']
        delayed = _said(3)
        delayed['skink/provenance']['at'] = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
        assert (await session.call_tool('memory_forget', {'id': row['id']})).structuredContent == {'forgotten': True}
        assert await listed() == []
        await retain(delayed)
        assert await listed() == [], 'a delayed repetition reversed the list Forget'
        fresh = _said(4)
        fresh['skink/provenance']['at'] = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
        await retain(fresh)
        # Without a model, a repetition is always saved beside the first.
        assert {entry['content'] for entry in await listed()} == {fact}


async def test_a_second_chat_cannot_undo_a_newer_forget(tmp_path):
    fact = 'Karl runs a bakery.'
    judge = _asks({'Karl has a bakery': [fact], 'Forget Karl': [f'{ASKED}Karl.']}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        async def say(day, words, chat):
            meta = _said(day)
            meta['skink/provenance']['chat_id'] = chat
            response = await session.call_tool('retain', {'content': words}, meta=meta)
            assert not response.isError, response

        async def listed():
            result = await session.call_tool('memory_list', {})
            return {row['content'] for row in result.structuredContent['memories']}

        await say(1, 'Karl has a bakery', 'a')
        assert await listed() == {fact}
        await say(3, 'Forget Karl', 'b')
        assert await listed() == set()
        # Neither agent sets late. The first agent started saving on day 2,
        # but it couldn't reach the service until the other one finished.
        await say(2, 'Karl has a bakery', 'a')
        assert await listed() == set(), 'older repetition reversed the Forget'
        await say(3, 'Karl has a bakery', 'a')
        assert await listed() == set(), 'the same instant is ambiguous'
        await say(4, 'Karl has a bakery', 'a')
        assert await listed() == {fact}


KARL, JULIE, CELLO = 'Karl runs a bakery.', 'I like Julie.', 'I play the cello.'


def _ago(hours):
    meta = _said(1)
    meta['skink/provenance']['at'] = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
    return meta


async def _listed(session):
    return [row['content'] for row in (await session.call_tool('memory_list', {})).structuredContent['memories']]


async def _forget(session, content):
    rows = (await session.call_tool('memory_list', {})).structuredContent['memories']
    [found] = [row['id'] for row in rows if row['content'] == content]
    assert (await session.call_tool('memory_forget', {'id': found})).structuredContent == {'forgotten': True}


async def test_what_an_older_message_says_besides_is_saved(tmp_path):
    """Karl was forgotten before it was typed, Julie after, the cello never."""
    words = f'{KARL} {JULIE} {CELLO}'
    judge = _asks({words: [KARL, JULIE, CELLO], 'Forget Karl.': [f'{ASKED}Karl.'], KARL: [KARL], JULIE: [JULIE]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        for hours, said in ((6, KARL), (6, JULIE), (4, 'Forget Karl.')):
            await session.call_tool('retain', {'content': said}, meta=_ago(hours))
        await _forget(session, JULIE)
        saved = await session.call_tool('retain', {'content': words}, meta=_ago(3))
        assert saved.structuredContent == {'stored': True}
        assert sorted(await _listed(session)) == [CELLO, KARL]


async def test_an_older_message_still_forgets_what_it_asks_to(tmp_path):
    devon, words = 'Devon is a plumber.', f'{KARL} Forget Devon.'
    judge = _asks({words: [KARL, f'{ASKED}Devon.'], devon: [devon], KARL: [KARL]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': devon}, meta=_ago(6))
        await session.call_tool('retain', {'content': KARL}, meta=_ago(5))
        await _forget(session, KARL)
        await session.call_tool('retain', {'content': words}, meta=_ago(3))
        assert await _listed(session) == []


async def test_a_forgotten_edit_stays_forgotten_in_the_models_words(tmp_path):
    old, new = 'My dog is called Biscuit.', 'My dog is called Waffle.'
    judge = _asks({old: [old], new: ["The user's dog is called Waffle."]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': old}, meta=_ago(5))
        [row] = (await session.call_tool('memory_list', {})).structuredContent['memories']
        await session.call_tool('memory_edit', {'id': row['id'], 'content': new}, meta=_ago(4))
        await _forget(session, new)
        await session.call_tool('retain', {'content': new}, meta=_ago(2))
        assert await _listed(session) == []


async def test_repeats_without_a_model_are_saved_as_before(tmp_path):
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        for hours, said in ((5, JULIE), (4, CELLO), (3, JULIE)):
            await session.call_tool('retain', {'content': said}, meta=_ago(hours))
        assert sorted(await _listed(session)) == [JULIE, JULIE, CELLO]


@pytest.mark.parametrize('late', [False, True])
async def test_the_newest_request_to_forget_counts(tmp_path, late):
    """A memory that's already marked keeps the time of its first mark."""
    judge = _asks({KARL: [KARL], 'Forget Karl.': [f'{ASKED}Karl.']}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        for day, said in ((1, KARL), (2, 'Forget Karl.'), (4, 'Forget Karl.')):
            await session.call_tool('retain', {'content': said}, meta=_said(day))
        await session.call_tool('retain', {'content': KARL, 'late': late}, meta=_said(3))
        assert await _listed(session) == []
        await session.call_tool('retain', {'content': KARL}, meta=_said(5))
        assert await _listed(session) == [KARL]


async def test_without_a_model_only_what_was_forgotten_before_comes_back_late(tmp_path):
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        for day, said in ((1, KARL), (2, 'Forget Karl.')):
            await session.call_tool('retain', {'content': said}, meta=_said(day))
        assert KARL not in await _listed(session)
        for said in (CELLO, KARL):
            await session.call_tool('retain', {'content': said, 'late': True}, meta=_said(3))
        listed = await _listed(session)
        assert KARL in listed and CELLO not in listed


@pytest.mark.parametrize('again', [[JULIE], [CELLO]])
async def test_a_message_that_also_said_something_forgotten_can_repeat_the_rest(tmp_path, again):
    """The model can write fewer facts the second time, also only the one
    that has been forgotten since."""
    both = f'{JULIE} {CELLO}'
    facts = {both: [JULIE, CELLO], 'Forget Julie.': [f'{ASKED}Julie.']}
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=_asks(facts, [])) as session:
        await session.call_tool('retain', {'content': both}, meta=_ago(6))
        await session.call_tool('retain', {'content': 'Forget Julie.'}, meta=_ago(5))
        await _forget(session, CELLO)
        facts[both] = again
        await session.call_tool('retain', {'content': both}, meta=_ago(3))
        assert await _listed(session) == [JULIE]


async def test_a_mark_whose_time_cannot_be_used_stops_nothing_else(tmp_path):
    fact = 'Karl lives in Leith.'
    async with mcp_client(backend='milamem', storage=tmp_path / 'a') as session:
        await session.call_tool('retain', {'content': fact}, meta=_ago(9))
        await _forget(session, fact)
    bundle = export_bundle(tmp_path / 'a')
    [memory] = [row for row in bundle['memories'] if 'skink.forgotten' in row]
    memory['skink.forgotten'] = {'at': '0001-01-01T00:00:00+01:00'}
    import_bundle(bundle, tmp_path / 'b')
    async with mcp_client(backend='milamem', storage=tmp_path / 'b') as session:
        for said in (CELLO, fact):
            assert not (await session.call_tool('retain', {'content': said}, meta=_ago(0))).isError
        assert await _listed(session) == [CELLO]


async def test_a_request_still_forgets_every_copy_of_what_it_states(tmp_path):
    debt = 'The user is in debt.'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        for hours in (6, 5):
            await session.call_tool('retain', {'content': debt}, meta=_ago(hours))
        rows = (await session.call_tool('memory_list', {})).structuredContent['memories']
        assert len(rows) == 2
        await session.call_tool('memory_forget', {'id': rows[0]['id']})
    judge = _asks({"Forget that I'm in debt.": [debt]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': "Forget that I'm in debt."}, meta=_ago(3))
        assert await _listed(session) == []


async def test_another_chats_request_at_the_same_moment_is_not_the_same_message(tmp_path):
    fact = 'Karl lives in Leith.'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        same = _ago(5)
        await session.call_tool('retain', {'content': fact}, meta=same)
        other = {'skink/provenance': {**same['skink/provenance'], 'chat_id': 'another'}}
        await session.call_tool('retain', {'content': f'Forget that {fact}'}, meta=other)
        await _forget(session, fact)
        await session.call_tool('retain', {'content': fact}, meta=_ago(3))
        assert await _listed(session) == []


@pytest.mark.parametrize('marked_before_import', [True, False])
async def test_records_from_one_import_are_not_one_message(tmp_path, marked_before_import):
    fact = 'Karl lives in Leith.'
    async with mcp_client(backend='milamem', storage=tmp_path / 'a') as session:
        await session.call_tool('retain', {'content': fact}, meta=_ago(9))
        await session.call_tool('retain', {'content': f'Forget that {fact}'}, meta=_ago(8))
        if marked_before_import:
            await _forget(session, fact)
    bundle = export_bundle(tmp_path / 'a')
    between = _ago(0)
    import_bundle(bundle, tmp_path / 'b')
    async with mcp_client(backend='milamem', storage=tmp_path / 'b') as session:
        if marked_before_import:
            # Said after it was forgotten, though before the import.
            await session.call_tool('retain', {'content': fact}, meta=between)
            assert set(await _listed(session)) == {fact}
        else:
            between = _ago(0)
            await _forget(session, fact)
            await session.call_tool('retain', {'content': fact}, meta=between)
            assert await _listed(session) == []


@pytest.mark.parametrize('hours, shown', [(9, False), (6, False), (2, True)])
@pytest.mark.parametrize('imported', [False, True])
async def test_an_imported_request_counts_from_when_it_was_typed(tmp_path, imported, hours, shown):
    """What's forgotten keeps the time of the first request. Only the second one
    itself tells that the fact was asked to be forgotten again."""
    async with mcp_client(backend='milamem', storage=tmp_path / 'a') as session:
        for content, ago in [(KARL, 10), ('Forget Karl.', 8), ('Forget Karl.', 4)]:
            await session.call_tool('retain', {'content': content}, meta=_ago(ago))
        assert KARL not in await _listed(session)
    late, store = _ago(hours), tmp_path / 'a'
    if imported:
        import_bundle(export_bundle(store), tmp_path / 'b')
        store = tmp_path / 'b'
    async with mcp_client(backend='milamem', storage=store) as session:
        await session.call_tool('retain', {'content': KARL}, meta=late)
        assert (KARL in await _listed(session)) == shown


async def test_what_else_an_older_message_says_is_still_checked(tmp_path):
    both = f'{JULIE} {CELLO}'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        await session.call_tool('retain', {'content': JULIE}, meta=_ago(6))
        await session.call_tool('retain', {'content': CELLO}, meta=_ago(2))
        await _forget(session, JULIE)
    judge = _asks({both: [JULIE, CELLO]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': both}, meta=_ago(3))
        found = await session.call_tool('recall', {'query': 'What do I play?', 'checked_only': True})
        assert [m['content'] for m in found.structuredContent['memories'] if not m.get('forgotten')] == [CELLO]


async def test_a_repeated_message_keeps_what_it_asks_to_forget(tmp_path):
    words, devon = f'{KARL} Forget Devon.', 'Devon is a plumber.'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        await session.call_tool('retain', {'content': words}, meta=_ago(6))
        await _forget(session, words)
        await session.call_tool('retain', {'content': devon}, meta=_ago(4))
        await session.call_tool('retain', {'content': words}, meta=_ago(3))
        assert devon not in await _listed(session)


async def test_after_the_clock_moves_back(tmp_path):
    """A repetition is then dated before the request, so it stays forgotten,
    and the caller is told. In other words it's kept, but as something said
    before that request: forgotten too, until it's said later.

    On the branch this order comes from, the other words showed at once. They
    can't be told from an older message that arrives late (SKK-569), and what
    someone asked to forget mustn't come back with one."""
    other = 'Karl owns a bakery.'
    judge = _asks({KARL: [KARL], other: [other], 'Forget Karl.': [f'{ASKED}Karl.']}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': KARL}, meta=_ago(5))
        [row] = (await session.call_tool('memory_list', {})).structuredContent['memories']
        await session.call_tool('retain', {'content': 'Forget Karl.'}, meta=_ago(1))
        reply = (await session.call_tool('retain', {'content': KARL}, meta=_ago(2))).structuredContent
        assert reply['stored'] is False and reply['reason'].startswith('Too late:')
        assert await _listed(session) == []
        assert (await session.call_tool('retain', {'content': other}, meta=_ago(2))).structuredContent == {'stored': True}
        assert await _listed(session) == []
        await session.call_tool('retain', {'content': other}, meta=_ago(0))
        assert await _listed(session) == [other]
        await session.call_tool('memory_restore', {'id': row['id']})
        assert sorted(await _listed(session)) == [other, KARL]


def _knows(facts, about):
    """A model that says a request to forget is about these, and no others."""
    keeps = _asks(facts, [])

    async def answer(context, params):
        text = ''.join(message.content.text for message in params.messages)
        if text.startswith('REQUEST: '):
            notes = text.split('\nNOTES:\n')[1].splitlines()
            same = [number for number, line in enumerate(notes, 1) if line.split('. ', 1)[1] in about]
            return types.CreateMessageResult(role='assistant', content=types.TextContent(type='text', text=json.dumps({'longer_names': [], 'same': same})), model='test')
        if not text.startswith('NEW: '):
            return await keeps(context, params)
        new, earlier = text.split('\nEARLIER:\n')
        changed, other = [], []
        for number, line in enumerate(earlier.splitlines(), 1):
            (changed if ASKED in new and line.split('. ', 1)[1] in about else other).append(number)
        reply = {'new_is_about': 'x', 'something_else': other, 'still_true': [], 'changed': changed}
        return types.CreateMessageResult(role='assistant', content=types.TextContent(type='text', text=json.dumps(reply)), model='test')

    return answer


@pytest.mark.parametrize('said, in_time, afterwards', [
    ('The user is learning the cello.', True, True),
    ('The bakery on Leith Walk opens at eight.', True, True),
    # Perhaps another Karl, so the model is asked. Here it says he's the same.
    ('Karl Berg owns a bakery.', False, False),
    # Nobody is named, so only the model can tell. In time it's asked only about
    # what resembles the request.
    ("The user's neighbor owns a bakery.", True, False),
    # Other people, though they're much like what was forgotten.
    ('Karla owns a bakery.', True, True),
    ('Karl-Heinz owns a bakery.', True, True),
    # And what that costs: the same thing in other words, if the model says no.
    ("The user's friend runs a bakery.", True, True),
])
@pytest.mark.parametrize('late', [True, False])
async def test_what_a_request_to_forget_hides(tmp_path, said, in_time, afterwards, late):
    """A message typed before it, that arrives in time or afterwards. It's hidden
    if it has the name in the request, or if the model says that's about it."""
    shown = afterwards if late else in_time
    facts = {KARL: [KARL], said: [said], 'Forget Karl.': [f'{ASKED}Karl.']}
    judge = _knows(facts, {KARL, 'Karl Berg owns a bakery.', "The user's neighbor owns a bakery."})
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        messages = [('Forget Karl.', 1), (said, 2)] if late else [(said, 2), ('Forget Karl.', 1)]
        for content, hours in [(KARL, 5), *messages]:
            await session.call_tool('retain', {'content': content}, meta=_ago(hours))
        assert await _listed(session) == ([said] if shown else [])
        # Hidden, it's in no list, so nobody can restore it there. Said again
        # later it shows, whoever it's about.
        await session.call_tool('retain', {'content': said}, meta=_ago(0))
        assert await _listed(session) == [said]


async def test_copies_forgotten_at_different_times_are_told_apart(tmp_path):
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        for hours in (6, 5):
            await session.call_tool('retain', {'content': KARL}, meta=_ago(hours))
        rows = (await session.call_tool('memory_list', {})).structuredContent['memories']
        await session.call_tool('memory_forget', {'id': rows[0]['id']})
        between = _ago(0)
        await session.call_tool('memory_forget', {'id': rows[1]['id']})
        assert await _listed(session) == []
        await session.call_tool('retain', {'content': KARL}, meta=between)
        listed = (await session.call_tool('memory_list', {})).structuredContent['memories']
        assert rows[0]['id'] in [row['id'] for row in listed]
        assert rows[1]['id'] not in [row['id'] for row in listed]


async def test_a_message_forgotten_whole_can_still_repeat_one_of_its_facts(tmp_path):
    both = f'{JULIE} {CELLO}'
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        await session.call_tool('retain', {'content': JULIE}, meta=_ago(6))
        await session.call_tool('retain', {'content': both}, meta=_ago(5))
        await _forget(session, JULIE)
        between = _ago(0)
        await _forget(session, both)
    judge = _asks({both: [JULIE, CELLO]}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=judge) as session:
        await session.call_tool('retain', {'content': both}, meta=between)
        assert sorted(await _listed(session)) == [JULIE, CELLO]


async def test_an_older_message_does_not_rewrite_a_newer_edit(tmp_path):
    old, new = (f"The user's project page is https://example.org/{page}." for page in ('Docs', 'docs'))
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        await session.call_tool('retain', {'content': old}, meta=_ago(6))
        [row] = (await session.call_tool('memory_list', {})).structuredContent['memories']
        await session.call_tool('memory_edit', {'id': row['id'], 'content': new}, meta=_ago(2))
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=_asks({old: [old]}, [])) as session:
        await session.call_tool('retain', {'content': old}, meta=_ago(4))
        assert await _listed(session) == [new]


DOCS, LOWER = 'My project page is https://example.org/Docs.', 'My project page is https://example.org/docs.'


@pytest.mark.parametrize('model', [True, False])
async def test_an_older_message_that_differs_in_capitals_is_saved(tmp_path, model):
    """It can be another address. The forgotten one stays forgotten."""
    judge = {'llm': 'client', 'sampling_callback': _asks({LOWER: ["The user's project page is https://example.org/docs."]}, [])}
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        await session.call_tool('retain', {'content': 'My project page is new.'}, meta=_ago(6))
        [row] = (await session.call_tool('memory_list', {})).structuredContent['memories']
        await session.call_tool('memory_edit', {'id': row['id'], 'content': DOCS}, meta=_ago(5))
        await _forget(session, DOCS)
    async with mcp_client(backend='milamem', storage=tmp_path, **(judge if model else {})) as session:
        await session.call_tool('retain', {'content': LOWER}, meta=_ago(3))
        listed = await _listed(session)
        assert listed == ["The user's project page is https://example.org/docs." if model else LOWER]
