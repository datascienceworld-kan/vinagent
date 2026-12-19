import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from vinagent.adapters import ChatAgent
from vinagent.live import (
    HumanParticipant,
    InMemoryConversationStore,
    JsonlConversationStore,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    history_from_events,
)
from vinagent.live.dispatcher import EventDispatcher
from vinagent.live.transports import ProtocolError, parse_client_message

from fakes import FakeAgent


def text(session, user, content):
    return LiveEvent(
        LiveEventType.TEXT_INPUT, session.session_id, user.participant_id, content
    )


def history_of(session):
    return [m.content for m in session.history.get_history()]


# ---------------------------------------------------------------------------
# Event serialization
# ---------------------------------------------------------------------------
def test_event_round_trip_and_unserializable_content():
    event = LiveEvent(
        LiveEventType.TEXT_DONE,
        "s1",
        "chat",
        content="hi",
        turn_id="t1",
        room_id="r1",
        metadata={"tags": {"a"}, "nested": {"n": 1}},
    )
    data = json.loads(json.dumps(event.to_dict()))
    restored = LiveEvent.from_dict(data)
    assert restored.event_id == event.event_id
    assert restored.created_at == event.created_at
    assert (restored.type, restored.content, restored.turn_id) == (
        LiveEventType.TEXT_DONE,
        "hi",
        "t1",
    )
    assert restored.metadata == {"tags": ["a"], "nested": {"n": 1}}

    audio = LiveEvent(LiveEventType.AUDIO_DELTA, "s1", "voice", content=b"\x00\x01")
    assert audio.to_dict()["content"] is None
    message = LiveEvent(LiveEventType.TOOL_RESULT, "s1", "chat", AIMessage(content="x"))
    assert message.to_dict()["content"] == "x"


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["memory", "jsonl"])
def test_store_append_load_delete(kind, tmp_path):
    store = (
        InMemoryConversationStore()
        if kind == "memory"
        else JsonlConversationStore(tmp_path / "conv")
    )
    events = [
        LiveEvent(LiveEventType.TEXT_INPUT, "s1", "alice", "hello"),
        LiveEvent(LiveEventType.TEXT_DONE, "s1", "chat", "hi there"),
        LiveEvent(LiveEventType.TEXT_INPUT, "s2", "bob", "yo"),
    ]
    for e in events:
        store.append(e)

    assert [e.content for e in store.load("s1")] == ["hello", "hi there"]
    assert store.load("missing") == []
    assert sorted(store.session_ids()) == ["s1", "s2"]
    assert store.exists("s2")
    assert store.delete("s2") is True and store.delete("s2") is False
    assert store.session_ids() == ["s1"]


def test_jsonl_store_unsafe_ids_and_corrupt_lines(tmp_path):
    store = JsonlConversationStore(tmp_path)
    evil = "../../etc/passwd"
    store.append(LiveEvent(LiveEventType.TEXT_INPUT, evil, "alice", "x"))
    path = store.path_for(evil)
    assert path.parent == tmp_path and path.name.startswith("sha256-")
    assert store.session_ids() == [evil]

    with open(path, "a") as f:
        f.write("{not json\n\n")
    store.append(LiveEvent(LiveEventType.TEXT_DONE, evil, "chat", "y"))
    assert [e.content for e in store.load(evil)] == ["x", "y"]


def test_history_from_events_skips_handoffs_and_non_text():
    events = [
        LiveEvent(LiveEventType.SESSION_STARTED, "s", "system", {"owner_id": "a"}),
        LiveEvent(LiveEventType.TEXT_INPUT, "s", "alice", "question"),
        LiveEvent(LiveEventType.TEXT_DONE, "s", "chat", "@billing please check"),
        LiveEvent(
            LiveEventType.TEXT_INPUT,
            "s",
            "chat",
            "@billing please check",
            metadata={"handoff_from": "chat"},
        ),
        LiveEvent(LiveEventType.TEXT_DONE, "s", "billing", "done"),
        LiveEvent(LiveEventType.AUDIO_INPUT, "s", "alice", None),
    ]
    messages = history_from_events(events).get_history()
    assert [(type(m), m.content) for m in messages] == [
        (HumanMessage, "question"),
        (AIMessage, "@billing please check"),
        (AIMessage, "done"),
    ]
    assert messages[2].name == "billing"


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------
@pytest.fixture
def stored_room(tmp_path):
    room = LiveChatRoom(
        name="Support", room_id="room-1", store=JsonlConversationStore(tmp_path)
    )
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    return room


@pytest.mark.asyncio
async def test_session_is_recorded_and_resumed(stored_room, tmp_path):
    alice = HumanParticipant("alice")
    session = await stored_room.create_session(user=alice, session_id="conv-1")
    await stored_room.send(text(session, alice, "first"))
    await stored_room.end_session("conv-1")

    recorded = [e.type for e in stored_room.store.load("conv-1")]
    assert LiveEventType.TEXT_DELTA not in recorded
    assert recorded[-1] == LiveEventType.SESSION_ENDED

    # a new room object over the same files, as after a restart
    room2 = LiveChatRoom(
        name="Support", room_id="room-1", store=JsonlConversationStore(tmp_path)
    )
    room2.register(ChatAgent(FakeAgent(), participant_id="chat"))
    alice2 = HumanParticipant("alice")
    resumed = await room2.create_session(user=alice2, session_id="conv-1", resume=True)

    assert resumed.resumed
    assert history_of(resumed) == ["first", "echo:first"]
    assert [
        e.content for e in resumed.transcript if e.type == LiveEventType.TEXT_DONE
    ] == ["echo:first"]
    await room2.send(text(resumed, alice2, "second"))
    assert history_of(resumed)[-2:] == ["second", "echo:second"]
    started = [
        e for e in room2.store.load("conv-1") if e.type == LiveEventType.SESSION_STARTED
    ]
    assert [e.content["resumed"] for e in started] == [False, True]


@pytest.mark.asyncio
async def test_resume_rules(stored_room):
    alice = HumanParticipant("alice")
    await stored_room.create_session(user=alice, session_id="conv-1")
    await stored_room.end_session("conv-1")

    with pytest.raises(ValueError):  # would silently append to an old log
        await stored_room.create_session(user=alice, session_id="conv-1")
    with pytest.raises(PermissionError):
        await stored_room.create_session(
            user=HumanParticipant("mallory"), session_id="conv-1", resume=True
        )
    other_room = LiveChatRoom(name="Other", store=stored_room.store)
    with pytest.raises(PermissionError):
        await other_room.create_session(user=alice, session_id="conv-1", resume=True)
    # resume=True on an unknown id simply starts a new session
    fresh = await stored_room.create_session(user=alice, session_id="new", resume=True)
    assert not fresh.resumed
    assert stored_room.sessions.keys() == {"new"}


@pytest.mark.asyncio
async def test_store_failure_does_not_break_session(caplog):
    class BrokenStore(InMemoryConversationStore):
        def append(self, event):
            raise OSError("disk full")

    room = LiveChatRoom(name="R", store=BrokenStore())
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)
    outputs = await room.send(text(session, alice, "hi"))
    assert outputs[-1].content == "echo:hi"
    assert "Failed to store event" in caplog.text


# ---------------------------------------------------------------------------
# Bounded subscriptions
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_subscription_overflow_drops_slow_subscriber():
    dispatcher = EventDispatcher()
    calls = []
    slow = dispatcher.subscribe(max_queue=2, on_overflow=lambda: calls.append(1))
    fast = dispatcher.subscribe()
    for i in range(3):
        dispatcher.publish(LiveEvent(LiveEventType.TEXT_DELTA, "s", "a", str(i)))

    assert slow.overflowed and slow.closed and calls == [1]
    assert [e async for e in slow] == []  # pending events were discarded
    assert dispatcher.subscriber_count == 1
    assert fast.pending == 3 and not fast.overflowed


# ---------------------------------------------------------------------------
# Client protocol
# ---------------------------------------------------------------------------
def test_parse_client_messages():
    msg = parse_client_message(
        json.dumps(
            {
                "type": "text.input",
                "content": "hi",
                "turn_id": "t1",
                "metadata": {"to": "chat"},
            }
        )
    )
    assert (msg.type, msg.content, msg.turn_id, msg.metadata) == (
        "text.input",
        "hi",
        "t1",
        {"to": "chat"},
    )
    assert (
        parse_client_message('{"type": "turn.cancel", "turn_id": "t1"}').turn_id == "t1"
    )
    assert parse_client_message('{"type": "ping"}').type == "ping"
    assert parse_client_message('{"type": "session.end"}').type == "session.end"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[1, 2]",
        '{"type": "hack"}',
        '{"type": "text.input"}',
        '{"type": "text.input", "content": "   "}',
        '{"type": "text.input", "content": 5}',
        '{"type": "text.input", "content": "x", "metadata": []}',
        '{"type": "text.input", "content": "x", "turn_id": 3}',
        '{"type": "turn.cancel"}',
    ],
)
def test_parse_client_message_rejects_invalid(raw):
    with pytest.raises(ProtocolError):
        parse_client_message(raw)


def test_parse_client_message_length_limit():
    with pytest.raises(ProtocolError):
        parse_client_message(
            json.dumps({"type": "text.input", "content": "x" * 11}), max_chars=10
        )
