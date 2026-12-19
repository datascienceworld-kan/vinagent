import asyncio

import pytest

from vinagent.adapters import ChatAgent
from vinagent.live import (
    HumanParticipant,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    ParticipantStatus,
    RoomStatus,
    SessionStatus,
    TransportType,
)

from fakes import FakeAgent, collect


def say(session, user, text, turn_id=None):
    return LiveEvent(
        LiveEventType.TEXT_INPUT,
        session.session_id,
        user.participant_id,
        content=text,
        turn_id=turn_id,
    )


def history_of(session):
    return [m.content for m in session.history.get_history()]


async def drain(subscription):
    return [ev async for ev in subscription]


@pytest.fixture
def room():
    return LiveChatRoom(name="Customer Support")


@pytest.fixture
def chat():
    return ChatAgent(FakeAgent(), name="Chat Assistant", participant_id="chat")


# ---------------------------------------------------------------------------
# Room: agents and sessions
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_create_session_joins_user_and_agents(room, chat):
    room.register(chat)
    alice = HumanParticipant("alice")

    session = await room.create_session(
        user=alice, transport_type="websocket", metadata={"channel": "web"}
    )

    assert session.is_active
    assert session.room_id == room.room_id
    assert session.owner_id == "alice"
    assert session.transport_type == TransportType.WEBSOCKET
    assert set(session.participants) == {"alice", "chat"}
    assert room.get_session(session.session_id) is session
    assert alice.status == ParticipantStatus.ACTIVE
    # the agent got a context bound to this session and its user
    ctx = chat.get_context(session.session_id)
    assert ctx.user_id == "alice" and ctx.room_id == room.room_id
    assert ctx.history is session.history
    assert [e.type for e in session.transcript] == [
        LiveEventType.SESSION_STARTED,
        LiveEventType.PARTICIPANT_JOINED,
        LiveEventType.PARTICIPANT_JOINED,
    ]
    info = session.to_dict()
    assert info["status"] == "active" and info["metadata"] == {"channel": "web"}


@pytest.mark.asyncio
async def test_create_session_with_selected_agents(room, chat):
    other = ChatAgent(FakeAgent(), participant_id="other")
    room.register(chat)
    room.register(other)

    by_id = await room.create_session(user=HumanParticipant("u"), agents=["other"])
    by_obj = await room.create_session(user=HumanParticipant("v"), agents=[chat])

    assert set(by_id.participants) == {"u", "other"}
    assert set(by_obj.participants) == {"v", "chat"}


@pytest.mark.asyncio
async def test_register_validation(room, chat):
    room.register(chat)
    room.register(chat)  # same object again is fine
    with pytest.raises(ValueError):
        room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    with pytest.raises(ValueError):
        room.register(HumanParticipant("alice"))
    with pytest.raises(ValueError):
        await room.create_session(agents=["missing"])
    with pytest.raises(ValueError):  # same id as a registered agent, other object
        await room.create_session(
            agents=[ChatAgent(FakeAgent(), participant_id="chat")]
        )
    assert room.unregister("chat") is True
    assert room.unregister("chat") is False


@pytest.mark.asyncio
async def test_access_policy_rejects_user_and_leaves_no_session(room, chat):
    room = LiveChatRoom(
        name="VIP", access_policy=lambda p: p.participant_id.startswith("vip-")
    )
    room.register(chat)

    with pytest.raises(PermissionError):
        await room.create_session(user=HumanParticipant("guest"))
    assert room.sessions == {}
    assert chat.session_ids == set()  # no agent left joined to a dead session

    session = await room.create_session(user=HumanParticipant("vip-1"))
    assert session.is_active


@pytest.mark.asyncio
async def test_unregistered_agent_cannot_be_added_mid_session(room, chat):
    room.register(chat)
    session = await room.create_session(user=HumanParticipant("alice"))
    stranger = ChatAgent(FakeAgent(), participant_id="stranger")
    with pytest.raises(PermissionError):
        await session.add_participant(stranger)


@pytest.mark.asyncio
async def test_max_participants(chat):
    room = LiveChatRoom(name="Small", max_participants_per_session=2)
    room.register(chat)
    session = await room.create_session(user=HumanParticipant("alice"))
    with pytest.raises(RuntimeError):
        await session.add_participant(HumanParticipant("bob"))


# ---------------------------------------------------------------------------
# Session: dispatching turns and events
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dispatch_publishes_input_and_agent_events(room, chat):
    room.register(chat)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)
    sub = session.subscribe()

    outputs = await session.dispatch(say(session, alice, "hi", "t1"), to="chat")
    await session.end()
    received = await drain(sub)

    assert outputs[-1].type == LiveEventType.TEXT_DONE
    assert outputs[-1].content == "echo:hi"
    assert all(e.room_id == room.room_id and e.turn_id == "t1" for e in outputs)
    types = [e.type for e in received]
    assert types[0] == LiveEventType.TEXT_INPUT
    assert types.count(LiveEventType.TEXT_DELTA) == len("echo:hi")
    assert LiveEventType.TEXT_DONE in types
    assert types[-1] == LiveEventType.SESSION_ENDED
    # transcript keeps the conversation without streaming fragments
    conversation = [
        (e.type, e.content)
        for e in session.transcript
        if e.type in (LiveEventType.TEXT_INPUT, LiveEventType.TEXT_DONE)
    ]
    assert conversation == [
        (LiveEventType.TEXT_INPUT, "hi"),
        (LiveEventType.TEXT_DONE, "echo:hi"),
    ]
    assert LiveEventType.TEXT_DELTA not in [e.type for e in session.transcript]


@pytest.mark.asyncio
async def test_subscription_type_filter(room, chat):
    room.register(chat)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)
    sub = session.subscribe(types=[LiveEventType.TEXT_DONE])

    await session.dispatch(say(session, alice, "a"), to="chat")
    sub.close()

    assert [e.content for e in await drain(sub)] == ["echo:a"]
    assert session.dispatcher.subscriber_count == 0


@pytest.mark.asyncio
async def test_dispatch_validation(room, chat):
    room.register(chat)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)

    with pytest.raises(PermissionError):
        await session.dispatch(say(session, HumanParticipant("mallory"), "x"), "chat")
    with pytest.raises(ValueError):
        await session.dispatch(say(session, alice, "x"), to="nobody")
    with pytest.raises(ValueError):
        await session.dispatch(say(session, alice, "x"), to="alice")
    with pytest.raises(ValueError):
        session.publish(LiveEvent(LiveEventType.TEXT_INPUT, "other", "alice"))


@pytest.mark.asyncio
async def test_sessions_do_not_share_history_by_default(room, chat):
    room.register(chat)
    s1 = await room.create_session(user=HumanParticipant("alice"))
    s2 = await room.create_session(user=HumanParticipant("bob"))

    await asyncio.gather(
        s1.dispatch(say(s1, HumanParticipant("alice"), "one"), to="chat"),
        s2.dispatch(say(s2, HumanParticipant("bob"), "two"), to="chat"),
    )

    assert history_of(s1) == ["one", "echo:one"]
    assert history_of(s2) == ["two", "echo:two"]
    assert chat.get_context(s1.session_id).user_id == "alice"
    assert chat.get_context(s2.session_id).user_id == "bob"


@pytest.mark.asyncio
async def test_room_level_shared_history(chat):
    room = LiveChatRoom(name="Team", share_history_across_sessions=True)
    room.register(chat)
    alice, bob = HumanParticipant("alice"), HumanParticipant("bob")
    s1 = await room.create_session(user=alice)
    s2 = await room.create_session(user=bob)

    await s1.dispatch(say(s1, alice, "one"), to="chat")
    await s2.dispatch(say(s2, bob, "two"), to="chat")

    assert s1.history is s2.history is room.history
    assert history_of(s1) == ["one", "echo:one", "two", "echo:two"]


@pytest.mark.asyncio
async def test_second_agent_joins_mid_session_and_shares_session_history(room):
    """Text -> voice switch: a second adapter joins and sees the same conversation."""
    agent = FakeAgent()
    text = ChatAgent(agent, participant_id="text")
    second = ChatAgent(agent, participant_id="second")
    room.register(text)
    room.register(second)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice, agents=["text"])

    await session.dispatch(say(session, alice, "first"), to="text")
    await session.add_participant(second)
    await session.dispatch(say(session, alice, "second"), to="second")

    assert history_of(session) == ["first", "echo:first", "second", "echo:second"]
    assert second.get_context(session.session_id).history is session.history


@pytest.mark.asyncio
async def test_session_cancel_turn(room):
    gate = asyncio.Event()
    room.register(ChatAgent(FakeAgent(block_event=gate), participant_id="slow"))
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)

    task = asyncio.create_task(session.dispatch(say(session, alice, "q", "t1"), "slow"))
    await asyncio.sleep(0.01)
    assert await session.cancel("t1") is True
    outputs = await asyncio.wait_for(task, timeout=1)

    assert [e.type for e in outputs] == [LiveEventType.TURN_CANCELLED]
    assert await session.cancel("t1") is False


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_end_session_cancels_running_turn_and_cleans_up(room):
    gate = asyncio.Event()
    slow = ChatAgent(FakeAgent(block_event=gate), participant_id="slow")
    room.register(slow)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)
    sub = session.subscribe()

    task = asyncio.create_task(session.dispatch(say(session, alice, "q"), "slow"))
    await asyncio.sleep(0.01)
    await room.end_session(session.session_id)
    outputs = await asyncio.wait_for(task, timeout=1)
    received = await asyncio.wait_for(drain(sub), timeout=1)

    assert outputs[-1].type == LiveEventType.TURN_CANCELLED
    assert session.status == SessionStatus.ENDED
    assert session.ended_at is not None and session.duration >= 0
    assert session.participants == {}
    assert room.sessions == {}
    assert slow.session_ids == set() and slow.status == ParticipantStatus.LEFT
    assert alice.status == ParticipantStatus.LEFT
    types = [e.type for e in received]
    assert LiveEventType.TURN_CANCELLED in types
    # the cancelled turn is reported before participants leave
    assert types.index(LiveEventType.TURN_CANCELLED) < types.index(
        LiveEventType.PARTICIPANT_LEFT
    )
    assert types.count(LiveEventType.PARTICIPANT_LEFT) == 2
    assert types[-1] == LiveEventType.SESSION_ENDED
    with pytest.raises(RuntimeError):
        await session.dispatch(say(session, alice, "late"), "slow")
    with pytest.raises(ValueError):
        room.get_session(session.session_id)
    # subscribing after the end yields nothing and does not block
    assert await drain(session.subscribe()) == []
    await session.end()  # idempotent


@pytest.mark.asyncio
async def test_session_end_called_directly_is_forgotten_by_room(room, chat):
    room.register(chat)
    session = await room.create_session(user=HumanParticipant("alice"))
    await session.end()
    assert room.sessions == {}


@pytest.mark.asyncio
async def test_close_room_ends_all_sessions_and_blocks_new_work(chat):
    async with LiveChatRoom(name="Temp") as room:
        room.register(chat)
        s1 = await room.create_session(user=HumanParticipant("a"))
        s2 = await room.create_session(user=HumanParticipant("b"))
        assert chat.session_ids == {s1.session_id, s2.session_id}

    assert room.status == RoomStatus.CLOSED
    assert s1.status == s2.status == SessionStatus.ENDED
    assert room.sessions == {}
    assert chat.session_ids == set()
    with pytest.raises(RuntimeError):
        await room.create_session()
    with pytest.raises(RuntimeError):
        room.register(ChatAgent(FakeAgent(), participant_id="late"))
    await room.close()  # idempotent


@pytest.mark.asyncio
async def test_duplicate_session_id_rejected(room):
    await room.create_session(session_id="fixed")
    with pytest.raises(ValueError):
        await room.create_session(session_id="fixed")
