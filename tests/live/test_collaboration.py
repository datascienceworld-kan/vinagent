import pytest
from langchain_core.messages import AIMessage

from vinagent.adapters import ChatAgent
from vinagent.live import (
    HumanParticipant,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    Orchestrator,
)

from fakes import FakeAgent


def says(reply):
    """FakeAgent whose answer is always ``reply``."""
    return FakeAgent(script=[AIMessage(content=reply)])


def text(session, user, content):
    return LiveEvent(
        LiveEventType.TEXT_INPUT, session.session_id, user.participant_id, content
    )


def done(outputs):
    return [
        (e.sender_id, e.content) for e in outputs if e.type == LiveEventType.TEXT_DONE
    ]


@pytest.fixture
def alice():
    return HumanParticipant("alice")


async def make_room(agents, max_handoffs, alice, **kwargs):
    room = LiveChatRoom(name="Team")
    for agent_id, fake in agents.items():
        room.register(ChatAgent(fake, participant_id=agent_id), priority=len(agents))
    room._orchestrator = Orchestrator(room, max_handoffs=max_handoffs, **kwargs)
    session = await room.create_session(user=alice, agents=[next(iter(agents))])
    return room, session


@pytest.mark.asyncio
async def test_handoffs_are_off_by_default(alice):
    room, session = await make_room(
        {"support": says("let me ask @billing"), "billing": says("refund ok")},
        max_handoffs=0,
        alice=alice,
    )
    outputs = await room.send(text(session, alice, "refund?"))
    assert done(outputs) == [("support", "let me ask @billing")]


@pytest.mark.asyncio
async def test_mention_in_reply_hands_off_to_other_agent(alice):
    room, session = await make_room(
        {"support": says("let me ask @billing"), "billing": says("refund approved")},
        max_handoffs=2,
        alice=alice,
    )
    user_event = text(session, alice, "refund?")
    outputs = await room.send(user_event)

    assert done(outputs) == [
        ("support", "let me ask @billing"),
        ("billing", "refund approved"),
    ]
    handoff = next(
        e for e in outputs if e.type == LiveEventType.TEXT_INPUT and e.metadata
    )
    assert handoff.sender_id == "support"
    assert handoff.metadata == {
        "handoff_from": "support",
        "handoff_to": ["billing"],
        "handoff_depth": 1,
        "parent_turn_id": user_event.turn_id,
    }
    assert "billing" in session.participants  # activated by the handoff
    # clients see the agent-to-agent message in the transcript
    inputs = [
        (e.sender_id, e.content)
        for e in session.transcript
        if e.type == LiveEventType.TEXT_INPUT
    ]
    assert inputs == [("alice", "refund?"), ("support", "let me ask @billing")]


@pytest.mark.asyncio
async def test_handoff_depth_limit_stops_ping_pong(alice):
    room, session = await make_room(
        {"a": says("over to @b"), "b": says("back to @a")},
        max_handoffs=3,
        alice=alice,
    )
    outputs = await room.send(text(session, alice, "start"))

    assert [sender for sender, _ in done(outputs)] == ["a", "b", "a", "b"]
    depths = [
        e.metadata["handoff_depth"]
        for e in outputs
        if e.type == LiveEventType.TEXT_INPUT
    ]
    assert depths == [1, 2, 3]


@pytest.mark.asyncio
async def test_self_mentions_and_unknown_agents_do_not_hand_off(alice):
    room, session = await make_room(
        {"a": says("I am @a and I asked @nobody"), "b": says("unused")},
        max_handoffs=2,
        alice=alice,
    )
    outputs = await room.send(text(session, alice, "hi"))
    assert done(outputs) == [("a", "I am @a and I asked @nobody")]


@pytest.mark.asyncio
async def test_handoff_to_several_agents(alice):
    room, session = await make_room(
        {
            "lead": says("@research and @writer, please help"),
            "research": says("facts"),
            "writer": says("draft"),
        },
        max_handoffs=1,
        alice=alice,
    )
    outputs = await room.send(text(session, alice, "write a report"))
    assert done(outputs) == [
        ("lead", "@research and @writer, please help"),
        ("research", "facts"),
        ("writer", "draft"),
    ]
