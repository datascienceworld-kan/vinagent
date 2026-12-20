import asyncio
from contextlib import aclosing

import pytest

from vinagent.adapters import AgentAdapter, ChatAgent
from vinagent.live import (
    AgentRegistry,
    BroadcastRouter,
    BusyPolicy,
    ChainRouter,
    FanOut,
    HumanParticipant,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    LLMRouter,
    MentionRouter,
    Modality,
    Orchestrator,
    PriorityRouter,
    StickyRouter,
)

from fakes import FakeAgent


class FakeVoiceAgent(AgentAdapter):
    """Audio-only adapter: treats the audio payload as already transcribed."""

    capabilities = frozenset({Modality.AUDIO})

    async def process(self, event):
        async with aclosing(
            self.run_turn(f"[voice]{event.content}", event.session_id, event.turn_id)
        ) as stream:
            async for out in stream:
                yield out


class RecordingLLM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if isinstance(self.answer, Exception):
            raise self.answer
        return type("Msg", (), {"content": self.answer})()


def described(description, **kwargs):
    agent = FakeAgent(**kwargs)
    agent.description = description
    return agent


def text(session, sender, content, **metadata):
    return LiveEvent(
        LiveEventType.TEXT_INPUT,
        session.session_id,
        sender.participant_id,
        content=content,
        metadata=metadata,
    )


def audio(session, sender, content):
    return LiveEvent(
        LiveEventType.AUDIO_INPUT, session.session_id, sender.participant_id, content
    )


def responders(outputs):
    return [e.sender_id for e in outputs if e.type == LiveEventType.TEXT_DONE]


def history_of(session):
    return [m.content for m in session.history.get_history()]


@pytest.fixture
def alice():
    return HumanParticipant("alice")


@pytest.fixture
def room():
    return LiveChatRoom(name="Support")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_registry_cards_and_discovery():
    registry = AgentRegistry()
    chat = ChatAgent(described("General helper"), participant_id="chat")
    billing = ChatAgent(FakeAgent(), participant_id="billing")
    voice = FakeVoiceAgent(FakeAgent(), participant_id="voice")

    card = registry.register(chat)
    registry.register(billing, description="Invoices", tags=["finance"], priority=5)
    registry.register(voice)

    assert card.description == "General helper"  # taken from the wrapped Agent
    assert card.modalities == frozenset({Modality.TEXT})
    assert [c.agent_id for c in registry.find(Modality.TEXT)] == ["billing", "chat"]
    assert [c.agent_id for c in registry.find(Modality.AUDIO)] == ["voice"]
    assert [c.agent_id for c in registry.find(tags=["finance"])] == ["billing"]
    assert [c.agent_id for c in registry.find(predicate=lambda c: c.priority == 0)] == [
        "chat",
        "voice",
    ]
    assert "chat" in registry and len(registry) == 3
    with pytest.raises(ValueError):
        registry.register(HumanParticipant("bob"))
    with pytest.raises(ValueError):
        registry.card("missing")


def test_room_agents_view_is_read_only(room):
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    assert list(room.agents) == ["chat"]
    with pytest.raises(TypeError):
        room.agents["x"] = None


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_default_routing_explicit_mention_then_priority(room, alice):
    room.register(
        ChatAgent(FakeAgent(), name="General Helper", participant_id="general")
    )
    room.register(ChatAgent(FakeAgent(), participant_id="billing"), priority=10)
    session = await room.create_session(user=alice)

    assert responders(await room.send(text(session, alice, "hi"))) == ["billing"]
    assert responders(await room.send(text(session, alice, "hi", to="general"))) == [
        "general"
    ]
    assert responders(await room.send(text(session, alice, "@general hello"))) == [
        "general"
    ]
    assert responders(await room.send(text(session, alice, "hey @GeneralHelper"))) == [
        "general"
    ]
    assert responders(await room.send(text(session, alice, "@nobody hi"))) == [
        "billing"
    ]


@pytest.mark.asyncio
async def test_multiple_mentions_answer_in_order(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="a"))
    room.register(ChatAgent(FakeAgent(), participant_id="b"))
    session = await room.create_session(user=alice)

    outputs = await room.send(text(session, alice, "@b and @a, thoughts? @b"))

    assert responders(outputs) == ["b", "a"]
    inputs = [e for e in session.transcript if e.type == LiveEventType.TEXT_INPUT]
    assert len(inputs) == 1  # the user's message is published once


@pytest.mark.asyncio
async def test_sticky_router_keeps_last_agent(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="main"), priority=1)
    room.register(ChatAgent(FakeAgent(), participant_id="expert"))
    room._orchestrator = Orchestrator(
        room, strategy=ChainRouter([MentionRouter(), StickyRouter(), PriorityRouter()])
    )
    session = await room.create_session(user=alice)

    assert responders(await room.send(text(session, alice, "hello"))) == ["main"]
    assert responders(await room.send(text(session, alice, "@expert help"))) == [
        "expert"
    ]
    assert responders(await room.send(text(session, alice, "and then?"))) == ["expert"]


@pytest.mark.asyncio
async def test_llm_router_uses_descriptions_and_falls_back(room, alice):
    room.register(
        ChatAgent(described("Answers general questions"), participant_id="general")
    )
    room.register(
        ChatAgent(FakeAgent(), participant_id="billing"),
        description="Invoices and refunds",
    )
    session = await room.create_session(user=alice)

    llm = RecordingLLM("billing")
    room._orchestrator = Orchestrator(
        room, strategy=ChainRouter([LLMRouter(llm), PriorityRouter()])
    )
    assert responders(await room.send(text(session, alice, "I need a refund"))) == [
        "billing"
    ]
    prompt = llm.calls[0][1][1]
    assert "general: fake - Answers general questions" in prompt
    assert "billing: fake - Invoices and refunds" in prompt
    assert "New message from alice: I need a refund" in prompt

    llm.answer = "NONE"
    assert responders(await room.send(text(session, alice, "hm"))) == ["general"]
    assert "Recent conversation:" in llm.calls[1][1][1]

    llm.answer = RuntimeError("provider down")
    assert responders(await room.send(text(session, alice, "still there?"))) == [
        "general"
    ]


def test_llm_router_parse_matches_whole_ids():
    from vinagent.live.registry import AgentCard

    router = LLMRouter(llm=None, max_agents=2)
    cards = [AgentCard("bill", "b"), AgentCard("billing", "B"), AgentCard("chat", "c")]
    assert router._parse("billing", cards) == ["billing"]
    assert router._parse("chat, bill", cards) == ["chat", "bill"]
    assert router._parse("chat, bill, billing", cards) == ["chat", "bill"]


# ---------------------------------------------------------------------------
# Modality and activation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_modality_routing_activates_voice_agent(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    room.register(FakeVoiceAgent(FakeAgent(), participant_id="voice"))
    session = await room.create_session(user=alice, agents=["chat"])
    sub = session.subscribe()

    assert responders(await room.send(text(session, alice, "typed"))) == ["chat"]
    assert "voice" not in session.participants

    outputs = await room.send(audio(session, alice, "spoken"))
    assert responders(outputs) == ["voice"]
    assert outputs[-1].content == "echo:[voice]spoken"
    assert "voice" in session.participants
    # voice joined the same conversation the text agent was having
    assert history_of(session) == [
        "typed",
        "echo:typed",
        "[voice]spoken",
        "echo:[voice]spoken",
    ]
    sub.close()
    types = [e.type for e in [ev async for ev in sub]]
    assert types.index(LiveEventType.PARTICIPANT_JOINED) < types.index(
        LiveEventType.AUDIO_INPUT
    )


@pytest.mark.asyncio
async def test_without_auto_activate_only_session_agents_answer(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    room.register(FakeVoiceAgent(FakeAgent(), participant_id="voice"))
    room._orchestrator = Orchestrator(room, auto_activate=False)
    session = await room.create_session(user=alice, agents=["chat"])

    outputs = await room.send(audio(session, alice, "spoken"))

    assert [e.type for e in outputs] == [LiveEventType.ERROR]
    assert "audio" in outputs[0].content
    assert "voice" not in session.participants
    assert [e.type for e in session.transcript][-2:] == [
        LiveEventType.AUDIO_INPUT,
        LiveEventType.ERROR,
    ]


@pytest.mark.asyncio
async def test_agent_unregistered_from_room_still_answers_its_session(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    session = await room.create_session(user=alice)
    room.unregister("chat")
    assert responders(await room.send(text(session, alice, "hi"))) == ["chat"]


@pytest.mark.asyncio
async def test_handle_validation(room, alice):
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    session = await room.create_session(user=alice)
    with pytest.raises(PermissionError):
        await room.send(text(session, HumanParticipant("mallory"), "hi"))
    with pytest.raises(ValueError):
        await room.send(
            LiveEvent(LiveEventType.TEXT_DONE, session.session_id, "alice", "x")
        )
    with pytest.raises(ValueError):
        await room.send(LiveEvent(LiveEventType.TEXT_INPUT, "missing", "alice", "x"))


# ---------------------------------------------------------------------------
# Fan-out
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_broadcast_sequential_agents_see_previous_replies(room, alice):
    first, second = FakeAgent(), FakeAgent()
    room.register(ChatAgent(first, participant_id="first"), priority=1)
    room.register(ChatAgent(second, participant_id="second"))
    room._orchestrator = Orchestrator(room, strategy=BroadcastRouter())
    session = await room.create_session(user=alice)

    outputs = await room.send(text(session, alice, "q"))

    assert responders(outputs) == ["first", "second"]
    assert history_of(session) == ["q", "echo:q", "q", "echo:q"]
    assert len({e.turn_id for e in outputs}) == 1


@pytest.mark.asyncio
async def test_broadcast_parallel_runs_agents_concurrently(room, alice):
    gate = asyncio.Event()
    a, b = FakeAgent(block_event=gate), FakeAgent(block_event=gate)
    room.register(ChatAgent(a, participant_id="a"))
    room.register(ChatAgent(b, participant_id="b"))
    room._orchestrator = Orchestrator(
        room, strategy=BroadcastRouter(), fan_out=FanOut.PARALLEL
    )
    session = await room.create_session(user=alice)

    task = asyncio.create_task(room.send(text(session, alice, "q")))
    await asyncio.sleep(0.02)
    assert len(a.seen) == len(b.seen) == 1  # both started before either finished
    gate.set()
    assert sorted(responders(await task)) == ["a", "b"]


# ---------------------------------------------------------------------------
# Busy policies
# ---------------------------------------------------------------------------
async def _two_turns(room, alice, policy):
    gate = asyncio.Event()
    agent = FakeAgent(block_event=gate)
    room.register(ChatAgent(agent, participant_id="chat"))
    orchestrator = Orchestrator(room, busy_policy=policy)
    room._orchestrator = orchestrator
    session = await room.create_session(user=alice)

    first = asyncio.create_task(room.send(text(session, alice, "first")))
    await asyncio.sleep(0.02)
    return agent, gate, orchestrator, session, first


@pytest.mark.asyncio
async def test_busy_queue_waits_for_running_turn(room, alice):
    agent, gate, orch, session, first = await _two_turns(room, alice, BusyPolicy.QUEUE)
    second = asyncio.create_task(room.send(text(session, alice, "second")))
    await asyncio.sleep(0.02)

    assert len(agent.seen) == 1  # second turn has not started
    assert len(orch.running_turns(session.session_id)) == 1
    gate.set()
    first_out, second_out = await asyncio.gather(first, second)

    assert first_out[-1].content == "echo:first"
    assert second_out[-1].content == "echo:second"
    assert history_of(session) == ["first", "echo:first", "second", "echo:second"]
    assert orch._locks == {} and orch._running == {}


@pytest.mark.asyncio
async def test_busy_interrupt_cancels_running_turn(room, alice):
    agent, gate, orch, session, first = await _two_turns(
        room, alice, BusyPolicy.INTERRUPT
    )
    agent.block_event = None  # the new turn answers immediately
    second_out = await asyncio.wait_for(
        room.send(text(session, alice, "second")), timeout=1
    )
    first_out = await asyncio.wait_for(first, timeout=1)

    assert [e.type for e in first_out] == [LiveEventType.TURN_CANCELLED]
    assert second_out[-1].content == "echo:second"
    assert orch._locks == {} and orch._running == {}


@pytest.mark.asyncio
async def test_busy_parallel_runs_both_turns(room, alice):
    agent, gate, orch, session, first = await _two_turns(
        room, alice, BusyPolicy.PARALLEL
    )
    second = asyncio.create_task(room.send(text(session, alice, "second")))
    await asyncio.sleep(0.02)

    assert len(agent.seen) == 2
    gate.set()
    await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_queued_turn_dropped_when_session_ends(room, alice):
    agent, gate, orch, session, first = await _two_turns(room, alice, BusyPolicy.QUEUE)
    second = asyncio.create_task(room.send(text(session, alice, "second")))
    await asyncio.sleep(0.02)

    await room.end_session(session.session_id)
    first_out = await asyncio.wait_for(first, timeout=1)
    second_out = await asyncio.wait_for(second, timeout=1)

    assert first_out[-1].type == LiveEventType.TURN_CANCELLED
    assert second_out == []
    assert len(agent.seen) == 1
    assert orch._locks == {}
