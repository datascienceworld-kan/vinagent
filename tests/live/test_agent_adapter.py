import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from vinagent.adapters import ChatAgent
from vinagent.live import LiveEvent, LiveEventType, ParticipantStatus
from vinagent.memory.history import InConversationHistory


class FakeAgent:
    """Mimics the attributes of vinagent.agent.agent.Agent that the adapter touches."""

    def __init__(self, script=None, delay=0.0, block_event=None, raise_exc=None):
        self.name = "fake"
        self.num_buffered_messages = 10
        self.in_conversation_history = InConversationHistory(messages=[], max_length=10)
        self._user_id = "unknown_user"
        self._thread_id = None
        self.script = script
        self.delay = delay
        self.block_event = block_event
        self.raise_exc = raise_exc
        self.seen = []

    async def astream(self, query, user_id=None, **kwargs):
        self.seen.append(
            dict(
                query=query,
                user_id=self._user_id,
                thread_id=self._thread_id,
                kwargs=kwargs,
            )
        )
        if self.raise_exc:
            raise self.raise_exc
        self.in_conversation_history.add_message(HumanMessage(content=query))
        if self.block_event is not None:
            await self.block_event.wait()
        items = self.script or [AIMessageChunk(content=c) for c in f"echo:{query}"]
        for item in items:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield item
        self.in_conversation_history.add_message(AIMessage(content=f"echo:{query}"))


def text_input(session_id, text, turn_id=None):
    return LiveEvent(
        LiveEventType.TEXT_INPUT, session_id, "user", content=text, turn_id=turn_id
    )


async def collect(agen):
    return [ev async for ev in agen]


@pytest.mark.asyncio
async def test_direct_answer_emits_deltas_then_done():
    chat = ChatAgent(FakeAgent(), name="Chat")
    await chat.join("s1", room_id="r1", user_id="u1")

    events = await collect(chat.process(text_input("s1", "hi", turn_id="t1")))

    types = [e.type for e in events]
    assert types[:-1] == [LiveEventType.TEXT_DELTA] * len("echo:hi")
    assert events[-1].type == LiveEventType.TEXT_DONE
    assert events[-1].content == "echo:hi"
    assert all(e.turn_id == "t1" and e.room_id == "r1" for e in events)
    assert chat.status == ParticipantStatus.ACTIVE


@pytest.mark.asyncio
async def test_tool_branch_final_message_is_done_without_duplicate():
    script = [
        ToolMessage(content="42", tool_call_id="c1"),
        AIMessage(content="It is 42"),
    ]
    chat = ChatAgent(FakeAgent(script=script))
    await chat.join("s1")

    events = await collect(chat.process(text_input("s1", "q")))

    assert [e.type for e in events] == [
        LiveEventType.TOOL_RESULT,
        LiveEventType.TEXT_DONE,
    ]
    assert events[-1].content == "It is 42"


@pytest.mark.asyncio
async def test_graph_branch_arbitrary_result():
    chat = ChatAgent(FakeAgent(script=[{"state": "ok"}]))
    await chat.join("s1")
    events = await collect(chat.process(text_input("s1", "q")))
    assert [e.type for e in events] == [LiveEventType.TEXT_DONE]
    assert events[0].content == {"state": "ok"}


@pytest.mark.asyncio
async def test_sessions_are_isolated_and_base_agent_untouched():
    agent = FakeAgent()
    chat = ChatAgent(agent)
    await chat.join("s1", user_id="alice")
    await chat.join("s2", user_id="bob")

    await asyncio.gather(
        collect(chat.process(text_input("s1", "a"))),
        collect(chat.process(text_input("s2", "b"))),
    )

    h1 = [m.content for m in chat.get_context("s1").history.get_history()]
    h2 = [m.content for m in chat.get_context("s2").history.get_history()]
    assert h1 == ["a", "echo:a"]
    assert h2 == ["b", "echo:b"]
    assert agent.in_conversation_history.get_history() == []
    assert agent._user_id == "unknown_user"
    assert {(s["user_id"], s["thread_id"]) for s in agent.seen} == {
        ("alice", "s1"),
        ("bob", "s2"),
    }


@pytest.mark.asyncio
async def test_shared_history_between_adapters():
    agent = FakeAgent()
    shared = InConversationHistory(messages=[], max_length=10)
    chat_a, chat_b = ChatAgent(agent), ChatAgent(agent)
    await chat_a.join("s1", history=shared)
    await chat_b.join("s1", history=shared)

    await collect(chat_a.process(text_input("s1", "first")))
    await collect(chat_b.process(text_input("s1", "second")))

    assert [m.content for m in shared.get_history()] == [
        "first",
        "echo:first",
        "second",
        "echo:second",
    ]


@pytest.mark.asyncio
async def test_save_memory_off_by_default_and_overridable():
    agent = FakeAgent()
    await ChatAgent(agent).join("s1")
    chat = ChatAgent(agent)
    await chat.join("s1")
    await collect(chat.process(text_input("s1", "x")))
    assert agent.seen[-1]["kwargs"]["is_save_memory"] is False

    chat2 = ChatAgent(
        agent, astream_kwargs={"is_save_memory": True, "max_iterations": 3}
    )
    await chat2.join("s1")
    await collect(chat2.process(text_input("s1", "y")))
    assert agent.seen[-1]["kwargs"] == {"is_save_memory": True, "max_iterations": 3}


@pytest.mark.asyncio
async def test_cancel_while_awaiting_llm():
    gate = asyncio.Event()  # never set: simulates a long step-1 LLM call
    chat = ChatAgent(FakeAgent(block_event=gate))
    await chat.join("s1")

    async def consume():
        return await collect(chat.process(text_input("s1", "q", turn_id="t1")))

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    assert chat.active_turns("s1") == ["t1"]
    assert chat.status == ParticipantStatus.BUSY

    assert await chat.cancel("t1") is True
    events = await asyncio.wait_for(consumer, timeout=1)

    assert [e.type for e in events] == [LiveEventType.TURN_CANCELLED]
    assert chat.active_turns() == []
    assert chat.status == ParticipantStatus.ACTIVE
    assert await chat.cancel("t1") is False


@pytest.mark.asyncio
async def test_cancel_mid_stream():
    chat = ChatAgent(FakeAgent(delay=0.01))
    await chat.join("s1")
    received = []
    async for ev in chat.process(text_input("s1", "long text", turn_id="t1")):
        received.append(ev)
        if len(received) == 2:
            await chat.cancel("t1")
    assert received[-1].type == LiveEventType.TURN_CANCELLED
    assert LiveEventType.TEXT_DONE not in [e.type for e in received]


@pytest.mark.asyncio
async def test_consumer_closing_early_stops_agent_task():
    chat = ChatAgent(FakeAgent(delay=0.01))
    await chat.join("s1")
    agen = chat.process(text_input("s1", "long text", turn_id="t1"))
    await agen.__anext__()
    await agen.aclose()
    assert chat.active_turns() == []


@pytest.mark.asyncio
async def test_exception_becomes_error_event():
    chat = ChatAgent(FakeAgent(raise_exc=ValueError("blocked by guardrail")))
    await chat.join("s1")
    events = await collect(chat.process(text_input("s1", "bad")))
    assert [e.type for e in events] == [LiveEventType.ERROR]
    assert "blocked by guardrail" in events[0].content


@pytest.mark.asyncio
async def test_leave_cancels_running_turns():
    gate = asyncio.Event()
    chat = ChatAgent(FakeAgent(block_event=gate))
    await chat.join("s1")
    consumer = asyncio.create_task(collect(chat.process(text_input("s1", "q", "t1"))))
    await asyncio.sleep(0.01)

    await chat.leave("s1")
    events = await asyncio.wait_for(consumer, timeout=1)

    assert events[-1].type == LiveEventType.TURN_CANCELLED
    assert chat.status == ParticipantStatus.LEFT
    with pytest.raises(ValueError):
        chat.get_context("s1")


@pytest.mark.asyncio
async def test_rejects_unjoined_session_wrong_event_and_duplicate_turn():
    gate = asyncio.Event()
    chat = ChatAgent(FakeAgent(block_event=gate))
    with pytest.raises(ValueError):
        await collect(chat.process(text_input("nope", "q")))

    await chat.join("s1")
    audio = LiveEvent(LiveEventType.AUDIO_INPUT, "s1", "user", content=b"")
    with pytest.raises(ValueError):
        await collect(chat.process(audio))

    first = asyncio.create_task(collect(chat.process(text_input("s1", "q", "t1"))))
    await asyncio.sleep(0.01)
    with pytest.raises(ValueError):
        await collect(chat.process(text_input("s1", "q", "t1")))
    await chat.cancel("t1")
    await first


# ---------------------------------------------------------------------------
# Integration with the real vinagent Agent (LLM step stubbed, no network)
# ---------------------------------------------------------------------------
@pytest.fixture
def real_agent(tmp_path):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from vinagent.agent.agent import Agent

    agent = Agent(
        name="real",
        llm=FakeListChatModel(responses=["unused"]),
        description="test agent",
        agent_folder=str(tmp_path),
    )

    async def fake_step1(*, message, history, **kwargs):
        return SimpleNamespace(
            requires_tool=False, fix_bug_command=None, answer=f"Answer to {message}"
        )

    agent.async_stream_invoke_executor._step1_llm_define_tool_async = fake_step1
    return agent


@pytest.mark.asyncio
async def test_real_agent_direct_answer_and_isolation(real_agent):
    chat = ChatAgent(real_agent)
    await chat.join("s1", user_id="alice")
    await chat.join("s2", user_id="bob")

    e1, e2 = await asyncio.gather(
        collect(chat.process(text_input("s1", "q1"))),
        collect(chat.process(text_input("s2", "q2"))),
    )

    assert e1[-1].type == LiveEventType.TEXT_DONE
    assert e1[-1].content == "Answer to q1"
    assert e2[-1].content == "Answer to q2"
    assert [m.content for m in chat.get_context("s1").history.get_history()] == [
        "Answer to q1"
    ]
    assert [m.content for m in chat.get_context("s2").history.get_history()] == [
        "Answer to q2"
    ]
    assert real_agent.in_conversation_history.get_history() == []
    assert real_agent._user_id == "unknown_user"
