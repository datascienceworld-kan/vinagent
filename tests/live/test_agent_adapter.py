import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from vinagent.adapters import ChatAgent
from vinagent.live import LiveEvent, LiveEventType, ParticipantStatus
from vinagent.memory.history import InConversationHistory

from fakes import FakeAgent, StructuredStreamModel, collect, with_dummy_tool


def text_input(session_id, text, turn_id=None):
    return LiveEvent(
        LiveEventType.TEXT_INPUT, session_id, "user", content=text, turn_id=turn_id
    )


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
# Integration with the real vinagent Agent (streaming fake LLM, no network)
# ---------------------------------------------------------------------------
@pytest.fixture
def real_agent(tmp_path):
    from vinagent.agent.agent import Agent

    llm = StructuredStreamModel(
        responses=[
            {"requires_tool": False, "answer": "First answer. It has two sentences."},
            {"requires_tool": False, "answer": "Second answer!"},
        ]
    )
    agent = Agent(
        name="real", llm=llm, description="test agent", agent_folder=str(tmp_path)
    )
    return with_dummy_tool(agent)


@pytest.mark.asyncio
async def test_real_agent_direct_answer_and_isolation(real_agent):
    chat = ChatAgent(real_agent)
    await chat.join("s1", user_id="alice")
    await chat.join("s2", user_id="bob")

    e1, e2 = await asyncio.gather(
        collect(chat.process(text_input("s1", "q1"))),
        collect(chat.process(text_input("s2", "q2"))),
    )

    answers = {e1[-1].content, e2[-1].content}
    assert e1[-1].type == e2[-1].type == LiveEventType.TEXT_DONE
    assert answers == {"First answer. It has two sentences.", "Second answer!"}
    for events in (e1, e2):
        deltas = [e.content for e in events if e.type == LiveEventType.TEXT_DELTA]
        assert "".join(deltas) == events[-1].content  # sentence chunks, lossless
    long_one = e1 if e1[-1].content.startswith("First") else e2
    assert [e.content for e in long_one if e.type == LiveEventType.TEXT_DELTA] == [
        "First answer. ",
        "It has two sentences.",
    ]
    # the real Agent also stores its prompts; each history ends with its own
    # answer and never contains the other session's
    h1 = [m.content for m in chat.get_context("s1").history.get_history()]
    h2 = [m.content for m in chat.get_context("s2").history.get_history()]
    assert h1[-1] == e1[-1].content and e2[-1].content not in h1
    assert h2[-1] == e2[-1].content and e1[-1].content not in h2
    assert real_agent.in_conversation_history.get_history() == []
    assert real_agent._user_id == "unknown_user"
