"""Direct answers of Agent.stream / Agent.astream are streamed sentence by
sentence while the LLM is still generating them."""

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk

from vinagent.adapters import VoiceAgent
from vinagent.agent.agent import Agent
from vinagent.executor.base import AgentResponse
from vinagent.executor.sentence_stream import DirectAnswerStreamer, SentenceStreamer
from vinagent.live import HumanParticipant, LiveChatRoom, LiveEvent, LiveEventType
from vinagent.modalities.audio import AudioPipeline

from audio_fakes import FakeSTT, FakeTTS, stream_of, utterance
from fakes import StructuredStreamModel, with_dummy_tool

ANSWER = "Xin chào bạn! Giá là 3.5 triệu đồng. Bạn muốn biết thêm không?"


def direct(answer=ANSWER):
    return {"requires_tool": False, "answer": answer}


def make_agent(llm, tmp_path):
    agent = Agent(
        name="a", llm=llm, description="assistant", agent_folder=str(tmp_path)
    )
    return with_dummy_tool(agent)


def text_of(chunks):
    return [c.content for c in chunks if isinstance(c, AIMessageChunk)]


# ---------------------------------------------------------------------------
# SentenceStreamer
# ---------------------------------------------------------------------------
def test_sentence_streamer_is_lossless_and_splits_on_punctuation():
    streamer = SentenceStreamer()
    chunks = []
    for ch in ANSWER + "\nDòng mới":
        chunks += streamer.feed(ch)
    chunks += streamer.flush()
    assert chunks == [
        "Xin chào bạn! ",
        "Giá là 3.5 triệu đồng. ",
        "Bạn muốn biết thêm không?\n",
        "Dòng mới",
    ]
    assert "".join(chunks) == ANSWER + "\nDòng mới"


def test_sentence_streamer_long_runs_and_min_chars():
    streamer = SentenceStreamer(min_chars=2, max_chars=20)
    text = "one two three, four five six seven eight nine"
    chunks = streamer.feed(text) + streamer.flush()
    assert "".join(chunks) == text
    assert all(len(c) <= 20 for c in chunks)
    assert chunks[0] == "one two three, four "  # last break inside the window

    short = SentenceStreamer(min_chars=5)
    assert short.feed("Hi. Okay then. ") == ["Hi. Okay then. "]
    with pytest.raises(ValueError):
        SentenceStreamer(min_chars=5, max_chars=5)


# ---------------------------------------------------------------------------
# DirectAnswerStreamer
# ---------------------------------------------------------------------------
def partials(answer, requires_tool=False, step=4, **extra):
    for end in range(0, len(answer) + 1, step):
        yield AgentResponse(requires_tool=requires_tool, answer=answer[:end], **extra)
    yield AgentResponse(requires_tool=requires_tool, answer=answer, **extra)


def run(streamer, stream, final):
    chunks = []
    for partial in stream:
        chunks += streamer.update(partial)
    return chunks, streamer.finish(final)


def test_direct_answer_streams_sentences_progressively():
    streamer = DirectAnswerStreamer()
    first_emit_at = None
    seen = []
    for i, partial in enumerate(partials(ANSWER)):
        new = streamer.update(partial)
        if new and first_emit_at is None:
            first_emit_at = len(partial.answer)
        seen += new
    rest = streamer.finish(AgentResponse(requires_tool=False, answer=ANSWER))
    assert first_emit_at < len(ANSWER) / 2  # first sentence long before the end
    assert seen + rest == [
        "Xin chào bạn! ",
        "Giá là 3.5 triệu đồng. ",
        "Bạn muốn biết thêm không?",
    ]
    assert streamer.emitted == ANSWER


def test_waits_until_requires_tool_is_known():
    streamer = DirectAnswerStreamer()
    assert streamer.update({"requires_tool": None, "answer": "Hello there. More"}) == []
    assert streamer.update({"requires_tool": False, "answer": "Hello there. More"}) == [
        "Hello there. "
    ]


def test_nothing_streamed_for_tools_fixes_or_json_answers():
    for stream, final in [
        (
            partials("Calling the tool. Wait.", requires_tool=True),
            AgentResponse(requires_tool=True, answer="Calling the tool. Wait."),
        ),
        (
            partials("Fixing it. Now.", fix_bug_command="pip install x"),
            AgentResponse(
                requires_tool=False,
                answer="Fixing it. Now.",
                fix_bug_command="pip install x",
            ),
        ),
        (
            partials('{"tool_name": "x", "a": "b. c"}'),
            AgentResponse(
                requires_tool=False, answer='{"tool_name": "x", "a": "b. c"}'
            ),
        ),
    ]:
        streamer = DirectAnswerStreamer()
        assert run(streamer, stream, final) == ([], [])


def test_divergent_partial_stops_streaming_but_final_completes_it():
    streamer = DirectAnswerStreamer()
    assert streamer.update({"requires_tool": False, "answer": "First one. Sec"}) == [
        "First one. "
    ]
    assert (
        streamer.update({"requires_tool": False, "answer": "Fir$t one. Second"}) == []
    )
    assert (
        streamer.update({"requires_tool": False, "answer": "First one. Second. Third"})
        == []
    )
    final = {"requires_tool": False, "answer": "First one. Second. Third."}
    assert streamer.finish(final) == ["Second. ", "Third."]
    assert streamer.emitted == final["answer"]


def test_final_that_does_not_continue_streamed_text_adds_nothing():
    streamer = DirectAnswerStreamer()
    streamer.update({"requires_tool": False, "answer": "Hello world. "})
    assert (
        streamer.finish({"requires_tool": False, "answer": "Totally different."}) == []
    )


def test_finish_without_streaming_uses_agent_rule():
    # fallback parsing may leave requires_tool unset: the agent treats that
    # as a direct answer, so the whole answer is emitted
    streamer = DirectAnswerStreamer()
    assert streamer.finish({"requires_tool": None, "answer": "A. B is here."}) == [
        "A. ",
        "B is here.",
    ]
    assert DirectAnswerStreamer().finish({"requires_tool": False, "answer": ""}) == []


# ---------------------------------------------------------------------------
# Agent.astream / Agent.stream
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_astream_yields_first_sentence_while_llm_is_still_generating(tmp_path):
    gate = asyncio.Event()
    llm = StructuredStreamModel(responses=[direct()], piece_size=5, gate=gate)
    args = llm.args_text(0)
    llm.pause_at = args.index("bạn! ") + len("bạn! ")  # LLM stalls after sentence 1
    agent = make_agent(llm, tmp_path)

    stream = agent.astream("chào")
    first = await asyncio.wait_for(stream.__anext__(), 1)

    assert first.content == "Xin chào bạn! "
    assert not llm.finished and llm.sent < len(args)  # still generating
    gate.set()
    rest = [chunk async for chunk in stream]
    chunks = [first.content] + text_of(rest)
    assert chunks == [
        "Xin chào bạn! ",
        "Giá là 3.5 triệu đồng. ",
        "Bạn muốn biết thêm không?",
    ]
    assert agent.in_conversation_history.get_history()[-1].content == ANSWER


def test_stream_sync_yields_sentences_lazily(tmp_path):
    llm = StructuredStreamModel(responses=[direct()], piece_size=5)
    agent = make_agent(llm, tmp_path)

    stream = agent.stream("chào")
    first = next(stream)
    assert first.content == "Xin chào bạn! "
    assert not llm.finished  # the generator has not read the whole LLM stream
    chunks = [first.content] + text_of(stream)
    assert "".join(chunks) == ANSWER
    assert len(chunks) == 3
    assert agent.in_conversation_history.get_history()[-1].content == ANSWER


@pytest.mark.asyncio
async def test_unicode_escaped_arguments_still_lossless(tmp_path):
    llm = StructuredStreamModel(responses=[direct()], piece_size=3, ensure_ascii=True)
    agent = make_agent(llm, tmp_path)
    chunks = text_of([c async for c in agent.astream("chào")])
    assert "".join(chunks) == ANSWER
    assert len(chunks) == 3


@pytest.mark.asyncio
async def test_provider_without_structured_streaming_falls_back(tmp_path):
    llm = FakeListChatModel(
        responses=['{"requires_tool": false, "answer": "One. Two!"}']
    )
    agent = make_agent(llm, tmp_path)
    chunks = text_of([c async for c in agent.astream("hi")])
    assert chunks == ["One. ", "Two!"]  # whole answer, still sentence by sentence

    sync_agent = make_agent(
        FakeListChatModel(
            responses=['{"requires_tool": false, "answer": "Three. Four."}']
        ),
        tmp_path / "sync",
    )
    assert text_of(sync_agent.stream("hi")) == ["Three. ", "Four."]


@pytest.mark.asyncio
async def test_tool_calls_stream_no_text_and_cost_no_extra_llm_call(tmp_path):
    tool_call = {
        "requires_tool": True,
        "answer": "Let me search. One moment.",
        "tool_call": {"tool_name": "search", "arguments": {"q": "x"}},
    }
    llm = StructuredStreamModel(responses=[tool_call])
    agent = make_agent(llm, tmp_path)
    items = [
        item
        async for item in agent.async_stream_invoke_executor.define_tools_astream(
            messages=[("human", "search x")], tools_manager=agent.tools_manager
        )
    ]
    assert [kind for kind, _ in items] == ["final"]  # no text for tool calls
    # _set_tool_metadata currently fails on every tool call (pre-existing
    # issue), so the plain-call fallback runs: one streamed call plus one
    # plain call, as many LLM calls as the non-streaming path made
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_failure_after_streaming_text_is_not_retried(tmp_path):
    llm = StructuredStreamModel(responses=[direct()], piece_size=5)
    llm.fail_at = llm.args_text(0).index("Giá")  # after sentence 1 was sent
    agent = make_agent(llm, tmp_path)
    executor = agent.async_stream_invoke_executor
    seen = []
    with pytest.raises(RuntimeError, match="mid-stream"):
        async for kind, payload in executor.define_tools_astream(
            messages=[("human", "hi")], tools_manager=agent.tools_manager
        ):
            seen.append(payload)
    assert seen == ["Xin chào bạn! "]  # no duplicate answer from a retry
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_failure_before_any_text_falls_back_to_single_call(tmp_path):
    llm = StructuredStreamModel(responses=[direct("Recovered. Fine.")], fail_at=0)
    agent = make_agent(llm, tmp_path)
    chunks = text_of([c async for c in agent.astream("hi")])
    assert chunks == ["Recovered. ", "Fine."]
    assert llm.calls == 2  # failed stream + one non-streaming call


# ---------------------------------------------------------------------------
# End to end: speech starts while the LLM is still writing the answer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_voice_agent_speaks_first_sentence_before_llm_finishes(tmp_path):
    gate = asyncio.Event()
    llm = StructuredStreamModel(responses=[direct()], piece_size=5, gate=gate)
    llm.pause_at = llm.args_text(0).index("bạn! ") + len("bạn! ")
    agent = make_agent(llm, tmp_path)

    tts = FakeTTS()
    room = LiveChatRoom(name="Call")
    room.register(
        VoiceAgent(
            agent,
            pipeline=AudioPipeline(FakeSTT(["chào"]), tts),
            participant_id="voice",
        )
    )
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)

    call = asyncio.create_task(
        room.send(
            LiveEvent(
                LiveEventType.AUDIO_INPUT,
                session.session_id,
                "alice",
                content=stream_of(utterance(400)),
            )
        )
    )
    await asyncio.wait_for(tts.started.wait(), 2)

    assert tts.sentences == ["Xin chào bạn!"]
    assert not llm.finished  # speaking while the LLM is still generating
    gate.set()
    outputs = await asyncio.wait_for(call, 2)

    assert tts.sentences == [
        "Xin chào bạn!",
        "Giá là 3.5 triệu đồng.",
        "Bạn muốn biết thêm không?",
    ]
    done = [e for e in outputs if e.type == LiveEventType.TEXT_DONE]
    assert done[-1].content == ANSWER
