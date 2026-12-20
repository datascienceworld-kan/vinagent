import asyncio

import pytest
from langchain_core.messages import AIMessage

from vinagent.adapters import ChatAgent, VoiceAgent
from vinagent.live import (
    HumanParticipant,
    InMemoryConversationStore,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    SessionStatus,
    history_from_events,
)
from vinagent.modalities.audio import AudioPipeline

from audio_fakes import FakeSTT, FakeTTS, MicStream, silence, stream_of, tone, utterance
from fakes import FakeAgent

T = LiveEventType


def audio_event(session, user, mic, turn_id=None):
    return LiveEvent(
        T.AUDIO_INPUT,
        session.session_id,
        user.participant_id,
        content=mic,
        turn_id=turn_id,
    )


async def wait_for(sub_events, predicate, timeout=1.0):
    async def poll():
        while True:
            for ev in sub_events:
                if predicate(ev):
                    return ev
            await asyncio.sleep(0.005)

    return await asyncio.wait_for(poll(), timeout)


class Recorder:
    """Collects every event a session publishes."""

    def __init__(self, session):
        self.events = []
        self._sub = session.subscribe()
        self._task = asyncio.create_task(self._run())

    async def _run(self):
        async for ev in self._sub:
            self.events.append(ev)

    def types(self):
        return [e.type for e in self.events]

    def of(self, type_):
        return [e for e in self.events if e.type == type_]

    async def stop(self):
        self._sub.close()
        await self._task


async def voice_room(agent=None, stt=None, tts=None, store=None):
    room = LiveChatRoom(name="Call", store=store)
    agent = agent or FakeAgent()
    voice = VoiceAgent(
        agent,
        pipeline=AudioPipeline(stt or FakeSTT(["hello"]), tts or FakeTTS()),
        participant_id="voice",
    )
    room.register(voice)
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice)
    return room, voice, alice, session


@pytest.mark.asyncio
async def test_spoken_question_gets_spoken_answer():
    room, voice, alice, session = await voice_room(stt=FakeSTT(["what time is it"]))
    rec = Recorder(session)

    outputs = await room.send(audio_event(session, alice, stream_of(utterance(500))))
    await rec.stop()

    types = rec.types()
    assert types[0] == T.AUDIO_INPUT
    assert (
        types.index(T.SPEECH_STARTED)
        < types.index(T.TRANSCRIPT)
        < types.index(T.TEXT_DONE)
    )
    assert types.index(T.TEXT_DONE) < types.index(T.AUDIO_DONE)
    transcript = rec.of(T.TRANSCRIPT)[0]
    assert transcript.sender_id == "alice" and transcript.content == "what time is it"
    assert transcript.metadata["language"] == "en"
    assert rec.of(T.TEXT_DONE)[0].content == "echo:what time is it"
    audio = rec.of(T.AUDIO_DELTA)
    assert audio and all(e.sender_id == "voice" for e in audio)
    assert {e.turn_id for e in audio} == {transcript.turn_id}
    assert audio[0].metadata["sample_rate"] == 24000
    assert [e.metadata["seq"] for e in audio] == list(range(len(audio)))
    assert rec.of(T.AUDIO_DONE)[0].metadata["chunks"] == len(audio)
    # audio chunks are published but not accumulated in the returned list
    assert T.AUDIO_DELTA not in [e.type for e in outputs]
    assert T.TRANSCRIPT in [e.type for e in outputs]
    # the spoken conversation is in the agent history
    assert [m.content for m in session.history.get_history()] == [
        "what time is it",
        "echo:what time is it",
    ]


@pytest.mark.asyncio
async def test_answer_without_streamed_text_is_still_spoken():
    tts = FakeTTS()
    agent = FakeAgent(script=[AIMessage(content="The tool says 42.")])
    room, voice, alice, session = await voice_room(agent=agent, tts=tts)
    await room.send(audio_event(session, alice, stream_of(utterance(400))))
    assert tts.sentences == ["The tool says 42."]


@pytest.mark.asyncio
async def test_barge_in_cancels_current_answer():
    gate = asyncio.Event()
    agent = FakeAgent(block_event=gate)  # first answer hangs
    room, voice, alice, session = await voice_room(
        agent=agent, stt=FakeSTT(["one", "two"])
    )
    rec = Recorder(session)
    mic = MicStream()
    call = asyncio.create_task(room.send(audio_event(session, alice, mic)))

    mic.push(utterance(500))
    first = await wait_for(rec.events, lambda e: e.type == T.TRANSCRIPT)
    agent.block_event = None  # the next answer is immediate
    mic.push(tone(400) + silence(800))  # user talks over the agent
    cancelled = await wait_for(rec.events, lambda e: e.type == T.TURN_CANCELLED)
    await wait_for(rec.events, lambda e: e.type == T.AUDIO_DONE)
    mic.close()
    await asyncio.wait_for(call, 1)
    await rec.stop()

    assert cancelled.turn_id == first.turn_id
    assert cancelled.metadata["reason"] == "barge_in"
    types = rec.types()
    # the interruption is noticed as soon as the user starts talking again
    second_start = [i for i, t in enumerate(types) if t == T.SPEECH_STARTED][1]
    assert types.index(T.TURN_CANCELLED) == second_start - 1
    done = rec.of(T.TEXT_DONE)
    assert [e.content for e in done] == ["echo:two"]
    assert all(e.turn_id != first.turn_id for e in rec.of(T.AUDIO_DELTA))


@pytest.mark.asyncio
async def test_session_cancel_stops_speech():
    tts_gate = asyncio.Event()
    tts = FakeTTS(gate=tts_gate)  # synthesis hangs: agent is "speaking"
    room, voice, alice, session = await voice_room(
        tts=tts, stt=FakeSTT(["hello", "again"])
    )
    rec = Recorder(session)
    mic = MicStream()
    call = asyncio.create_task(room.send(audio_event(session, alice, mic)))

    mic.push(utterance(400))
    transcript = await wait_for(rec.events, lambda e: e.type == T.TRANSCRIPT)
    await asyncio.wait_for(tts.started.wait(), 1)

    assert await session.cancel(transcript.turn_id) is True
    cancelled = await wait_for(rec.events, lambda e: e.type == T.TURN_CANCELLED)
    assert cancelled.metadata["reason"] == "cancelled"
    assert not rec.of(T.AUDIO_DONE)

    # still listening: the next utterance is answered
    tts_gate.set()
    mic.push(utterance(400))
    await wait_for(rec.events, lambda e: e.type == T.AUDIO_DONE)
    mic.close()
    await asyncio.wait_for(call, 1)
    await rec.stop()


@pytest.mark.asyncio
async def test_interrupt_api():
    tts = FakeTTS(gate=asyncio.Event())
    room, voice, alice, session = await voice_room(tts=tts)
    rec = Recorder(session)
    mic = MicStream()
    call = asyncio.create_task(room.send(audio_event(session, alice, mic)))
    mic.push(utterance(400))
    await asyncio.wait_for(tts.started.wait(), 1)

    assert await voice.interrupt(session.session_id) is True
    assert await voice.interrupt(session.session_id) is False
    mic.close()
    await asyncio.wait_for(call, 1)
    await rec.stop()
    assert rec.of(T.TURN_CANCELLED)[0].metadata["reason"] == "interrupted"


@pytest.mark.asyncio
async def test_ending_session_stops_listening():
    room, voice, alice, session = await voice_room()
    mic = MicStream()  # never closed by the client
    call = asyncio.create_task(
        room.send(audio_event(session, alice, mic, turn_id="mic-1"))
    )
    mic.push(silence(200))
    await asyncio.sleep(0.02)

    await asyncio.wait_for(room.end_session(session.session_id), 2)
    await asyncio.wait_for(call, 1)

    assert session.status == SessionStatus.ENDED
    assert voice._listeners == {} and voice._answers == {} and voice._outputs == {}


@pytest.mark.asyncio
async def test_transcription_failure_is_reported_and_listening_continues():
    stt = FakeSTT(["", "second"], fail_on={0})
    room, voice, alice, session = await voice_room(stt=stt)
    rec = Recorder(session)
    await room.send(
        audio_event(session, alice, stream_of(utterance(400) + utterance(400)))
    )
    await rec.stop()

    errors = rec.of(T.ERROR)
    assert len(errors) == 1 and "transcribe" in errors[0].content
    assert [e.content for e in rec.of(T.TRANSCRIPT)] == ["second"]


@pytest.mark.asyncio
async def test_validation():
    room, voice, alice, session = await voice_room()
    with pytest.raises(ValueError):
        await room.send(audio_event(session, alice, b"raw bytes are not a stream"))

    text = LiveEvent(T.TEXT_INPUT, session.session_id, "alice", "hi")
    with pytest.raises(ValueError):
        await voice.process(text).__anext__()

    mic = MicStream()
    first = asyncio.create_task(room.send(audio_event(session, alice, mic)))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError):
        await voice.process(audio_event(session, alice, MicStream())).__anext__()
    mic.close()
    await first


@pytest.mark.asyncio
async def test_text_and_voice_share_one_conversation():
    agent = FakeAgent()
    store = InMemoryConversationStore()
    room = LiveChatRoom(name="Hybrid", store=store)
    room.register(ChatAgent(agent, participant_id="chat"))
    room.register(
        VoiceAgent(
            agent,
            pipeline=AudioPipeline(FakeSTT(["spoken question"]), FakeTTS()),
            participant_id="voice",
        )
    )
    alice = HumanParticipant("alice")
    session = await room.create_session(user=alice, agents=["chat"])

    await room.send(
        LiveEvent(T.TEXT_INPUT, session.session_id, "alice", "typed question")
    )
    await room.send(
        audio_event(session, alice, stream_of(utterance(400)))
    )  # activates voice

    assert "voice" in session.participants
    assert [m.content for m in session.history.get_history()] == [
        "typed question",
        "echo:typed question",
        "spoken question",
        "echo:spoken question",
    ]
    # resuming rebuilds the same history, transcripts included
    rebuilt = history_from_events(store.load(session.session_id)).get_history()
    assert [m.content for m in rebuilt] == [
        "typed question",
        "echo:typed question",
        "spoken question",
        "echo:spoken question",
    ]
    stored_types = {e.type for e in store.load(session.session_id)}
    assert T.AUDIO_DELTA not in stored_types and T.TRANSCRIPT in stored_types
