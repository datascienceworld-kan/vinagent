import asyncio
import math

import pytest

from vinagent.modalities.audio import (
    PCM16_MONO_16K,
    AudioFormat,
    AudioFrame,
    AudioPipeline,
    EnergyVAD,
    FrameChunker,
    SentenceChunker,
    SpeechEnded,
    SpeechStarted,
    TranscriptionFailed,
    TurnDetector,
    Utterance,
    pcm_to_wav,
    rms,
    rms_dbfs,
    wav_to_pcm,
)

from audio_fakes import FakeSTT, FakeTTS, noise, silence, stream_of, tone, utterance


def frames_of(data, frame_ms=20):
    chunker = FrameChunker(PCM16_MONO_16K, frame_ms)
    return chunker.feed(data) + chunker.flush()


def detect(data, **settings):
    detector = TurnDetector(EnergyVAD(), **settings)
    events = []
    for frame in frames_of(data):
        events += detector.process(frame)
    return events + detector.flush()


# ---------------------------------------------------------------------------
# Audio primitives
# ---------------------------------------------------------------------------
def test_audio_format_math():
    fmt = AudioFormat(16_000, 1, 2)
    assert fmt.bytes_per_second == 32_000
    assert fmt.frame_bytes(20) == 640
    assert fmt.duration_ms(32_000) == 1000
    assert fmt.to_dict() == {
        "encoding": "pcm_s16le",
        "sample_rate": 16000,
        "channels": 1,
    }
    with pytest.raises(ValueError):
        AudioFormat(16_000, 1, 3)


def test_frame_chunker_reassembles_odd_chunks():
    chunker = FrameChunker(PCM16_MONO_16K, 20)
    data = tone(70)
    frames = []
    for i in range(0, len(data), 333):
        frames += chunker.feed(data[i : i + 333])
    frames += chunker.flush()
    assert [len(f.data) for f in frames] == [640, 640, 640, 640]
    assert [f.timestamp_ms for f in frames] == [0, 20, 40, 60]
    assert b"".join(f.data for f in frames)[: len(data)] == data  # padded tail


def test_levels_and_wav_round_trip():
    assert rms(silence(20)) == 0
    assert rms_dbfs(silence(20)) == -100.0
    assert math.isclose(
        rms(tone(100, amplitude=8000)), 8000 / math.sqrt(2), rel_tol=0.02
    )
    assert rms_dbfs(tone(100, amplitude=8000)) == pytest.approx(-15.26, abs=0.1)
    pcm = tone(50)
    wav = pcm_to_wav(pcm, PCM16_MONO_16K)
    assert wav[:4] == b"RIFF"
    assert wav_to_pcm(wav) == (pcm, PCM16_MONO_16K)


def test_energy_vad_detects_speech_at_stream_start():
    vad = EnergyVAD()
    assert vad.is_speech(AudioFrame(tone(20), 0))
    assert not vad.is_speech(AudioFrame(silence(20), 20))


def test_energy_vad_learns_loud_background_noise():
    vad = EnergyVAD()
    hiss = noise(20, amplitude=2000)  # about -27 dBFS, above the fixed threshold
    decisions = [vad.is_speech(AudioFrame(hiss, i * 20)) for i in range(300)]
    assert decisions[0] is True  # unknown at first
    assert not any(decisions[-50:])  # learned as background within 6 s
    assert vad.is_speech(AudioFrame(tone(20, amplitude=16000), 0))  # voice over it


def test_energy_vad_pauses_keep_floor_low_during_speech():
    vad = EnergyVAD()
    pattern = [tone(20)] * 15 + [silence(20)] * 5  # 300 ms words, 100 ms pauses
    decisions = [vad.is_speech(AudioFrame(f, 0)) for _ in range(20) for f in pattern]
    assert all(decisions[-20:-5])  # still speech after 8 s of talking


def test_energy_vad_fixed_threshold():
    vad = EnergyVAD(adaptive=False, threshold_db=-30)
    assert not vad.is_speech(AudioFrame(noise(20, amplitude=300), 0))
    assert vad.is_speech(AudioFrame(tone(20), 0))


# ---------------------------------------------------------------------------
# Turn detection
# ---------------------------------------------------------------------------
def test_turn_detector_finds_one_utterance_with_pre_roll():
    events = detect(utterance(speech_ms=500, before_ms=400, after_ms=800))
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    started, ended = events
    assert started.timestamp_ms == pytest.approx(100, abs=20)  # 300 ms pre-roll
    assert ended.reason == "silence"
    # pre-roll + speech + at most 200 ms of trailing silence
    assert 780 <= ended.duration_ms <= 1020
    assert ended.format == PCM16_MONO_16K


def test_turn_detector_ignores_short_blips():
    data = silence(300) + tone(60) + silence(500) + tone(80) + silence(500)
    assert detect(data) == []


def test_turn_detector_tolerates_short_dips_inside_speech():
    data = silence(200) + tone(120) + silence(60) + tone(300) + silence(800)
    events = detect(data)
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]


def test_turn_detector_two_utterances_and_max_duration():
    events = detect(utterance(400) + utterance(400))
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded] * 2

    long_talk = detect(silence(100) + tone(2500) + silence(800), max_utterance_ms=1000)
    reasons = [e.reason for e in long_talk if isinstance(e, SpeechEnded)]
    assert reasons[:2] == ["max_duration", "max_duration"]


def test_turn_detector_flush_closes_open_utterance():
    events = detect(silence(200) + tone(600))
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    assert events[-1].reason == "end_of_stream"


def test_turn_detector_validation():
    with pytest.raises(ValueError):
        TurnDetector(EnergyVAD(), frame_ms=20, end_silence_ms=10)


# ---------------------------------------------------------------------------
# Sentence chunking
# ---------------------------------------------------------------------------
def test_sentence_chunker_streaming():
    chunker = SentenceChunker()
    out = []
    for ch in "Xin chào bạn! Giá là 3.5 triệu đồng. Bạn muốn biết thêm không?\nCảm ơn":
        out += chunker.feed(ch)
    assert out == [
        "Xin chào bạn!",
        "Giá là 3.5 triệu đồng.",
        "Bạn muốn biết thêm không?",
    ]
    assert chunker.flush() == ["Cảm ơn"]
    assert chunker.flush() == []


def test_sentence_chunker_min_and_max():
    assert SentenceChunker().feed("Hi. Ok. This is longer. ") == [
        "Hi. Ok. This is longer."
    ]
    chunker = SentenceChunker(min_chars=5, max_chars=30)
    assert chunker.feed(
        "first part, second part, third part, fourth part and more"
    ) == [
        "first part, second part,",
        "third part, fourth part and",
    ]
    assert SentenceChunker(min_chars=5, max_chars=10).feed(
        "abcdefghijklmnopqrstuvwxyz"
    ) == [
        "abcdefghij",
        "klmnopqrst",
    ]
    with pytest.raises(ValueError):
        SentenceChunker(min_chars=10, max_chars=10)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_listen_yields_speech_starts_and_utterances():
    stt = FakeSTT(["one", "two"])
    pipeline = AudioPipeline(stt, FakeTTS())

    events = [
        e async for e in pipeline.listen(stream_of(utterance(400) + utterance(500)))
    ]

    assert [type(e) for e in events] == [
        SpeechStarted,
        Utterance,
        SpeechStarted,
        Utterance,
    ]
    assert [e.text for e in events if isinstance(e, Utterance)] == ["one", "two"]
    assert all(fmt == PCM16_MONO_16K for _, fmt in stt.calls)
    assert events[1].speech.reason == "silence"


@pytest.mark.asyncio
async def test_listen_drops_empty_and_reports_failed_transcripts():
    stt = FakeSTT(["", "kept", "never"], fail_on={2})
    pipeline = AudioPipeline(stt, FakeTTS())
    data = utterance(400) + utterance(400) + utterance(400)

    events = [
        e
        async for e in pipeline.listen(stream_of(data))
        if not isinstance(e, SpeechStarted)
    ]

    assert [type(e) for e in events] == [Utterance, TranscriptionFailed]
    assert events[0].text == "kept"
    assert "stt unavailable" in str(events[1].error)


@pytest.mark.asyncio
async def test_speak_starts_before_text_is_complete():
    tts = FakeTTS()
    pipeline = AudioPipeline(FakeSTT(), tts)
    more_text = asyncio.Event()

    async def llm_text():
        for piece in ["The first sentence is ready. ", "The second "]:
            yield piece
        await more_text.wait()  # the LLM is still generating
        yield "one arrives later."

    audio = []

    async def consume():
        async for chunk in pipeline.speak(llm_text()):
            audio.append(chunk)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tts.started.wait(), 1)
    assert tts.sentences == ["The first sentence is ready."]
    assert len(audio) >= 1  # speech is flowing while text is incomplete
    more_text.set()
    await asyncio.wait_for(task, 1)
    assert tts.sentences == [
        "The first sentence is ready.",
        "The second one arrives later.",
    ]
    assert len(audio) == 4


@pytest.mark.asyncio
async def test_speak_propagates_text_errors_and_stops_on_close():
    pipeline = AudioPipeline(FakeSTT(), FakeTTS())

    async def broken():
        yield "Fine so far. "
        raise RuntimeError("llm failed")

    with pytest.raises(RuntimeError, match="llm failed"):
        async for _ in pipeline.speak(broken()):
            pass

    gate = asyncio.Event()

    async def endless():
        yield "A sentence that is long enough. "
        await gate.wait()
        yield "never"

    agen = pipeline.speak(endless())
    await agen.__anext__()
    await agen.aclose()  # must not hang on the pending text reader
