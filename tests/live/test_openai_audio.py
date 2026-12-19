from types import SimpleNamespace

import pytest

from vinagent.modalities.audio import PCM16_MONO_16K, wav_to_pcm
from vinagent.providers import OpenAISTT, OpenAITTS

from audio_fakes import tone


class FakeTranscriptions:
    def __init__(self, text):
        self.text = text
        self.requests = []

    async def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(text=self.text)


class FakeStreamingResponse:
    def __init__(self, chunks):
        self.chunks = chunks
        self.chunk_sizes = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def iter_bytes(self, chunk_size=None):
        self.chunk_sizes.append(chunk_size)
        for chunk in self.chunks:
            yield chunk


class FakeSpeech:
    def __init__(self, chunks):
        self.response = FakeStreamingResponse(chunks)
        self.requests = []
        self.with_streaming_response = self

    def create(self, **request):
        self.requests.append(request)
        return self.response


def fake_client(text="", chunks=()):
    transcriptions = FakeTranscriptions(text)
    speech = FakeSpeech(list(chunks))
    return SimpleNamespace(
        audio=SimpleNamespace(transcriptions=transcriptions, speech=speech)
    )


@pytest.mark.asyncio
async def test_openai_stt_uploads_wav_and_returns_text():
    client = fake_client(text="  xin chào  ")
    stt = OpenAISTT(client=client, language="vi", prompt="Vinagent")
    pcm = tone(200)

    transcript = await stt.transcribe(pcm, PCM16_MONO_16K)

    assert transcript.text == "xin chào" and transcript.language == "vi"
    request = client.audio.transcriptions.requests[0]
    assert request["model"] == "gpt-4o-mini-transcribe"
    assert request["language"] == "vi" and request["prompt"] == "Vinagent"
    name, wav, mime = request["file"]
    assert (name, mime) == ("speech.wav", "audio/wav")
    assert wav_to_pcm(wav) == (pcm, PCM16_MONO_16K)


@pytest.mark.asyncio
async def test_openai_stt_omits_optional_fields():
    client = fake_client(text="hi")
    await OpenAISTT(client=client, model="whisper-1").transcribe(
        b"\x00\x00", PCM16_MONO_16K
    )
    request = client.audio.transcriptions.requests[0]
    assert request["model"] == "whisper-1"
    assert "language" not in request and "prompt" not in request


@pytest.mark.asyncio
async def test_openai_tts_streams_whole_samples():
    client = fake_client(chunks=[b"\x01", b"\x02\x03\x04", b"\x05", b"", b"\x06"])
    tts = OpenAITTS(client=client, voice="coral", instructions="Warm", speed=1.2)

    chunks = [c async for c in tts.synthesize("Xin chào")]

    assert all(len(c) % 2 == 0 for c in chunks)
    assert b"".join(chunks) == b"\x01\x02\x03\x04\x05\x06"
    request = client.audio.speech.requests[0]
    assert request == {
        "model": "gpt-4o-mini-tts",
        "voice": "coral",
        "input": "Xin chào",
        "response_format": "pcm",
        "instructions": "Warm",
        "speed": 1.2,
    }
    assert client.audio.speech.response.chunk_sizes == [4800]
    assert tts.output_format.sample_rate == 24000


def test_default_client_is_created_lazily(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    stt = OpenAISTT()
    assert stt._client is None
    from openai import AsyncOpenAI

    assert isinstance(stt.client, AsyncOpenAI)
