"""OpenAI speech providers (transcription and text-to-speech).

Uses the ``openai`` SDK that langchain-openai already installs. Pass your own
``AsyncOpenAI`` client to control keys, base URL or timeouts; otherwise one
is created from the environment (``OPENAI_API_KEY``) on first use.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Optional

from vinagent.modalities.audio.audio_stream import (
    PCM16_MONO_24K,
    AudioFormat,
    pcm_to_wav,
)
from vinagent.modalities.audio.stt import STTProvider, Transcript
from vinagent.modalities.audio.tts import TTSProvider


def _default_client() -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI()


class OpenAISTT(STTProvider):
    """Transcribes utterances with OpenAI's audio transcription endpoint.

    Args:
        model: e.g. "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1".
        language: ISO-639-1 code such as "vi" or "en"; improves accuracy and
            latency when known.
        prompt: Optional text to guide spelling of names and terms.
    """

    def __init__(
        self,
        client: Any = None,
        model: str = "gpt-4o-mini-transcribe",
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ):
        self._client = client
        self.model = model
        self.language = language
        self.prompt = prompt

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _default_client()
        return self._client

    async def transcribe(self, audio: bytes, format: AudioFormat) -> Transcript:
        request = {
            "model": self.model,
            "file": ("speech.wav", pcm_to_wav(audio, format), "audio/wav"),
        }
        if self.language:
            request["language"] = self.language
        if self.prompt:
            request["prompt"] = self.prompt
        result = await self.client.audio.transcriptions.create(**request)
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return Transcript(text=(text or "").strip(), language=self.language)


class OpenAITTS(TTSProvider):
    """Streams speech from OpenAI's text-to-speech endpoint as raw PCM.

    OpenAI returns 24 kHz, 16-bit, mono PCM for ``response_format="pcm"``.

    Args:
        model: e.g. "gpt-4o-mini-tts" or "tts-1".
        voice: e.g. "alloy", "coral", "nova".
        instructions: Speaking style (supported by gpt-4o-mini-tts).
        speed: 0.25 to 4.0.
        chunk_size: Bytes per yielded chunk (4800 = 100 ms).
    """

    output_format = PCM16_MONO_24K

    def __init__(
        self,
        client: Any = None,
        model: str = "gpt-4o-mini-tts",
        voice: str = "alloy",
        instructions: Optional[str] = None,
        speed: Optional[float] = None,
        chunk_size: int = 4800,
    ):
        self._client = client
        self.model = model
        self.voice = voice
        self.instructions = instructions
        self.speed = speed
        self.chunk_size = chunk_size

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _default_client()
        return self._client

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        request = {
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "response_format": "pcm",
        }
        if self.instructions:
            request["instructions"] = self.instructions
        if self.speed is not None:
            request["speed"] = self.speed
        align = self.output_format.block_align
        carry = b""
        async with self.client.audio.speech.with_streaming_response.create(
            **request
        ) as response:
            async for chunk in response.iter_bytes(self.chunk_size):
                data = carry + chunk
                usable = len(data) - len(data) % align
                carry = data[usable:]
                if usable:
                    yield data[:usable]
