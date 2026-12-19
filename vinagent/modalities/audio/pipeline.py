"""AudioPipeline: microphone audio in, utterances out; text in, speech out.

``listen`` runs frames through VAD and turn detection and transcribes each
finished utterance. ``speak`` cuts streaming text into sentences and starts
synthesizing the first sentence while the rest of the text is still being
generated.

This is a streaming runtime of its own; it does not go through
GraphExecutor (see the design notes on not running audio chunks through a
workflow graph).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import AsyncIterable, AsyncIterator, Callable, Optional, Union

from vinagent.modalities.audio.audio_stream import (
    PCM16_MONO_16K,
    AudioFormat,
    iter_frames,
)
from vinagent.modalities.audio.stt import STTProvider, Transcript
from vinagent.modalities.audio.tts import SentenceChunker, TTSProvider
from vinagent.modalities.audio.turn_detection import (
    SpeechEnded,
    SpeechStarted,
    TurnDetector,
)
from vinagent.modalities.audio.vad import EnergyVAD, VoiceActivityDetector

logger = logging.getLogger(__name__)

_END = object()


@dataclass(frozen=True)
class Utterance:
    transcript: Transcript
    speech: SpeechEnded

    @property
    def text(self) -> str:
        return self.transcript.text


@dataclass(frozen=True)
class TranscriptionFailed:
    error: Exception
    speech: SpeechEnded


ListenEvent = Union[SpeechStarted, Utterance, TranscriptionFailed]


class AudioPipeline:
    """Audio processing for one voice agent; safe to share across streams.

    Args:
        stt: Speech-to-text provider.
        tts: Text-to-speech provider; its ``output_format`` is the format of
            the audio ``speak`` yields.
        vad: Factory for a per-stream voice activity detector.
        input_format: Format of the PCM fed to ``listen``.
        frame_ms: Frame duration used for VAD and turn detection.
        min_speech_ms, end_silence_ms, pre_roll_ms, max_utterance_ms:
            Turn-detection settings (see :class:`TurnDetector`).
        min_chunk_chars, max_chunk_chars: Sentence chunking for ``speak``.
    """

    def __init__(
        self,
        stt: STTProvider,
        tts: TTSProvider,
        vad: Callable[[], VoiceActivityDetector] = EnergyVAD,
        input_format: AudioFormat = PCM16_MONO_16K,
        frame_ms: int = 20,
        min_speech_ms: int = 200,
        end_silence_ms: int = 700,
        pre_roll_ms: int = 300,
        max_utterance_ms: int = 30_000,
        min_chunk_chars: int = 8,
        max_chunk_chars: int = 220,
    ):
        self.stt = stt
        self.tts = tts
        self.vad_factory = vad
        self.input_format = input_format
        self.frame_ms = frame_ms
        self.turn_settings = dict(
            frame_ms=frame_ms,
            min_speech_ms=min_speech_ms,
            end_silence_ms=end_silence_ms,
            pre_roll_ms=pre_roll_ms,
            max_utterance_ms=max_utterance_ms,
        )
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars

    @property
    def output_format(self) -> AudioFormat:
        return self.tts.output_format

    def new_turn_detector(self) -> TurnDetector:
        return TurnDetector(self.vad_factory(), **self.turn_settings)

    async def listen(self, audio: AsyncIterable[bytes]) -> AsyncIterator[ListenEvent]:
        """Yield SpeechStarted when the user starts talking and an Utterance
        (or TranscriptionFailed) when they stop. Empty transcripts are
        dropped. Ends when ``audio`` ends."""
        detector = self.new_turn_detector()
        async for frame in iter_frames(audio, self.input_format, self.frame_ms):
            for event in detector.process(frame):
                result = await self._handle(event)
                if result is not None:
                    yield result
        for event in detector.flush():
            result = await self._handle(event)
            if result is not None:
                yield result

    async def speak(self, text: AsyncIterable[str]) -> AsyncIterator[bytes]:
        """Yield speech for streaming text, sentence by sentence.

        Reading ``text`` continues in the background while a sentence is
        being synthesized, so speech can start before the text is complete.
        """
        chunker = SentenceChunker(self.min_chunk_chars, self.max_chunk_chars)
        sentences: asyncio.Queue = asyncio.Queue()

        async def read_text() -> None:
            try:
                async for delta in text:
                    for sentence in chunker.feed(delta):
                        sentences.put_nowait(sentence)
                for sentence in chunker.flush():
                    sentences.put_nowait(sentence)
            except Exception as e:  # surfaced to the consumer below
                sentences.put_nowait(e)
            finally:
                sentences.put_nowait(_END)

        reader = asyncio.create_task(read_text())
        try:
            while True:
                item = await sentences.get()
                if item is _END:
                    break
                if isinstance(item, Exception):
                    raise item
                async for chunk in self.tts.synthesize(item):
                    if chunk:
                        yield chunk
        finally:
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def _handle(self, event) -> Optional[ListenEvent]:
        if isinstance(event, SpeechStarted):
            return event
        try:
            transcript = await self.stt.transcribe(event.audio, event.format)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Transcription failed")
            return TranscriptionFailed(e, event)
        if not transcript.text.strip():
            return None
        return Utterance(transcript, event)
