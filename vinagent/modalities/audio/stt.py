"""Speech-to-text provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from vinagent.modalities.audio.audio_stream import AudioFormat


@dataclass(frozen=True)
class Transcript:
    text: str
    language: Optional[str] = None
    confidence: Optional[float] = None


class STTProvider(ABC):
    """Transcribes one complete utterance.

    The pipeline detects utterances itself (VAD + turn detection), so a
    provider only needs a request/response API such as Whisper.
    """

    @abstractmethod
    async def transcribe(self, audio: bytes, format: AudioFormat) -> Transcript:
        """Return the text spoken in ``audio`` (PCM in ``format``)."""
