"""Text-to-speech provider interface and sentence chunking."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import AsyncIterator, List, Optional

from vinagent.modalities.audio.audio_stream import PCM16_MONO_24K, AudioFormat


class TTSProvider(ABC):
    """Synthesizes text into a stream of PCM chunks in ``output_format``."""

    output_format: AudioFormat = PCM16_MONO_24K

    @abstractmethod
    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield PCM audio for ``text``; chunks hold whole samples."""


# Sentence end: terminal punctuation (Latin, Vietnamese, CJK) followed by
# whitespace, or a newline. Requiring whitespace keeps "3.5" or "v1.2" whole
# while the text is still streaming.
_SENTENCE_END = re.compile(r"(?<=[.!?…。！？;])\s+|\n+")
_SOFT_BREAK = re.compile(r"[,;:，、]\s+|\s+")


class SentenceChunker:
    """Splits streaming text into speakable chunks.

    TTS sounds natural on whole sentences, but waiting for the full reply
    adds latency. Chunks are emitted at sentence ends once they reach
    ``min_chars``; runs longer than ``max_chars`` without a sentence end are
    broken at a comma or space.
    """

    def __init__(self, min_chars: int = 8, max_chars: int = 220):
        if max_chars <= min_chars:
            raise ValueError("max_chars must be larger than min_chars")
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> List[str]:
        self._buffer += text
        chunks: List[str] = []
        while True:
            chunk = self._next_chunk()
            if chunk is None:
                return chunks
            if chunk.strip():
                chunks.append(chunk.strip())

    def flush(self) -> List[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if rest else []

    def _next_chunk(self) -> Optional[str]:
        for match in _SENTENCE_END.finditer(self._buffer):
            if len(self._buffer[: match.start()].strip()) >= self.min_chars:
                return self._take(match.start(), match.end())
        if len(self._buffer) <= self.max_chars:
            return None
        # No sentence end within max_chars: break at the last comma or space.
        window = self._buffer[: self.max_chars]
        breaks = [
            m for m in _SOFT_BREAK.finditer(window) if m.start() >= self.min_chars
        ]
        if not breaks:
            return self._take(self.max_chars, self.max_chars)
        cut = breaks[-1]
        keep_punctuation = not window[cut.start()].isspace()
        return self._take(cut.start() + keep_punctuation, cut.end())

    def _take(self, end: int, resume: int) -> str:
        chunk = self._buffer[:end]
        self._buffer = self._buffer[resume:]
        return chunk
