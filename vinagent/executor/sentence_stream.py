"""Stream a direct answer sentence by sentence while the LLM is generating it.

``Agent.stream`` / ``Agent.astream`` ask the LLM for a structured
``AgentResponse``. Streaming that structured output yields partial responses
whose ``answer`` grows as tokens arrive. ``DirectAnswerStreamer`` turns those
partial answers into sentence chunks as soon as each sentence is complete, so
callers (chat UIs, text-to-speech) can start before the answer is finished.

Chunks are lossless: concatenated, they equal the answer exactly, including
the whitespace after each sentence.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

# A sentence ends at terminal punctuation (Latin, Vietnamese, CJK) followed by
# whitespace, or at a newline. Requiring the whitespace keeps "3.5" and
# "v1.2" whole while the text is still arriving.
_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+|\n+")
_SOFT_BREAK = re.compile(r"[,;:，、]\s+|\s+")


class SentenceStreamer:
    """Lossless sentence chunking of streaming text.

    ``feed`` returns the sentences completed by the new text, each with its
    trailing whitespace; ``flush`` returns the rest. A sentence shorter than
    ``min_chars`` is joined with the next one, and text running past
    ``max_chars`` without a sentence end is broken after a comma or space.
    """

    def __init__(self, min_chars: int = 2, max_chars: int = 300):
        if max_chars <= min_chars:
            raise ValueError("max_chars must be larger than min_chars")
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> List[str]:
        self._buffer += text
        chunks = []
        while (chunk := self._next_chunk()) is not None:
            chunks.append(chunk)
        return chunks

    def flush(self) -> List[str]:
        rest, self._buffer = self._buffer, ""
        return [rest] if rest else []

    def _next_chunk(self) -> Optional[str]:
        for match in _SENTENCE_END.finditer(self._buffer):
            if len(self._buffer[: match.start()].strip()) >= self.min_chars:
                return self._take(match.end())
        if len(self._buffer) <= self.max_chars:
            return None
        window = self._buffer[: self.max_chars]
        breaks = [
            m for m in _SOFT_BREAK.finditer(window) if m.start() >= self.min_chars
        ]
        return self._take(breaks[-1].end() if breaks else self.max_chars)

    def _take(self, end: int) -> str:
        chunk, self._buffer = self._buffer[:end], self._buffer[end:]
        return chunk


def _field(response: Any, name: str) -> Any:
    if isinstance(response, dict):
        return response.get(name)
    return getattr(response, name, None)


class DirectAnswerStreamer:
    """Emits the ``answer`` of streaming AgentResponses as sentence chunks.

    Text is emitted only once the response is known to be a direct answer
    (``requires_tool`` is False and no ``fix_bug_command``), and never for
    answers that look like JSON (the agent treats those as tool calls).
    """

    def __init__(self, min_chars: int = 2, max_chars: int = 300):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._chunker = SentenceStreamer(min_chars, max_chars)
        self._seen = ""
        self._emitted: List[str] = []
        self._mode: Optional[str] = None  # "text" or "json"
        self._diverged = False

    @property
    def emitted(self) -> str:
        """Text returned so far by ``update`` and ``finish``."""
        return "".join(self._emitted)

    def update(self, partial: Any) -> List[str]:
        """Sentence chunks completed by this partial response."""
        # while streaming, requires_tool=None only means "not generated yet"
        if self._diverged or _field(partial, "requires_tool") is not False:
            return []
        if _field(partial, "fix_bug_command"):
            return []
        answer = _field(partial, "answer")
        if not isinstance(answer, str) or not answer.strip():
            return []
        if self._mode is None:
            self._mode = "json" if answer.lstrip()[:1] in ("{", "[") else "text"
        if self._mode == "json":
            return []
        if not answer.startswith(self._seen):
            # A partial parse changed earlier text: stop streaming and let
            # finish() emit the rest from the final answer.
            logger.debug("Streamed answer diverged; buffering until the end")
            self._diverged = True
            return []
        new_text, self._seen = answer[len(self._seen) :], answer
        return self._record(self._chunker.feed(new_text))

    def finish(self, final: Any) -> List[str]:
        """The rest of the final answer, if it is a direct answer to emit.

        Uses the agent's own test for a direct answer: no tool required
        (False or missing), no fix_bug_command and a non-empty answer.
        """
        answer = _field(final, "answer")
        if (
            _field(final, "requires_tool")
            or _field(final, "fix_bug_command")
            or not isinstance(answer, str)
            or not answer
        ):
            return []
        if answer.lstrip()[:1] in ("{", "["):
            return []
        emitted = self.emitted
        if not answer.startswith(emitted):
            logger.warning(
                "Final answer does not continue the streamed text; "
                "%d streamed characters kept as they are",
                len(emitted),
            )
            return []
        chunker = SentenceStreamer(self.min_chars, self.max_chars)
        rest = answer[len(emitted) :]
        return self._record(chunker.feed(rest) + chunker.flush())

    def _record(self, chunks: List[str]) -> List[str]:
        self._emitted.extend(chunks)
        return chunks
