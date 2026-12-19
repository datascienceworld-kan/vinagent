"""Voice modality adapter: speech in, speech out, around an existing Agent.

``VoiceAgent.process`` takes an AUDIO_INPUT event whose content is an async
iterable of PCM chunks (a microphone stream) and runs for as long as that
stream lasts. Two things happen concurrently:

* listening: VAD and turn detection run on every frame. When the user starts
  talking while the agent is still answering, the answer is cancelled
  (barge-in). Each finished utterance is transcribed and published as a
  TRANSCRIPT event from the user.
* answering: the transcript is sent to the wrapped Agent (``run_turn``) and
  its streaming text is spoken sentence by sentence, overlapping text
  generation and speech synthesis.

Events of one answer, in order: TEXT_DELTA..., TEXT_DONE (text, for
captions), AUDIO_DELTA... (PCM in ``pipeline.output_format``), AUDIO_DONE.
A cancelled answer ends with TURN_CANCELLED instead.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import aclosing
from typing import Any, AsyncIterator, Dict, Optional, Tuple

from vinagent.adapters.agent_adapter import AgentAdapter
from vinagent.live.events import LiveEvent, LiveEventType, Modality
from vinagent.modalities.audio.pipeline import (
    AudioPipeline,
    TranscriptionFailed,
    Utterance,
)
from vinagent.modalities.audio.turn_detection import SpeechStarted

logger = logging.getLogger(__name__)

_DONE = object()


class VoiceAgent(AgentAdapter):
    capabilities = frozenset({Modality.AUDIO})

    def __init__(self, agent, pipeline: AudioPipeline, **kwargs):
        super().__init__(agent, **kwargs)
        self.pipeline = pipeline
        # session_id -> (turn_id, task) of the answer being spoken
        self._answers: Dict[str, Tuple[str, asyncio.Task]] = {}
        # session_id -> output queue of the running process() call
        self._outputs: Dict[str, asyncio.Queue] = {}
        # audio input turn_id -> (session_id, listener task)
        self._listeners: Dict[str, Tuple[str, asyncio.Task]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def process(self, event: LiveEvent) -> AsyncIterator[LiveEvent]:
        if event.type != LiveEventType.AUDIO_INPUT:
            raise ValueError(f"VoiceAgent does not handle {event.type.value} events")
        if not hasattr(event.content, "__aiter__"):
            raise ValueError(
                "AUDIO_INPUT content must be an async iterable of PCM bytes"
            )
        ctx = self.get_context(event.session_id)
        if event.session_id in self._outputs:
            raise RuntimeError(
                f"{self.participant_id} is already listening in session "
                f"{event.session_id}"
            )
        input_turn = event.turn_id or uuid.uuid4().hex
        out: asyncio.Queue = asyncio.Queue()
        self._outputs[ctx.session_id] = out
        listener = asyncio.create_task(self._listen(event, out))
        self._listeners[input_turn] = (ctx.session_id, listener)
        try:
            while True:
                item = await out.get()
                if item is _DONE:
                    break
                yield item
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
            await self._stop_answer(ctx.session_id)
            self._listeners.pop(input_turn, None)
            self._outputs.pop(ctx.session_id, None)

    async def interrupt(self, session_id: str, reason: str = "interrupted") -> bool:
        """Stop the answer being generated or spoken in ``session_id``."""
        return await self._cancel_answer(session_id, reason)

    async def cancel(self, turn_id: str) -> bool:
        """Cancel an answer (stops its speech too) or a whole listening stream."""
        for session_id, (answer_turn, _) in list(self._answers.items()):
            if answer_turn == turn_id:
                return await self._cancel_answer(session_id, "cancelled")
        entry = self._listeners.get(turn_id)
        if entry is not None and not entry[1].done():
            entry[1].cancel()
            return True
        return await super().cancel(turn_id)

    async def leave(self, session_id: str) -> None:
        for turn_id, (sid, task) in list(self._listeners.items()):
            if sid == session_id:
                task.cancel()
        await self._cancel_answer(session_id, "left")
        await super().leave(session_id)

    # ------------------------------------------------------------------
    # Listening
    # ------------------------------------------------------------------
    async def _listen(self, event: LiveEvent, out: asyncio.Queue) -> None:
        session_id = event.session_id
        try:
            async for heard in self.pipeline.listen(event.content):
                if isinstance(heard, SpeechStarted):
                    await self._cancel_answer(session_id, "barge_in")
                    out.put_nowait(
                        self._user_event(
                            LiveEventType.SPEECH_STARTED,
                            event,
                            metadata={"timestamp_ms": heard.timestamp_ms},
                        )
                    )
                elif isinstance(heard, Utterance):
                    await self._cancel_answer(session_id, "barge_in")
                    turn_id = uuid.uuid4().hex
                    out.put_nowait(
                        self._user_event(
                            LiveEventType.TRANSCRIPT,
                            event,
                            content=heard.text,
                            turn_id=turn_id,
                            metadata={
                                "language": heard.transcript.language,
                                "duration_ms": heard.speech.duration_ms,
                                "end_reason": heard.speech.reason,
                            },
                        )
                    )
                    task = asyncio.create_task(
                        self._answer(heard.text, session_id, turn_id, out)
                    )
                    self._answers[session_id] = (turn_id, task)
                elif isinstance(heard, TranscriptionFailed):
                    out.put_nowait(
                        self._agent_event(
                            LiveEventType.ERROR,
                            session_id,
                            None,
                            f"Could not transcribe speech: {heard.error}",
                        )
                    )
            # microphone stream ended: let the last answer finish
            entry = self._answers.get(session_id)
            if entry is not None:
                await asyncio.gather(entry[1], return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("[%s] listening failed", self.participant_id)
            out.put_nowait(
                self._agent_event(LiveEventType.ERROR, session_id, None, str(e))
            )
        finally:
            out.put_nowait(_DONE)

    # ------------------------------------------------------------------
    # Answering
    # ------------------------------------------------------------------
    async def _answer(
        self, text: str, session_id: str, turn_id: str, out: asyncio.Queue
    ) -> None:
        deltas: asyncio.Queue = asyncio.Queue()

        async def text_stream():
            while (delta := await deltas.get()) is not None:
                yield delta

        async def speak() -> int:
            fmt = self.pipeline.output_format.to_dict()
            count = 0
            async for chunk in self.pipeline.speak(text_stream()):
                out.put_nowait(
                    self._agent_event(
                        LiveEventType.AUDIO_DELTA,
                        session_id,
                        turn_id,
                        chunk,
                        metadata={**fmt, "seq": count},
                    )
                )
                count += 1
            return count

        speaker = asyncio.create_task(speak())
        streamed_text = False
        try:
            async with aclosing(self.run_turn(text, session_id, turn_id)) as stream:
                async for ev in stream:
                    out.put_nowait(ev)
                    if ev.type == LiveEventType.TEXT_DELTA:
                        streamed_text = True
                        deltas.put_nowait(ev.content)
                    elif (
                        ev.type == LiveEventType.TEXT_DONE
                        and not streamed_text
                        and isinstance(ev.content, str)
                    ):
                        deltas.put_nowait(ev.content)
            deltas.put_nowait(None)
            chunks = await speaker
            out.put_nowait(
                self._agent_event(
                    LiveEventType.AUDIO_DONE,
                    session_id,
                    turn_id,
                    metadata={
                        **self.pipeline.output_format.to_dict(),
                        "chunks": chunks,
                    },
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("[%s] answer %s failed", self.participant_id, turn_id)
            out.put_nowait(
                self._agent_event(LiveEventType.ERROR, session_id, turn_id, str(e))
            )
        finally:
            if not speaker.done():
                speaker.cancel()
            await asyncio.gather(speaker, return_exceptions=True)
            entry = self._answers.get(session_id)
            if entry is not None and entry[0] == turn_id:
                del self._answers[session_id]

    async def _cancel_answer(self, session_id: str, reason: str) -> bool:
        entry = self._answers.pop(session_id, None)
        if entry is None:
            return False
        turn_id, task = entry
        if task.done():
            return False
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        out = self._outputs.get(session_id)
        if out is not None:
            out.put_nowait(
                self._agent_event(
                    LiveEventType.TURN_CANCELLED,
                    session_id,
                    turn_id,
                    metadata={"reason": reason},
                )
            )
        return True

    async def _stop_answer(self, session_id: str) -> None:
        entry = self._answers.pop(session_id, None)
        if entry is not None and not entry[1].done():
            entry[1].cancel()
            await asyncio.gather(entry[1], return_exceptions=True)

    # ------------------------------------------------------------------
    # Event helpers
    # ------------------------------------------------------------------
    def _agent_event(
        self,
        type_: LiveEventType,
        session_id: str,
        turn_id: Optional[str],
        content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LiveEvent:
        ctx = self._contexts.get(session_id)
        return LiveEvent(
            type=type_,
            session_id=session_id,
            room_id=ctx.room_id if ctx else None,
            sender_id=self.participant_id,
            turn_id=turn_id,
            content=content,
            metadata=metadata or {},
        )

    @staticmethod
    def _user_event(
        type_: LiveEventType,
        source: LiveEvent,
        content: Any = None,
        turn_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LiveEvent:
        """An event on behalf of the speaking user (sender of the audio)."""
        return LiveEvent(
            type=type_,
            session_id=source.session_id,
            room_id=source.room_id,
            sender_id=source.sender_id,
            turn_id=turn_id,
            content=content,
            metadata=metadata or {},
        )
