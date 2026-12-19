"""Bridge between an existing vinagent ``Agent`` and the Live runtime.

The adapter never modifies the wrapped Agent. For every turn it runs
``Agent.astream`` on a shallow copy whose per-conversation state
(``in_conversation_history``, ``_user_id``, ``_thread_id``) is swapped for the
session's own. The LLM, ToolManager, Memory and executors stay shared; the
executors hold no per-conversation state, so this is safe to run concurrently.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import uuid
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, FrozenSet, Optional, Set

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from vinagent.adapters.context import ExecutionContext
from vinagent.live.events import LiveEvent, LiveEventType, Modality
from vinagent.live.participant import Participant, ParticipantStatus, ParticipantType
from vinagent.memory.history import InConversationHistory

if TYPE_CHECKING:
    from vinagent.agent.agent import Agent

logger = logging.getLogger(__name__)

_DONE = object()


class AgentAdapter(Participant):
    """Wraps a vinagent Agent so it can join LiveSessions as a participant."""

    capabilities: FrozenSet[Modality] = frozenset()

    def __init__(
        self,
        agent: "Agent",
        name: Optional[str] = None,
        participant_id: Optional[str] = None,
        astream_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            ParticipantType.AGENT,
            name=name or agent.name,
            participant_id=participant_id
            or f"agent:{agent.name}:{uuid.uuid4().hex[:6]}",
        )
        self.agent = agent
        # Agent.save_memory is synchronous and calls the LLM, which would block
        # the event loop, so long-term memory is off unless asked for.
        self.astream_kwargs: Dict[str, Any] = {
            "is_save_memory": False,
            **(astream_kwargs or {}),
        }
        self._contexts: Dict[str, ExecutionContext] = {}
        self._runs: Dict[str, asyncio.Task] = {}
        self._run_sessions: Dict[str, str] = {}
        self._cancelled: Set[str] = set()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def join(
        self,
        session_id: str,
        room_id: str = "",
        user_id: str = "unknown_user",
        history: Optional[InConversationHistory] = None,
        **kwargs,
    ) -> None:
        await super().join(session_id)
        if history is None:
            max_length = getattr(self.agent, "num_buffered_messages", 10) or 10
            history = InConversationHistory(messages=[], max_length=max_length)
        self._contexts[session_id] = ExecutionContext(
            room_id=room_id, session_id=session_id, user_id=user_id, history=history
        )

    async def leave(self, session_id: str) -> None:
        for turn_id, sid in list(self._run_sessions.items()):
            if sid == session_id:
                await self.cancel(turn_id)
        self._contexts.pop(session_id, None)
        await super().leave(session_id)

    def get_context(self, session_id: str) -> ExecutionContext:
        try:
            return self._contexts[session_id]
        except KeyError:
            raise ValueError(
                f"{self.participant_id} has not joined session {session_id!r}"
            ) from None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @abstractmethod
    async def process(self, event: LiveEvent) -> AsyncIterator[LiveEvent]:
        """Handle one input event of a supported modality and yield output events.

        Implementations should wrap ``run_turn`` in ``contextlib.aclosing`` so
        that closing this generator early cancels the running agent task.
        """
        raise NotImplementedError
        yield  # pragma: no cover - marks this as an async generator

    async def cancel(self, turn_id: str) -> bool:
        """Stop a running turn. Its stream ends with a TURN_CANCELLED event."""
        task = self._runs.get(turn_id)
        if task is None or task.done():
            return False
        self._cancelled.add(turn_id)
        task.cancel()
        return True

    def active_turns(self, session_id: Optional[str] = None) -> list:
        return [
            t
            for t, sid in self._run_sessions.items()
            if session_id is None or sid == session_id
        ]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _bind(self, ctx: ExecutionContext) -> "Agent":
        """Shallow copy of the agent carrying this session's conversation state."""
        view = copy.copy(self.agent)
        view.in_conversation_history = ctx.history
        view._user_id = ctx.user_id
        view._thread_id = ctx.thread_id
        return view

    async def run_turn(
        self, query: str, session_id: str, turn_id: Optional[str] = None
    ) -> AsyncIterator[LiveEvent]:
        """Run one agent turn and yield normalized LiveEvents.

        The stream always ends with exactly one of TEXT_DONE, ERROR or
        TURN_CANCELLED.
        """
        ctx = self.get_context(session_id)
        turn_id = turn_id or uuid.uuid4().hex
        if turn_id in self._runs:
            raise ValueError(f"Turn {turn_id!r} is already running")

        queue: asyncio.Queue = asyncio.Queue()

        async def _produce() -> None:
            try:
                agent = self._bind(ctx)
                async for chunk in agent.astream(
                    query, user_id=ctx.user_id, **self.astream_kwargs
                ):
                    await queue.put(chunk)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # includes input-guardrail ValueError
                logger.exception("[%s] turn %s failed", self.participant_id, turn_id)
                await queue.put(e)
            finally:
                queue.put_nowait(_DONE)

        task = asyncio.create_task(_produce(), name=f"{session_id}:{turn_id}")
        self._runs[turn_id] = task
        self._run_sessions[turn_id] = session_id
        self.status = ParticipantStatus.BUSY

        buffer: list = []
        finished = False
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if finished:
                    continue
                if isinstance(item, Exception):
                    finished = True
                    yield self._event(LiveEventType.ERROR, ctx, turn_id, str(item))
                    continue
                ev = self._to_event(item, ctx, turn_id)
                if ev.type == LiveEventType.TEXT_DELTA:
                    buffer.append(ev.content)
                elif ev.type == LiveEventType.TEXT_DONE:
                    finished = True
                yield ev

            if turn_id in self._cancelled:
                yield self._event(LiveEventType.TURN_CANCELLED, ctx, turn_id)
            elif not finished:
                # The direct-answer branch of Agent.astream yields only chunks.
                yield self._event(
                    LiveEventType.TEXT_DONE, ctx, turn_id, "".join(buffer)
                )
        finally:
            if not task.done():
                task.cancel()
            self._runs.pop(turn_id, None)
            self._run_sessions.pop(turn_id, None)
            self._cancelled.discard(turn_id)
            if not self._runs and self.session_ids:
                self.status = ParticipantStatus.ACTIVE

    def _to_event(self, item: Any, ctx: ExecutionContext, turn_id: str) -> LiveEvent:
        if isinstance(item, AIMessageChunk):
            return self._event(LiveEventType.TEXT_DELTA, ctx, turn_id, item.content)
        if isinstance(item, ToolMessage):
            return self._event(LiveEventType.TOOL_RESULT, ctx, turn_id, item.content)
        if isinstance(item, AIMessage):
            return self._event(LiveEventType.TEXT_DONE, ctx, turn_id, item.content)
        # Compiled-graph branch: arbitrary result object.
        return self._event(
            LiveEventType.TEXT_DONE, ctx, turn_id, getattr(item, "content", item)
        )

    def _event(
        self,
        type_: LiveEventType,
        ctx: ExecutionContext,
        turn_id: str,
        content: Any = None,
    ) -> LiveEvent:
        return LiveEvent(
            type=type_,
            session_id=ctx.session_id,
            room_id=ctx.room_id,
            sender_id=self.participant_id,
            turn_id=turn_id,
            content=content,
        )
