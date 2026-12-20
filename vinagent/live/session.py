"""LiveSession: the runtime of one conversation inside a LiveChatRoom.

A session holds many turns and every turn may run the agent several times;
turns are identified by ``LiveEvent.turn_id`` and executed by the agent
adapters, not by the session.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from contextlib import aclosing
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Optional,
)

from vinagent.live.dispatcher import EventDispatcher, Subscription
from vinagent.live.events import SYSTEM_SENDER, LiveEvent, LiveEventType
from vinagent.live.participant import Participant, ParticipantType
from vinagent.live.state import SessionStatus, TransportType
from vinagent.live.store import ConversationStore, history_from_events
from vinagent.memory.history import InConversationHistory

logger = logging.getLogger(__name__)

# Streaming fragments are published but not kept in the transcript; the
# matching TEXT_DONE carries the full text.
_NOT_IN_TRANSCRIPT = frozenset({LiveEventType.TEXT_DELTA, LiveEventType.AUDIO_DELTA})
# Audio chunks are published but not returned by dispatch(): a long voice
# call would otherwise keep all of its audio in memory.
_NOT_COLLECTED = frozenset({LiveEventType.AUDIO_DELTA})


class LiveSession:
    """One conversation: its participants, transcript and event stream.

    Agent participants (``participant_type == AGENT``) are expected to follow
    the AgentAdapter interface: ``join(session_id, room_id=, user_id=,
    history=)``, ``process(event)`` and ``cancel(turn_id)``.
    """

    def __init__(
        self,
        room_id: str,
        owner_id: str = "unknown_user",
        transport_type: TransportType = TransportType.IN_PROCESS,
        history: Optional[InConversationHistory] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        access_check: Optional[Callable[[Participant], bool]] = None,
        max_participants: Optional[int] = None,
        max_history: int = 10,
        transcript_limit: int = 1000,
        on_end: Optional[Callable[["LiveSession"], None]] = None,
        store: Optional[ConversationStore] = None,
    ):
        self.session_id = session_id or uuid.uuid4().hex
        self.room_id = room_id
        self.owner_id = owner_id
        self.transport_type = TransportType(transport_type)
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.status = SessionStatus.CREATED
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self.participants: Dict[str, Participant] = {}
        # Conversation history handed to agent participants. Shared by every
        # agent of this session; per-session unless the room passes its own.
        self._owns_history = history is None
        self.history = history or InConversationHistory(
            messages=[], max_length=max_history
        )
        self.store = store
        self.resumed = False
        self.transcript: Deque[LiveEvent] = deque(maxlen=transcript_limit)
        self.dispatcher = EventDispatcher()
        self.max_participants = max_participants
        self._access_check = access_check
        self._on_end = on_end
        self._lock = asyncio.Lock()
        self._ending = False
        # completion signal of each running dispatch -> its turn id
        self._inflight: Dict[asyncio.Event, str] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def restore(self, events: Iterable[LiveEvent]) -> int:
        """Load earlier events of this session (e.g. from a store) before start.

        Fills the transcript and, when the session owns its history, rebuilds
        the agents' conversation history. Returns the number of events.
        """
        if self.status != SessionStatus.CREATED:
            raise RuntimeError("restore() must be called before start()")
        events = [e for e in events if e.session_id == self.session_id]
        self.transcript.extend(events)
        if self._owns_history:
            history_from_events(events, history=self.history)
        self.resumed = bool(events)
        return len(events)

    async def start(self, participants: Iterable[Participant] = ()) -> None:
        if self.status != SessionStatus.CREATED:
            raise RuntimeError(f"Session {self.session_id} was already started")
        self.status = SessionStatus.ACTIVE
        self.started_at = time.time()
        self.publish(
            self._system_event(
                LiveEventType.SESSION_STARTED,
                {
                    "owner_id": self.owner_id,
                    "transport_type": self.transport_type.value,
                    "resumed": self.resumed,
                },
            )
        )
        for participant in participants:
            await self.add_participant(participant)

    async def end(self, cancel_timeout: float = 5.0) -> None:
        """Cancel running turns, remove every participant and close.

        Running turns are cancelled first and given ``cancel_timeout``
        seconds to finish, so their TURN_CANCELLED events reach subscribers
        before the session closes.
        """
        if self.status == SessionStatus.ENDED or self._ending:
            return
        self._ending = True
        if self._inflight:
            for turn_id in set(self._inflight.values()):
                await self.cancel(turn_id)
            done_signals = [signal.wait() for signal in self._inflight]
            try:
                await asyncio.wait_for(
                    asyncio.gather(*done_signals), timeout=cancel_timeout
                )
            except asyncio.TimeoutError:
                pass
        for participant_id in list(self.participants):
            await self.remove_participant(participant_id)
        self.status = SessionStatus.ENDED
        self.ended_at = time.time()
        self.publish(self._system_event(LiveEventType.SESSION_ENDED))
        self.dispatcher.close()
        if self._on_end:
            self._on_end(self)

    @property
    def is_active(self) -> bool:
        """True while the session accepts new turns (not ended or ending)."""
        return self.status == SessionStatus.ACTIVE and not self._ending

    @property
    def duration(self) -> Optional[float]:
        if self.started_at is None:
            return None
        return (self.ended_at or time.time()) - self.started_at

    # ------------------------------------------------------------------
    # Participants
    # ------------------------------------------------------------------
    async def add_participant(self, participant: Participant) -> None:
        self._require_active()
        async with self._lock:
            pid = participant.participant_id
            if pid in self.participants:
                return
            if (
                self.max_participants is not None
                and len(self.participants) >= self.max_participants
            ):
                raise RuntimeError(
                    f"Session {self.session_id} is full "
                    f"({self.max_participants} participants)"
                )
            if self._access_check and not self._access_check(participant):
                raise PermissionError(
                    f"{pid} is not allowed to join session {self.session_id}"
                )
            if participant.participant_type == ParticipantType.AGENT:
                await participant.join(
                    self.session_id,
                    room_id=self.room_id,
                    user_id=self.owner_id,
                    history=self.history,
                )
            else:
                await participant.join(self.session_id)
            self.participants[pid] = participant
        self.publish(
            self._system_event(
                LiveEventType.PARTICIPANT_JOINED, self._describe(participant)
            )
        )

    async def remove_participant(self, participant_id: str) -> bool:
        participant = self.participants.pop(participant_id, None)
        if participant is None:
            return False
        await participant.leave(self.session_id)
        self.publish(
            self._system_event(
                LiveEventType.PARTICIPANT_LEFT, self._describe(participant)
            )
        )
        return True

    def get_participant(self, participant_id: str) -> Participant:
        try:
            return self.participants[participant_id]
        except KeyError:
            raise ValueError(
                f"{participant_id!r} is not in session {self.session_id}"
            ) from None

    @property
    def agents(self) -> List[Participant]:
        return [
            p
            for p in self.participants.values()
            if p.participant_type == ParticipantType.AGENT
        ]

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def subscribe(
        self,
        types: Optional[Iterable[LiveEventType]] = None,
        max_queue: Optional[int] = None,
        on_overflow: Optional[Callable[[], None]] = None,
    ) -> Subscription:
        """Receive every event published from now on (optionally filtered).

        ``max_queue`` bounds how far the subscriber may fall behind before it
        is dropped, calling ``on_overflow`` (see :class:`Subscription`).
        """
        return self.dispatcher.subscribe(
            types, max_queue=max_queue, on_overflow=on_overflow
        )

    def publish(self, event: LiveEvent) -> None:
        if event.session_id != self.session_id:
            raise ValueError(
                f"Event for session {event.session_id!r} published to "
                f"session {self.session_id!r}"
            )
        if event.room_id is None:
            event.room_id = self.room_id
        if event.type not in _NOT_IN_TRANSCRIPT:
            self.transcript.append(event)
            if self.store is not None:
                try:
                    self.store.append(event)
                except Exception:
                    logger.exception(
                        "Failed to store event %s of session %s",
                        event.event_id,
                        self.session_id,
                    )
        self.dispatcher.publish(event)

    async def dispatch(
        self, event: LiveEvent, to: str, publish_input: bool = True
    ) -> List[LiveEvent]:
        """Deliver an input event to one agent participant.

        The input (unless ``publish_input`` is False, e.g. when the caller
        already published it before sending it to several agents) and every
        event the agent produces are published to the session. Returns the
        agent's events (except audio chunks) once its turn is over.
        """
        self._require_active()
        self.check_sender(event)
        target = self.get_participant(to)
        if target.participant_type != ParticipantType.AGENT:
            raise ValueError(f"{to!r} is not an agent participant")
        if event.turn_id is None:
            event.turn_id = uuid.uuid4().hex

        if publish_input:
            self.publish(event)
        outputs: List[LiveEvent] = []
        done = asyncio.Event()
        self._inflight[done] = event.turn_id
        try:
            async with aclosing(target.process(event)) as stream:
                async for out in stream:
                    self.publish(out)
                    if out.type not in _NOT_COLLECTED:
                        outputs.append(out)
        finally:
            del self._inflight[done]
            done.set()
        return outputs

    def check_sender(self, event: LiveEvent) -> None:
        """Raise PermissionError unless the event comes from a participant."""
        if event.sender_id not in self.participants:
            raise PermissionError(
                f"{event.sender_id!r} is not a participant of session "
                f"{self.session_id}"
            )

    async def cancel(self, turn_id: str) -> bool:
        """Cancel a running turn, whichever agent is executing it."""
        results = [await agent.cancel(turn_id) for agent in self.agents]
        return any(results)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "room_id": self.room_id,
            "owner_id": self.owner_id,
            "transport_type": self.transport_type.value,
            "status": self.status.value,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "participants": [self._describe(p) for p in self.participants.values()],
            "metadata": dict(self.metadata),
        }

    def _require_active(self) -> None:
        if not self.is_active:
            state = "ending" if self._ending else self.status.value
            raise RuntimeError(f"Session {self.session_id} is {state}, not active")

    def _system_event(self, type_: LiveEventType, content: Any = None) -> LiveEvent:
        return LiveEvent(
            type=type_,
            session_id=self.session_id,
            room_id=self.room_id,
            sender_id=SYSTEM_SENDER,
            content=content,
        )

    @staticmethod
    def _describe(participant: Participant) -> Dict[str, Any]:
        return {
            "participant_id": participant.participant_id,
            "name": participant.name,
            "participant_type": participant.participant_type.value,
        }

    def __repr__(self) -> str:
        return (
            f"LiveSession(id={self.session_id!r}, room={self.room_id!r}, "
            f"status={self.status.value}, participants={len(self.participants)})"
        )
