"""LiveChatRoom: a conversation space that manages agents and sessions.

The room does not call LLMs, run tools or process media; it only decides who
may take part and keeps the lifecycle of its sessions.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Union,
)

from vinagent.live.events import LiveEvent, LiveEventType
from vinagent.live.participant import Participant, ParticipantType
from vinagent.live.registry import AgentRegistry
from vinagent.live.session import LiveSession
from vinagent.live.state import RoomStatus, TransportType
from vinagent.live.store import ConversationStore
from vinagent.memory.history import InConversationHistory

if TYPE_CHECKING:
    from vinagent.live.orchestrator import Orchestrator

AccessPolicy = Callable[[Participant], bool]


class LiveChatRoom:
    """Registers agent participants and runs sessions between them and users.

    Args:
        name: Human-readable room name.
        access_policy: Decides whether a human participant may join a session.
            Agents may join only if registered in the room. Defaults to
            allowing every human.
        max_participants_per_session: Upper bound on participants in one
            session, humans and agents together.
        share_history_across_sessions: Give every session the same room-level
            conversation history. Off by default, so sessions do not see each
            other's conversation.
        max_history: Length of the conversation history kept per session (or
            for the room when shared).
        store: Persists the transcript of every session so sessions can be
            resumed with ``create_session(session_id=..., resume=True)``.
        orchestrator: Decides which agent answers events passed to
            :meth:`send`. Defaults to an :class:`Orchestrator` with its
            default routing, created on first use.
    """

    def __init__(
        self,
        name: str,
        room_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        access_policy: Optional[AccessPolicy] = None,
        max_participants_per_session: Optional[int] = None,
        share_history_across_sessions: bool = False,
        max_history: int = 20,
        store: Optional[ConversationStore] = None,
        orchestrator: Optional["Orchestrator"] = None,
    ):
        self.room_id = room_id or uuid.uuid4().hex
        self.name = name
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.status = RoomStatus.OPEN
        self.created_at = time.time()
        self.closed_at: Optional[float] = None
        self.access_policy = access_policy
        self.max_participants_per_session = max_participants_per_session
        self.max_history = max_history
        self.history: Optional[InConversationHistory] = (
            InConversationHistory(messages=[], max_length=max_history)
            if share_history_across_sessions
            else None
        )
        self.registry = AgentRegistry()
        self.sessions: Dict[str, LiveSession] = {}
        self._orchestrator = orchestrator
        self.store = store

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------
    def register(
        self,
        agent: Participant,
        description: Optional[str] = None,
        tags: Iterable[str] = (),
        priority: int = 0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Participant:
        """Make an agent participant available to the sessions of this room.

        ``description`` defaults to the wrapped Agent's description; it,
        ``tags`` and ``priority`` are what routers use to pick an agent.
        """
        self._require_open()
        self.registry.register(
            agent,
            description=description,
            tags=tags,
            priority=priority,
            metadata=metadata,
        )
        return agent

    def unregister(self, agent_id: str) -> bool:
        """Stop offering an agent to new sessions; running sessions keep it."""
        return self.registry.unregister(agent_id)

    def get_agent(self, agent_id: str) -> Participant:
        return self.registry.get(agent_id)

    @property
    def agents(self) -> Mapping[str, Participant]:
        """Read-only view of the registered agents."""
        return self.registry.agents

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    @property
    def orchestrator(self) -> "Orchestrator":
        if self._orchestrator is None:
            from vinagent.live.orchestrator import Orchestrator

            self._orchestrator = Orchestrator(self)
        return self._orchestrator

    async def send(self, event: LiveEvent) -> List[LiveEvent]:
        """Route an input event of one of this room's sessions to its agents."""
        return await self.orchestrator.handle(event)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    async def create_session(
        self,
        user: Optional[Participant] = None,
        agents: Optional[Iterable[Union[str, Participant]]] = None,
        transport_type: TransportType = TransportType.IN_PROCESS,
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        resume: bool = False,
    ) -> LiveSession:
        """Start a session with a user and some registered agents.

        ``agents`` takes agent ids or registered agent objects; when omitted
        every registered agent joins.

        With ``resume=True`` and a ``store``, an earlier session with this
        ``session_id`` is continued: its transcript and history are restored.
        Only the user who started it may resume it, and only in this room.
        """
        self._require_open()
        if session_id is not None and session_id in self.sessions:
            raise ValueError(f"Session {session_id!r} already exists")
        owner_id = user.participant_id if user is not None else "unknown_user"
        previous = self._previous_events(session_id, owner_id, resume)
        members: List[Participant] = [user] if user is not None else []
        members += self._resolve_agents(agents)

        session = LiveSession(
            room_id=self.room_id,
            owner_id=owner_id,
            transport_type=transport_type,
            history=self.history,
            session_id=session_id,
            metadata=metadata,
            access_check=self._check_access,
            max_participants=self.max_participants_per_session,
            max_history=self.max_history,
            on_end=self._forget_session,
            store=self.store,
        )
        if previous:
            session.restore(previous)
        self.sessions[session.session_id] = session
        try:
            await session.start(members)
        except BaseException:
            await session.end()
            raise
        return session

    def get_session(self, session_id: str) -> LiveSession:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise ValueError(
                f"Session {session_id!r} is not active in room {self.name!r}"
            ) from None

    async def end_session(self, session_id: str) -> LiveSession:
        session = self.get_session(session_id)
        await session.end()
        return session

    async def close(self) -> None:
        """End every session and stop accepting new ones."""
        if self.status == RoomStatus.CLOSED:
            return
        self.status = RoomStatus.CLOSED
        self.closed_at = time.time()
        await asyncio.gather(*(s.end() for s in list(self.sessions.values())))

    async def __aenter__(self) -> "LiveChatRoom":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "name": self.name,
            "status": self.status.value,
            "created_at": self.created_at,
            "closed_at": self.closed_at,
            "agents": list(self.registry),
            "sessions": list(self.sessions),
            "shared_history": self.history is not None,
            "metadata": dict(self.metadata),
        }

    def _resolve_agents(
        self, agents: Optional[Iterable[Union[str, Participant]]]
    ) -> List[Participant]:
        if agents is None:
            return [self.registry.get(card.agent_id) for card in self.registry.find()]
        resolved = []
        for agent in agents:
            agent_id = agent if isinstance(agent, str) else agent.participant_id
            registered = self.get_agent(agent_id)
            if not isinstance(agent, str) and registered is not agent:
                raise ValueError(f"Agent {agent_id!r} is not registered")
            resolved.append(registered)
        return resolved

    def _previous_events(
        self, session_id: Optional[str], owner_id: str, resume: bool
    ) -> List[LiveEvent]:
        if session_id is None or self.store is None:
            return []
        events = self.store.load(session_id)
        if not events:
            return []
        if not resume:
            raise ValueError(
                f"Session {session_id!r} already has a stored conversation; "
                "pass resume=True to continue it"
            )
        if any(e.room_id not in (None, self.room_id) for e in events):
            raise PermissionError(f"Session {session_id!r} belongs to another room")
        started = next(
            (e for e in events if e.type == LiveEventType.SESSION_STARTED), None
        )
        stored_owner = (
            started.content.get("owner_id")
            if started is not None and isinstance(started.content, dict)
            else None
        )
        if stored_owner != owner_id:
            raise PermissionError(
                f"Session {session_id!r} can only be resumed by its owner"
            )
        return events

    def _check_access(self, participant: Participant) -> bool:
        if participant.participant_type == ParticipantType.AGENT:
            return self.registry.is_registered(participant)
        return self.access_policy(participant) if self.access_policy else True

    def _forget_session(self, session: LiveSession) -> None:
        self.sessions.pop(session.session_id, None)

    def _require_open(self) -> None:
        if self.status != RoomStatus.OPEN:
            raise RuntimeError(f"Room {self.name!r} is closed")

    def __repr__(self) -> str:
        return (
            f"LiveChatRoom(name={self.name!r}, status={self.status.value}, "
            f"agents={len(self.agents)}, sessions={len(self.sessions)})"
        )
