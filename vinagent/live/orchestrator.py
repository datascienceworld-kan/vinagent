"""Orchestrator: route input events of a session to the right agents.

For each input event the orchestrator

1. finds the candidate agents: those in the session or registered in the
   room (when ``auto_activate``) that support the event's modality;
2. asks its RoutingStrategy which of them answer;
3. adds chosen agents that are not yet in the session (activation);
4. runs their turns, applying the BusyPolicy when an agent is still busy
   with an earlier turn of the same session;
5. with ``max_handoffs > 0``, forwards a reply that @mentions other agents
   to them (agent-to-agent collaboration), up to ``max_handoffs`` hops.

It does not plan multi-step tasks; for that, wrap a DynamicCrew as an agent.
"""

from __future__ import annotations

import asyncio
import uuid
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from vinagent.live.events import SYSTEM_SENDER, LiveEvent, LiveEventType, Modality
from vinagent.live.participant import Participant, ParticipantType
from vinagent.live.registry import AgentCard
from vinagent.live.routing import MentionRouter, RoutingStrategy, default_strategy

if TYPE_CHECKING:
    from vinagent.live.room import LiveChatRoom
    from vinagent.live.session import LiveSession

INPUT_MODALITIES: Dict[LiveEventType, Modality] = {
    LiveEventType.TEXT_INPUT: Modality.TEXT,
    LiveEventType.AUDIO_INPUT: Modality.AUDIO,
}


class BusyPolicy(str, Enum):
    """What to do when a chosen agent is still answering in the session."""

    QUEUE = "queue"  # wait for the running turn, then answer
    INTERRUPT = "interrupt"  # cancel the running turn (barge-in), then answer
    PARALLEL = "parallel"  # answer at the same time


class FanOut(str, Enum):
    """How several chosen agents answer the same event."""

    SEQUENTIAL = "sequential"  # one after another; later agents see replies
    PARALLEL = "parallel"  # all at once


class Orchestrator:
    """Routes the input events of a room's sessions to its agents.

    Args:
        room: The room whose sessions and registry are used.
        strategy: Chooses the answering agents; see :mod:`routing`.
        busy_policy: What to do when a chosen agent is still busy.
        fan_out: How several chosen agents answer one event.
        auto_activate: Let registered agents join a session when chosen.
        max_handoffs: How many agent-to-agent hops one user message may
            trigger. A finished reply that @mentions another agent of the
            room is forwarded to it as a TEXT_INPUT whose metadata carries
            ``handoff_from``, ``handoff_depth`` and ``parent_turn_id``.
            0 (default) disables handoffs.
    """

    def __init__(
        self,
        room: "LiveChatRoom",
        strategy: Optional[RoutingStrategy] = None,
        busy_policy: BusyPolicy = BusyPolicy.QUEUE,
        fan_out: FanOut = FanOut.SEQUENTIAL,
        auto_activate: bool = True,
        max_handoffs: int = 0,
    ):
        self.room = room
        self.strategy = strategy or default_strategy()
        self.busy_policy = BusyPolicy(busy_policy)
        self.fan_out = FanOut(fan_out)
        self.auto_activate = auto_activate
        self.max_handoffs = max_handoffs
        self._mentions = MentionRouter()
        # (session_id, agent_id) -> lock serializing turns (QUEUE/INTERRUPT)
        self._locks: Dict[Tuple[str, str], asyncio.Lock] = {}
        self._users: Dict[Tuple[str, str], int] = {}
        # (session_id, agent_id) -> turn ids currently running
        self._running: Dict[Tuple[str, str], Set[str]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def handle(self, event: LiveEvent) -> List[LiveEvent]:
        """Route one input event and return every event the agents produced.

        Events of handoffs it triggered follow, including the forwarded
        TEXT_INPUT events. When no agent can answer, an ERROR event is
        published to the session and returned instead.
        """
        return await self._handle(event, depth=0, targets=None)

    async def _handle(
        self, event: LiveEvent, depth: int, targets: Optional[List[str]]
    ) -> List[LiveEvent]:
        session = self.room.get_session(event.session_id)
        modality = INPUT_MODALITIES.get(event.type)
        if modality is None:
            raise ValueError(f"{event.type.value} is not an input event")
        session.check_sender(event)
        if event.turn_id is None:
            event.turn_id = uuid.uuid4().hex

        candidates = self.candidates(session, modality)
        if targets is not None:
            chosen = list(targets)
        elif candidates:
            chosen = await self.strategy.select(event, session, candidates)
        else:
            chosen = []
        known = {card.agent_id for card in candidates}
        chosen = list(dict.fromkeys(a for a in chosen if a in known))
        if not chosen:
            session.publish(event)
            error = self._error(
                session,
                event,
                f"No agent in this room can handle {modality.value} input",
            )
            session.publish(error)
            return [error]

        agents = [await self._activate(session, agent_id) for agent_id in chosen]
        session.publish(event)
        if targets is None:
            self.strategy.on_routed(session, chosen)

        if self.fan_out == FanOut.PARALLEL and len(agents) > 1:
            results = await asyncio.gather(
                *(self._run(session, agent, event) for agent in agents)
            )
            outputs = [out for result in results for out in result]
        else:
            outputs = []
            for agent in agents:
                outputs += await self._run(session, agent, event)

        if depth < self.max_handoffs:
            outputs += await self._handoffs(session, event, outputs, depth)
        return outputs

    async def _handoffs(
        self,
        session: "LiveSession",
        event: LiveEvent,
        outputs: List[LiveEvent],
        depth: int,
    ) -> List[LiveEvent]:
        """Forward replies that @mention other agents to those agents."""
        produced: List[LiveEvent] = []
        for reply in [o for o in outputs if o.type == LiveEventType.TEXT_DONE]:
            if not session.is_active or not isinstance(reply.content, str):
                break
            others = [
                card
                for card in self.candidates(session, Modality.TEXT)
                if card.agent_id != reply.sender_id
            ]
            targets = await self._mentions.select(reply, session, others)
            if not targets or reply.sender_id not in session.participants:
                continue
            handoff = LiveEvent(
                type=LiveEventType.TEXT_INPUT,
                session_id=session.session_id,
                room_id=session.room_id,
                sender_id=reply.sender_id,
                content=reply.content,
                metadata={
                    "handoff_from": reply.sender_id,
                    "handoff_to": targets,
                    "handoff_depth": depth + 1,
                    "parent_turn_id": event.turn_id,
                },
            )
            produced.append(handoff)
            produced += await self._handle(handoff, depth + 1, targets)
        return produced

    def candidates(self, session: "LiveSession", modality: Modality) -> List[AgentCard]:
        """Agents able to answer ``modality`` in ``session``, best first."""
        registry = self.room.registry
        cards: List[AgentCard] = []
        seen: Set[str] = set()
        for card in registry.find(modality=modality):
            if card.agent_id in session.participants or self.auto_activate:
                cards.append(card)
                seen.add(card.agent_id)
        # agents still in the session after being unregistered from the room
        for agent in session.agents:
            if agent.participant_id in seen:
                continue
            card = AgentCard.from_participant(agent)
            if card.supports(modality):
                cards.append(card)
        return cards

    def running_turns(self, session_id: str) -> List[str]:
        return [
            turn
            for (sid, _), turns in self._running.items()
            if sid == session_id
            for turn in turns
        ]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    async def _activate(self, session: "LiveSession", agent_id: str) -> Participant:
        if agent_id in session.participants:
            return session.participants[agent_id]
        agent = self.room.registry.get(agent_id)
        await session.add_participant(agent)
        return agent

    async def _run(
        self, session: "LiveSession", agent: Participant, event: LiveEvent
    ) -> List[LiveEvent]:
        key = (session.session_id, agent.participant_id)
        if self.busy_policy == BusyPolicy.PARALLEL:
            return await self._dispatch(session, agent, event, key)

        if self.busy_policy == BusyPolicy.INTERRUPT:
            for turn_id in list(self._running.get(key, ())):
                await agent.cancel(turn_id)

        lock = self._locks.setdefault(key, asyncio.Lock())
        self._users[key] = self._users.get(key, 0) + 1
        try:
            async with lock:
                if not session.is_active:
                    return []
                return await self._dispatch(session, agent, event, key)
        finally:
            self._users[key] -= 1
            if self._users[key] == 0:
                del self._users[key]
                del self._locks[key]

    async def _dispatch(self, session, agent, event, key) -> List[LiveEvent]:
        if agent.participant_id not in session.participants:
            return []  # left the session while waiting
        running = self._running.setdefault(key, set())
        running.add(event.turn_id)
        try:
            return await session.dispatch(
                event, to=agent.participant_id, publish_input=False
            )
        finally:
            running.discard(event.turn_id)
            if not running:
                self._running.pop(key, None)

    @staticmethod
    def _error(session: "LiveSession", event: LiveEvent, message: str) -> LiveEvent:
        return LiveEvent(
            type=LiveEventType.ERROR,
            session_id=session.session_id,
            room_id=session.room_id,
            sender_id=SYSTEM_SENDER,
            turn_id=event.turn_id,
            content=message,
        )
