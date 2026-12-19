"""Routing strategies: which agent(s) of a session answer an input event.

A strategy receives the candidate AgentCards (already filtered by the
orchestrator to agents that support the event's modality) and returns the ids
of the chosen agents, or an empty list to abstain. ``ChainRouter`` tries
strategies in order until one chooses.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Sequence

from vinagent.live.events import LiveEvent, LiveEventType
from vinagent.live.registry import AgentCard

if TYPE_CHECKING:
    from vinagent.live.session import LiveSession

logger = logging.getLogger(__name__)

_MENTION = re.compile(r"@([\w.\-:]+)")


def _ids(candidates: Sequence[AgentCard]) -> List[str]:
    return [card.agent_id for card in candidates]


class RoutingStrategy(ABC):
    @abstractmethod
    async def select(
        self,
        event: LiveEvent,
        session: "LiveSession",
        candidates: Sequence[AgentCard],
    ) -> List[str]:
        """Return the ids of the agents that should answer, best first."""

    def on_routed(self, session: "LiveSession", agent_ids: Sequence[str]) -> None:
        """Called after the event was handed to ``agent_ids``."""


class ExplicitRouter(RoutingStrategy):
    """Honours ``event.metadata["to"]``: an agent id or a list of ids."""

    def __init__(self, key: str = "to"):
        self.key = key

    async def select(self, event, session, candidates):
        target = event.metadata.get(self.key)
        if not target:
            return []
        wanted = [target] if isinstance(target, str) else list(target)
        known = set(_ids(candidates))
        return [agent_id for agent_id in wanted if agent_id in known]


class MentionRouter(RoutingStrategy):
    """Picks agents mentioned in a text message as ``@agent_id`` or ``@Name``.

    Names are matched case-insensitively with spaces removed, so the agent
    "Chat Assistant" answers to ``@ChatAssistant``.
    """

    async def select(self, event, session, candidates):
        if not isinstance(event.content, str):
            return []
        aliases: Dict[str, str] = {}
        for card in candidates:
            aliases.setdefault(card.agent_id.lower(), card.agent_id)
            aliases.setdefault(card.name.replace(" ", "").lower(), card.agent_id)
        chosen: List[str] = []
        for token in _MENTION.findall(event.content):
            agent_id = aliases.get(token.lower().rstrip(".:,"))
            if agent_id and agent_id not in chosen:
                chosen.append(agent_id)
        return chosen


class PriorityRouter(RoutingStrategy):
    """Picks the highest-priority candidate (candidates arrive sorted)."""

    async def select(self, event, session, candidates):
        return _ids(candidates[:1])


class BroadcastRouter(RoutingStrategy):
    """Every candidate answers, highest priority first (group discussion)."""

    async def select(self, event, session, candidates):
        return _ids(candidates)


class StickyRouter(RoutingStrategy):
    """Keeps a session talking to the agent that answered it last."""

    def __init__(self) -> None:
        self._last: Dict[str, List[str]] = {}

    async def select(self, event, session, candidates):
        known = set(_ids(candidates))
        return [a for a in self._last.get(session.session_id, []) if a in known]

    def on_routed(self, session, agent_ids):
        self._last[session.session_id] = list(agent_ids)

    def forget(self, session_id: str) -> None:
        self._last.pop(session_id, None)


class LLMRouter(RoutingStrategy):
    """Asks an LLM to choose agents from their names and descriptions.

    Abstains (so a ChainRouter can fall back) when the event is not text,
    the LLM answers NONE or names no known agent, or the call fails.
    """

    SYSTEM_PROMPT = (
        "You route messages in a live chat room to the agent best suited to "
        "answer. Reply with only the id of the chosen agent, or up to "
        "{max_agents} ids separated by commas when several agents must "
        "contribute. Reply NONE if no agent fits."
    )

    def __init__(self, llm: Any, max_agents: int = 1, history_size: int = 6):
        self.llm = llm
        self.max_agents = max_agents
        self.history_size = history_size

    async def select(self, event, session, candidates):
        if not isinstance(event.content, str) or not candidates:
            return []
        messages = [
            ("system", self.SYSTEM_PROMPT.format(max_agents=self.max_agents)),
            ("human", self._prompt(event, session, candidates)),
        ]
        try:
            response = await self.llm.ainvoke(messages)
        except Exception:
            logger.exception("LLMRouter failed; abstaining")
            return []
        text = getattr(response, "content", response)
        return self._parse(str(text), candidates)

    def _prompt(self, event, session, candidates) -> str:
        agents = "\n".join(
            f"- {card.agent_id}: {card.name}"
            + (f" - {card.description}" if card.description else "")
            + (f" [tags: {', '.join(sorted(card.tags))}]" if card.tags else "")
            for card in candidates
        )
        recent = [
            f"{e.sender_id}: {e.content}"
            for e in session.transcript
            if e.type in (LiveEventType.TEXT_INPUT, LiveEventType.TEXT_DONE)
            and e.event_id != event.event_id
        ][-self.history_size :]
        parts = [f"Agents:\n{agents}"]
        if recent:
            parts.append("Recent conversation:\n" + "\n".join(recent))
        parts.append(f"New message from {event.sender_id}: {event.content}")
        return "\n\n".join(parts)

    def _parse(self, text: str, candidates: Sequence[AgentCard]) -> List[str]:
        found = []
        for agent_id in _ids(candidates):
            match = re.search(rf"(?<![\w.\-:]){re.escape(agent_id)}(?![\w.\-:])", text)
            if match:
                found.append((match.start(), agent_id))
        return [agent_id for _, agent_id in sorted(found)][: self.max_agents]


class ChainRouter(RoutingStrategy):
    """Asks each strategy in turn; the first non-empty choice wins."""

    def __init__(self, strategies: Iterable[RoutingStrategy]):
        self.strategies = list(strategies)

    async def select(self, event, session, candidates):
        for strategy in self.strategies:
            chosen = await strategy.select(event, session, candidates)
            if chosen:
                return chosen
        return []

    def on_routed(self, session, agent_ids):
        for strategy in self.strategies:
            strategy.on_routed(session, agent_ids)


def default_strategy() -> RoutingStrategy:
    """Explicit target, then @mentions, then the highest-priority agent."""
    return ChainRouter([ExplicitRouter(), MentionRouter(), PriorityRouter()])
