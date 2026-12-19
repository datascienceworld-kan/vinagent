"""AgentRegistry: register and discover the agents available in a room."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
)

from vinagent.live.events import Modality
from vinagent.live.participant import Participant, ParticipantType


@dataclass(frozen=True)
class AgentCard:
    """What routers know about an agent: identity, purpose and abilities."""

    agent_id: str
    name: str
    description: str = ""
    modalities: FrozenSet[Modality] = frozenset()
    tags: FrozenSet[str] = frozenset()
    priority: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_participant(
        cls,
        agent: Participant,
        description: Optional[str] = None,
        tags: Iterable[str] = (),
        priority: int = 0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "AgentCard":
        if description is None:
            # AgentAdapter wraps a vinagent Agent, whose description is reused.
            wrapped = getattr(agent, "agent", None)
            description = getattr(wrapped, "description", None) or ""
        return cls(
            agent_id=agent.participant_id,
            name=agent.name,
            description=description,
            modalities=frozenset(getattr(agent, "capabilities", ()) or ()),
            tags=frozenset(tags),
            priority=priority,
            metadata=dict(metadata or {}),
        )

    def supports(self, modality: Optional[Modality]) -> bool:
        return modality is None or modality in self.modalities


class AgentRegistry:
    """Agents keyed by participant id, each with an AgentCard."""

    def __init__(self) -> None:
        self._agents: Dict[str, Participant] = {}
        self._cards: Dict[str, AgentCard] = {}

    def register(
        self,
        agent: Participant,
        description: Optional[str] = None,
        tags: Iterable[str] = (),
        priority: int = 0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AgentCard:
        if agent.participant_type != ParticipantType.AGENT:
            raise ValueError("Only agent participants can be registered")
        agent_id = agent.participant_id
        existing = self._agents.get(agent_id)
        if existing is not None and existing is not agent:
            raise ValueError(f"Agent id {agent_id!r} already registered")
        card = AgentCard.from_participant(
            agent,
            description=description,
            tags=tags,
            priority=priority,
            metadata=metadata,
        )
        self._agents[agent_id] = agent
        self._cards[agent_id] = card
        return card

    def unregister(self, agent_id: str) -> bool:
        self._cards.pop(agent_id, None)
        return self._agents.pop(agent_id, None) is not None

    def get(self, agent_id: str) -> Participant:
        try:
            return self._agents[agent_id]
        except KeyError:
            raise ValueError(f"Agent {agent_id!r} is not registered") from None

    def card(self, agent_id: str) -> AgentCard:
        try:
            return self._cards[agent_id]
        except KeyError:
            raise ValueError(f"Agent {agent_id!r} is not registered") from None

    def is_registered(self, agent: Participant) -> bool:
        return self._agents.get(agent.participant_id) is agent

    def find(
        self,
        modality: Optional[Modality] = None,
        tags: Iterable[str] = (),
        predicate: Optional[Callable[[AgentCard], bool]] = None,
    ) -> List[AgentCard]:
        """Cards matching every filter, highest priority first.

        Ties keep registration order.
        """
        wanted = frozenset(tags)
        cards = [
            card
            for card in self._cards.values()
            if card.supports(modality)
            and wanted <= card.tags
            and (predicate is None or predicate(card))
        ]
        return sorted(cards, key=lambda c: -c.priority)

    @property
    def agents(self) -> Mapping[str, Participant]:
        """Read-only view of the registered agents."""
        return MappingProxyType(self._agents)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self._agents

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._agents))

    def __len__(self) -> int:
        return len(self._agents)
