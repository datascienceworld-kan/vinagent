"""Participants of a LiveSession: humans and agents."""

from __future__ import annotations

import uuid
from abc import ABC
from enum import Enum
from typing import Optional, Set


class ParticipantType(str, Enum):
    HUMAN = "human"
    AGENT = "agent"


class ParticipantStatus(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"
    BUSY = "busy"
    LEFT = "left"


class Participant(ABC):
    """Base class for anything that can join a LiveSession."""

    def __init__(
        self,
        participant_type: ParticipantType,
        name: str,
        participant_id: Optional[str] = None,
    ):
        self.participant_id = participant_id or uuid.uuid4().hex
        self.participant_type = participant_type
        self.name = name
        self.status = ParticipantStatus.IDLE
        self.session_ids: Set[str] = set()

    async def join(self, session_id: str, **kwargs) -> None:
        self.session_ids.add(session_id)
        self.status = ParticipantStatus.ACTIVE

    async def leave(self, session_id: str) -> None:
        self.session_ids.discard(session_id)
        if not self.session_ids:
            self.status = ParticipantStatus.LEFT

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(id={self.participant_id!r}, "
            f"name={self.name!r}, status={self.status.value})"
        )


class HumanParticipant(Participant):
    def __init__(self, user_id: str, name: Optional[str] = None):
        super().__init__(
            ParticipantType.HUMAN, name=name or user_id, participant_id=user_id
        )
