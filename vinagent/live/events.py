"""Event types exchanged inside the Vinagent Live runtime."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"


class LiveEventType(str, Enum):
    TEXT_INPUT = "text.input"
    TEXT_DELTA = "text.delta"
    TEXT_DONE = "text.done"
    AUDIO_INPUT = "audio.input"
    AUDIO_DELTA = "audio.delta"
    TOOL_RESULT = "tool.result"
    TURN_CANCELLED = "turn.cancelled"
    ERROR = "error"
    SESSION_STARTED = "session.started"
    SESSION_ENDED = "session.ended"
    PARTICIPANT_JOINED = "participant.joined"
    PARTICIPANT_LEFT = "participant.left"


SYSTEM_SENDER = "system"


@dataclass
class LiveEvent:
    """A single message flowing through a LiveSession.

    ``turn_id`` groups every event produced in response to one user input.
    """

    type: LiveEventType
    session_id: str
    sender_id: str
    content: Any = None
    turn_id: Optional[str] = None
    room_id: Optional[str] = None
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
