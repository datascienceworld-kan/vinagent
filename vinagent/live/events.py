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
    AUDIO_DONE = "audio.done"
    SPEECH_STARTED = "audio.speech_started"
    TRANSCRIPT = "audio.transcript"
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

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready form. Content that JSON cannot carry (audio bytes,
        streams) is dropped; other objects are converted with ``str``."""
        return {
            "type": self.type.value,
            "event_id": self.event_id,
            "session_id": self.session_id,
            "room_id": self.room_id,
            "sender_id": self.sender_id,
            "turn_id": self.turn_id,
            "content": to_jsonable(self.content),
            "created_at": self.created_at,
            "metadata": to_jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LiveEvent":
        kwargs: Dict[str, Any] = {
            "type": LiveEventType(data["type"]),
            "session_id": data["session_id"],
            "sender_id": data["sender_id"],
            "content": data.get("content"),
            "turn_id": data.get("turn_id"),
            "room_id": data.get("room_id"),
            "metadata": dict(data.get("metadata") or {}),
        }
        if data.get("event_id"):
            kwargs["event_id"] = data["event_id"]
        if data.get("created_at") is not None:
            kwargs["created_at"] = float(data["created_at"])
        return cls(**kwargs)


def to_jsonable(value: Any) -> Any:
    """Convert a value into something ``json.dumps`` accepts."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    if hasattr(value, "__aiter__") or hasattr(value, "__anext__"):
        return None
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    return str(value)
