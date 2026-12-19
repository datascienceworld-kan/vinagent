"""JSON wire protocol between Live clients and the server.

Client -> server messages (one JSON object per frame)::

    {"type": "text.input", "content": "Hello", "metadata": {...}, "turn_id": "optional"}
    {"type": "turn.cancel", "turn_id": "..."}
    {"type": "session.end"}
    {"type": "ping"}

Server -> client messages: every session event as ``LiveEvent.to_dict()``,
plus these control messages::

    {"type": "session.ready", "session": {...}, "transcript": [...events]}
    {"type": "pong"}
    {"type": "protocol.error", "message": "...", "turn_id": "optional"}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

from vinagent.live.events import LiveEvent

TEXT_INPUT = "text.input"
TURN_CANCEL = "turn.cancel"
SESSION_END = "session.end"
PING = "ping"
CLIENT_MESSAGE_TYPES = frozenset({TEXT_INPUT, TURN_CANCEL, SESSION_END, PING})

SESSION_READY = "session.ready"
PONG = "pong"
PROTOCOL_ERROR = "protocol.error"


class ProtocolError(ValueError):
    """A client message that does not follow the protocol."""


@dataclass
class ClientMessage:
    type: str
    content: Optional[str] = None
    turn_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def parse_client_message(raw: str, max_chars: int = 16_000) -> ClientMessage:
    """Validate one client frame. Raises ProtocolError when it is invalid."""
    if len(raw) > max_chars * 2 + 1024:
        raise ProtocolError("Message too large")
    try:
        data = json.loads(raw)
    except ValueError:
        raise ProtocolError("Message is not valid JSON") from None
    if not isinstance(data, dict):
        raise ProtocolError("Message must be a JSON object")
    msg_type = data.get("type")
    if msg_type not in CLIENT_MESSAGE_TYPES:
        raise ProtocolError(f"Unknown message type: {msg_type!r}")

    turn_id = data.get("turn_id")
    if turn_id is not None and (not isinstance(turn_id, str) or not turn_id):
        raise ProtocolError("turn_id must be a non-empty string")
    metadata = data.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ProtocolError("metadata must be an object")

    if msg_type == TEXT_INPUT:
        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProtocolError("text.input needs a non-empty string content")
        if len(content) > max_chars:
            raise ProtocolError(f"content is longer than {max_chars} characters")
        return ClientMessage(TEXT_INPUT, content, turn_id, metadata)
    if msg_type == TURN_CANCEL:
        if turn_id is None:
            raise ProtocolError("turn.cancel needs a turn_id")
        return ClientMessage(TURN_CANCEL, turn_id=turn_id)
    return ClientMessage(msg_type)


def encode_event(event: LiveEvent) -> str:
    return json.dumps(event.to_dict(), ensure_ascii=False)


def encode_control(msg_type: str, **fields: Any) -> str:
    return json.dumps({"type": msg_type, **fields}, ensure_ascii=False, default=str)


def session_ready(session_info: Dict[str, Any], transcript: Iterable[LiveEvent]) -> str:
    return encode_control(
        SESSION_READY,
        session=session_info,
        transcript=[event.to_dict() for event in transcript],
    )
