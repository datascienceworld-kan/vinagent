"""Lifecycle states of rooms and sessions."""

from enum import Enum


class RoomStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"


class SessionStatus(str, Enum):
    CREATED = "created"
    ACTIVE = "active"
    ENDED = "ended"


class TransportType(str, Enum):
    IN_PROCESS = "in_process"
    WEBSOCKET = "websocket"
    WEBRTC = "webrtc"
