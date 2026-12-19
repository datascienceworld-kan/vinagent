"""Per-session execution context for agent adapters."""

from __future__ import annotations

from dataclasses import dataclass, field

from vinagent.memory.history import InConversationHistory


@dataclass
class ExecutionContext:
    """State that belongs to one (adapter, session) pair.

    Pass the same ``history`` object to several adapters joining one session
    to let them share the conversation (e.g. text and voice of the same user).
    """

    room_id: str
    session_id: str
    user_id: str = "unknown_user"
    history: InConversationHistory = field(
        default_factory=lambda: InConversationHistory(messages=[], max_length=10)
    )

    @property
    def thread_id(self) -> str:
        return self.session_id
