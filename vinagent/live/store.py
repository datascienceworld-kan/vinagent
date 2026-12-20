"""Conversation stores: persist the transcript of each LiveSession.

A store lets a session be resumed (for example after a WebSocket reconnect or
a process restart) with its transcript and conversation history restored.
It records conversation-level events per session and is independent of the
vinagent ``Memory`` module, which keeps long-term facts per user.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from langchain_core.messages import AIMessage, HumanMessage

from vinagent.live.events import LiveEvent, LiveEventType
from vinagent.memory.history import InConversationHistory

logger = logging.getLogger(__name__)

_SAFE_NAME = re.compile(r"^[\w.\-]{1,128}$")


class ConversationStore(ABC):
    """Append-only log of the events of each session."""

    @abstractmethod
    def append(self, event: LiveEvent) -> None:
        """Record one event; called for every transcript event of a session."""

    @abstractmethod
    def load(self, session_id: str) -> List[LiveEvent]:
        """All recorded events of a session, oldest first (empty if unknown)."""

    @abstractmethod
    def delete(self, session_id: str) -> bool:
        """Forget a session; True if it existed."""

    @abstractmethod
    def session_ids(self) -> List[str]:
        """Ids of the sessions with recorded events."""

    def exists(self, session_id: str) -> bool:
        return bool(self.load(session_id))


class InMemoryConversationStore(ConversationStore):
    """Keeps serialized events in memory; useful for tests and single processes."""

    def __init__(self) -> None:
        self._events: Dict[str, List[dict]] = {}

    def append(self, event: LiveEvent) -> None:
        self._events.setdefault(event.session_id, []).append(event.to_dict())

    def load(self, session_id: str) -> List[LiveEvent]:
        return [LiveEvent.from_dict(d) for d in self._events.get(session_id, [])]

    def delete(self, session_id: str) -> bool:
        return self._events.pop(session_id, None) is not None

    def session_ids(self) -> List[str]:
        return list(self._events)


class JsonlConversationStore(ConversationStore):
    """One JSON-lines file per session under ``directory``.

    Each append writes one short line synchronously; this keeps ordering
    simple and is cheap for chat-sized messages. Use a database-backed store
    for high-volume deployments.
    """

    def __init__(self, directory: Union[str, Path]):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, session_id: str) -> Path:
        if _SAFE_NAME.match(session_id) and session_id not in (".", ".."):
            name = session_id
        else:
            name = "sha256-" + hashlib.sha256(session_id.encode()).hexdigest()
        return self.directory / f"{name}.jsonl"

    def append(self, event: LiveEvent) -> None:
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with open(self.path_for(event.session_id), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def load(self, session_id: str) -> List[LiveEvent]:
        return self._read(self.path_for(session_id))

    def _read(self, path: Path) -> List[LiveEvent]:
        if not path.exists():
            return []
        events = []
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    events.append(LiveEvent.from_dict(json.loads(line)))
                except (ValueError, KeyError, TypeError):
                    logger.warning("Skipping corrupt line %s:%d", path, number)
        return events

    def delete(self, session_id: str) -> bool:
        path = self.path_for(session_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def session_ids(self) -> List[str]:
        ids = []
        for path in sorted(self.directory.glob("*.jsonl")):
            for event in self._read(path)[:1]:
                ids.append(event.session_id)
        return ids


def history_from_events(
    events: Iterable[LiveEvent],
    max_length: int = 10,
    history: Optional[InConversationHistory] = None,
) -> InConversationHistory:
    """Rebuild an agent conversation history from recorded events.

    User inputs (typed or transcribed speech) become HumanMessages and
    finished agent replies AIMessages.
    Agent-to-agent handoff inputs are skipped: the reply they repeat is
    already in the history.
    """
    history = history or InConversationHistory(messages=[], max_length=max_length)
    for event in events:
        if not isinstance(event.content, str):
            continue
        if event.type == LiveEventType.TRANSCRIPT:
            history.add_message(HumanMessage(content=event.content))
        elif event.type == LiveEventType.TEXT_INPUT:
            if event.metadata.get("handoff_from"):
                continue
            history.add_message(HumanMessage(content=event.content))
        elif event.type == LiveEventType.TEXT_DONE:
            history.add_message(AIMessage(content=event.content, name=event.sender_id))
    return history
