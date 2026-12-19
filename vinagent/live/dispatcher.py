"""In-process publish/subscribe for LiveEvents.

Transports (WebSocket, WebRTC) subscribe here to forward a session's events
to clients.
"""

from __future__ import annotations

import asyncio
from typing import Iterable, List, Optional

from vinagent.live.events import LiveEvent, LiveEventType

_CLOSED = object()


class Subscription:
    """An async iterator over the events published after it was created.

    Iteration ends after ``close()`` (or when the dispatcher closes), once the
    events already queued have been delivered.
    """

    def __init__(
        self,
        dispatcher: "EventDispatcher",
        types: Optional[Iterable[LiveEventType]] = None,
    ):
        self._dispatcher = dispatcher
        self._queue: asyncio.Queue = asyncio.Queue()
        self.types = frozenset(types) if types else None
        self.closed = False

    def _offer(self, event: LiveEvent) -> None:
        if not self.closed and (self.types is None or event.type in self.types):
            self._queue.put_nowait(event)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._dispatcher._remove(self)
        self._queue.put_nowait(_CLOSED)

    def __aiter__(self) -> "Subscription":
        return self

    async def __anext__(self) -> LiveEvent:
        item = await self._queue.get()
        if item is _CLOSED:
            self._queue.put_nowait(_CLOSED)  # keep later calls from blocking
            raise StopAsyncIteration
        return item


class EventDispatcher:
    """Fans every published event out to all open subscriptions.

    Queues are unbounded: a subscriber that stops reading keeps its events in
    memory until it closes its subscription.
    """

    def __init__(self) -> None:
        self._subscriptions: List[Subscription] = []
        self.closed = False

    def subscribe(
        self, types: Optional[Iterable[LiveEventType]] = None
    ) -> Subscription:
        sub = Subscription(self, types)
        if self.closed:
            sub.close()
        else:
            self._subscriptions.append(sub)
        return sub

    def publish(self, event: LiveEvent) -> None:
        for sub in list(self._subscriptions):
            sub._offer(event)

    def close(self) -> None:
        self.closed = True
        for sub in list(self._subscriptions):
            sub.close()

    def _remove(self, sub: Subscription) -> None:
        if sub in self._subscriptions:
            self._subscriptions.remove(sub)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscriptions)
