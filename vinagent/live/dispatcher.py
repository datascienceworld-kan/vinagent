"""In-process publish/subscribe for LiveEvents.

Transports (WebSocket, WebRTC) subscribe here to forward a session's events
to clients.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Callable, Iterable, List, Optional

from vinagent.live.events import LiveEvent, LiveEventType

logger = logging.getLogger(__name__)

_CLOSED = object()


class Subscription:
    """An async iterator over the events published after it was created.

    Iteration ends after ``close()`` (or when the dispatcher closes), once the
    events already queued have been delivered.

    With ``max_queue`` set, a subscriber that falls more than ``max_queue``
    events behind is dropped: its pending events are discarded, iteration
    ends, ``overflowed`` is True and ``on_overflow`` is called. Transports
    use it to disconnect slow clients (closing the connection also unblocks
    a send stuck on a client that stopped reading).
    """

    def __init__(
        self,
        dispatcher: "EventDispatcher",
        types: Optional[Iterable[LiveEventType]] = None,
        max_queue: Optional[int] = None,
        on_overflow: Optional[Callable[[], None]] = None,
    ):
        self._dispatcher = dispatcher
        self.on_overflow = on_overflow
        self._queue: asyncio.Queue = asyncio.Queue()
        self.types = frozenset(types) if types else None
        self.max_queue = max_queue
        self.closed = False
        self.overflowed = False

    def _offer(self, event: LiveEvent) -> None:
        if self.closed or (self.types is not None and event.type not in self.types):
            return
        if self.max_queue is not None and self._queue.qsize() >= self.max_queue:
            self.overflowed = True
            while not self._queue.empty():
                self._queue.get_nowait()
            self.close()
            if self.on_overflow is not None:
                try:
                    self.on_overflow()
                except Exception:
                    logger.exception("on_overflow callback failed")
            return
        self._queue.put_nowait(event)

    @property
    def pending(self) -> int:
        return self._queue.qsize()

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

    Queues are unbounded unless a subscription sets ``max_queue``.
    """

    def __init__(self) -> None:
        self._subscriptions: List[Subscription] = []
        self.closed = False

    def subscribe(
        self,
        types: Optional[Iterable[LiveEventType]] = None,
        max_queue: Optional[int] = None,
        on_overflow: Optional[Callable[[], None]] = None,
    ) -> Subscription:
        sub = Subscription(self, types, max_queue=max_queue, on_overflow=on_overflow)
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
