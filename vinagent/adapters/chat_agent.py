"""Text modality adapter."""

from __future__ import annotations

from contextlib import aclosing
from typing import AsyncIterator

from vinagent.adapters.agent_adapter import AgentAdapter
from vinagent.live.events import LiveEvent, LiveEventType, Modality


class ChatAgent(AgentAdapter):
    """Answers TEXT_INPUT events with a stream of text events."""

    capabilities = frozenset({Modality.TEXT})

    async def process(self, event: LiveEvent) -> AsyncIterator[LiveEvent]:
        if event.type != LiveEventType.TEXT_INPUT:
            raise ValueError(f"ChatAgent does not handle {event.type.value} events")
        # aclosing: if the caller stops early, close run_turn now so the
        # agent task is cancelled instead of running on until GC.
        async with aclosing(
            self.run_turn(str(event.content), event.session_id, event.turn_id)
        ) as stream:
            async for out in stream:
                yield out
