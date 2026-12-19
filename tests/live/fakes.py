"""Test doubles shared by the Live runtime tests."""

import asyncio

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from vinagent.memory.history import InConversationHistory


class FakeAgent:
    """Mimics the attributes of vinagent.agent.agent.Agent that the adapter touches."""

    def __init__(self, script=None, delay=0.0, block_event=None, raise_exc=None):
        self.name = "fake"
        self.num_buffered_messages = 10
        self.in_conversation_history = InConversationHistory(messages=[], max_length=10)
        self._user_id = "unknown_user"
        self._thread_id = None
        self.script = script
        self.delay = delay
        self.block_event = block_event
        self.raise_exc = raise_exc
        self.seen = []

    async def astream(self, query, user_id=None, **kwargs):
        self.seen.append(
            dict(
                query=query,
                user_id=self._user_id,
                thread_id=self._thread_id,
                kwargs=kwargs,
            )
        )
        if self.raise_exc:
            raise self.raise_exc
        self.in_conversation_history.add_message(HumanMessage(content=query))
        if self.block_event is not None:
            await self.block_event.wait()
        items = self.script or [AIMessageChunk(content=c) for c in f"echo:{query}"]
        for item in items:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield item
        self.in_conversation_history.add_message(AIMessage(content=f"echo:{query}"))


async def collect(agen):
    return [ev async for ev in agen]
