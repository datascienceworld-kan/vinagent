"""Test doubles shared by the Live runtime tests."""

import asyncio

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from vinagent.memory.history import InConversationHistory


def lookup_price(item: str) -> str:
    """Return the price of an item (dummy tool, never called by the tests)."""
    return "0"


def with_dummy_tool(agent):
    """Give ``agent`` one tool so its stream/astream go through Step 1
    (an agent without tools skips Step 1 and answers directly)."""
    agent.tools_manager.register_function_tool(lookup_price)
    return agent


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


# ---------------------------------------------------------------------------
# A chat model that streams AgentResponse tool calls, as OpenAI-style
# providers do, so Agent.stream / Agent.astream run their real code path.
# ---------------------------------------------------------------------------
import json
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class StructuredStreamModel(BaseChatModel):
    """Streams ``responses[i]`` (AgentResponse fields) as tool-call argument
    pieces of ``piece_size`` characters.

    With ``gate`` set, the async stream waits on it before sending the piece
    that starts at or after ``pause_at`` characters: the LLM is "still
    generating". ``fail_at`` raises at that offset instead.
    """

    responses: List[dict]
    piece_size: int = 6
    ensure_ascii: bool = False
    gate: Any = None
    pause_at: Optional[int] = None
    fail_at: Optional[int] = None
    calls: int = 0
    sent: int = 0
    finished: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "structured-stream-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def args_text(self, index: Optional[int] = None) -> str:
        if index is None:
            index = min(self.calls, len(self.responses) - 1)
        return json.dumps(self.responses[index], ensure_ascii=self.ensure_ascii)

    def _chunks(self):
        args = self.args_text()
        self.calls += 1
        self.sent = 0
        self.finished = False
        for i in range(0, len(args), self.piece_size):
            yield i, ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        tool_call_chunk(
                            name="AgentResponse" if i == 0 else None,
                            args=args[i : i + self.piece_size],
                            id="call-1" if i == 0 else None,
                            index=0,
                        )
                    ],
                )
            )

    def _check_fail(self, offset):
        if self.fail_at is not None and offset >= self.fail_at:
            raise RuntimeError("connection lost mid-stream")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for offset, chunk in self._chunks():
            if (
                self.gate is not None
                and self.pause_at is not None
                and offset >= self.pause_at
            ):
                await self.gate.wait()
            self._check_fail(offset)
            yield chunk
            self.sent = offset + self.piece_size
        self.finished = True

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for offset, chunk in self._chunks():
            self._check_fail(offset)
            yield chunk
            self.sent = offset + self.piece_size
        self.finished = True

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "AgentResponse", "args": self.responses[index], "id": "call-1"}
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
