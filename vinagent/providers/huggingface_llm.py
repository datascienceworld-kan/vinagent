"""Run a Hugging Face chat model locally as a LangChain chat model.

``HuggingFaceChatModel`` loads a model with ``transformers`` and exposes it
through LangChain's ``BaseChatModel``, so a vinagent ``Agent`` uses it like
any hosted LLM:

* tokens are streamed from a background ``generate`` thread, which stops
  when the consumer stops reading (e.g. a voice barge-in);
* ``with_structured_output`` (used by the Agent's tool-decision step) asks
  the model for JSON matching the schema and streams that JSON as tool-call
  arguments, so a direct answer can be spoken sentence by sentence while the
  model is still writing it;
* ``bind_tools`` renders tools with the model's chat template and parses
  Qwen-style ``<tool_call>`` blocks (JSON or ``<function=...>`` XML).

Tested with ``Qwen/Qwen3.5-0.8B``; Qwen3.5 needs a recent transformers
(``pip install -U "transformers @ git+https://github.com/huggingface/transformers"``).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from langchain_core.language_models.chat_models import (
    BaseChatModel,
    generate_from_stream,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, PrivateAttr

from vinagent.providers.device_lock import MPS_LOCK, guard

logger = logging.getLogger(__name__)

_FORCED_CHOICES = ("any", "required")


def resolve_device(device: Optional[str] = None) -> str:
    """ "cuda" if available, else "mps" on Apple silicon, else "cpu"."""
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device: str) -> str:
    """bfloat16 on CUDA GPUs that support it natively (Ampere or newer), float16
    on MPS, float32 otherwise (CPU, and older GPUs such as the Colab T4, where
    bfloat16 is emulated and float16 can overflow)."""
    kind = device.split(":")[0]
    if kind == "cuda":
        import torch

        index = torch.device(device).index or 0
        major, _ = torch.cuda.get_device_capability(index)
        return "bfloat16" if major >= 8 else "float32"
    return {"mps": "float16"}.get(kind, "float32")


# ---------------------------------------------------------------------------
# Stream filters
# ---------------------------------------------------------------------------
class ThinkFilter:
    """Removes ``<think>...</think>`` blocks from streamed text, even when a
    tag is split across chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buffer += text
        out = []
        while self._buffer:
            tag = self.CLOSE if self._inside else self.OPEN
            index = self._buffer.find(tag)
            if index >= 0:
                if not self._inside:
                    out.append(self._buffer[:index])
                self._buffer = self._buffer[index + len(tag) :]
                self._inside = not self._inside
                continue
            # keep a possible partial tag at the end for the next chunk
            keep = 0
            for size in range(min(len(tag) - 1, len(self._buffer)), 0, -1):
                if tag.startswith(self._buffer[-size:]):
                    keep = size
                    break
            if not self._inside:
                out.append(self._buffer[: len(self._buffer) - keep])
            self._buffer = self._buffer[len(self._buffer) - keep :]
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self._buffer = ("" if self._inside else self._buffer), ""
        return rest


class JsonObjectExtractor:
    """Passes through the first top-level JSON object of streamed text.

    Text before the opening brace (e.g. a ```json fence or a preamble) is
    dropped, and everything after the matching closing brace is ignored.
    """

    def __init__(self) -> None:
        self.started = False
        self.done = False
        self._depth = 0
        self._in_string = False
        self._escaped = False

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            if self.done:
                break
            if not self.started:
                if ch != "{":
                    continue
                self.started = True
            out.append(ch)
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            elif ch == '"':
                self._in_string = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0:
                    self.done = True
        return "".join(out)


# ---------------------------------------------------------------------------
# Tool-call parsing
# ---------------------------------------------------------------------------
_TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_XML_PARAMETER = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|$)", re.DOTALL
)


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Split model output into plain content and tool calls.

    Understands ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``
    and the XML form ``<tool_call><function=name><parameter=p>v</parameter>
    </function></tool_call>`` used by recent Qwen models.
    """
    calls: List[Dict[str, Any]] = []
    for block in _TOOL_CALL_BLOCK.findall(text):
        function = _XML_FUNCTION.search(block)
        if function:
            args = {
                name: _parse_value(value)
                for name, value in _XML_PARAMETER.findall(function.group(2))
            }
            calls.append({"name": function.group(1), "args": args})
            continue
        data = _parse_value(block)
        if isinstance(data, dict) and data.get("name"):
            args = data.get("arguments", data.get("parameters", {}))
            if isinstance(args, str):
                args = _parse_value(args)
            calls.append(
                {"name": data["name"], "args": args if isinstance(args, dict) else {}}
            )
    content = _TOOL_CALL_BLOCK.sub("", text).strip() if calls else text
    return content, calls


# ---------------------------------------------------------------------------
# Chat model
# ---------------------------------------------------------------------------
class _StopOnEvent:
    """transformers StoppingCriteria that stops when an Event is set."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        return torch.full(
            (input_ids.shape[0],),
            self.event.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )


class _YieldDevice:
    """StoppingCriteria run once per generated token: hands the MPS lock to
    any thread waiting for it (e.g. TTS), then takes it back. Never stops."""

    def __init__(self, lock: Any):
        self.lock = lock

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        done = torch.zeros(
            (input_ids.shape[0],), dtype=torch.bool, device=input_ids.device
        )
        self.lock.yield_if_waiting()
        return done


class HuggingFaceChatModel(BaseChatModel):
    """A local transformers chat model usable as a vinagent Agent LLM.

    Args:
        model_id: Hugging Face repo id or local path.
        device: "auto" (cuda, then mps, then cpu), or an explicit device.
        torch_dtype: "auto" picks bfloat16 on CUDA, float16 on MPS and
            float32 on CPU.
        max_new_tokens, temperature, top_p, top_k, repetition_penalty:
            Generation settings (temperature 0 means greedy decoding).
        enable_thinking: Passed to the chat template; thinking blocks are
            always removed from the returned text.
        json_instruction: System instruction used for structured output;
            ``{schema}`` is replaced by the JSON schema.
    """

    model_id: str = "Qwen/Qwen3.5-0.8B"
    device: str = "auto"
    torch_dtype: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.05
    enable_thinking: bool = False
    trust_remote_code: bool = False
    json_instruction: str = (
        "Reply with only one JSON object that follows this JSON schema, with "
        "no other text and no code fences:\n{schema}"
    )
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _model: Any = PrivateAttr(default=None)
    _processor: Any = PrivateAttr(default=None)
    _load_lock: Any = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "huggingface-local-chat"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_id": self.model_id, "temperature": self.temperature}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> Tuple[Any, Any]:
        """Load (once) and return ``(model, processor)``."""
        with self._load_lock:
            if self._model is None:
                self._model, self._processor = self._load_model()
        return self._model, self._processor

    def _load_model(self) -> Tuple[Any, Any]:
        import torch
        import transformers

        device = resolve_device(self.device)
        dtype_name = (
            default_dtype(device) if self.torch_dtype == "auto" else self.torch_dtype
        )
        kwargs = dict(
            torch_dtype=getattr(torch, dtype_name),
            trust_remote_code=self.trust_remote_code,
            **self.model_kwargs,
        )
        try:
            processor = transformers.AutoProcessor.from_pretrained(
                self.model_id, trust_remote_code=self.trust_remote_code
            )
        except Exception:
            processor = transformers.AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=self.trust_remote_code
            )
        errors = []
        for class_name in (
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForCausalLM",
        ):
            auto_class = getattr(transformers, class_name, None)
            if auto_class is None:
                continue
            try:
                model = auto_class.from_pretrained(self.model_id, **kwargs)
                break
            except (ValueError, KeyError) as e:
                errors.append(f"{class_name}: {e}")
        else:
            raise ImportError(
                f"transformers {transformers.__version__} cannot load {self.model_id}. "
                "Recent models such as Qwen3.5 need the latest transformers: "
                'pip install -U "transformers @ git+https://github.com/huggingface/transformers". '
                + " | ".join(errors)
            )
        model.to(device)
        model.eval()
        return model, processor

    # ------------------------------------------------------------------
    # LangChain API
    # ------------------------------------------------------------------
    def bind_tools(self, tools: Sequence[Any], tool_choice: Any = None, **kwargs):
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        kwargs.pop("ls_structured_output_format", None)
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return generate_from_stream(
            self._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    def _stream(
        self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        tools = kwargs.get("tools") or []
        forced = self._forced_tool(tools, kwargs.get("tool_choice"))
        chat = self.to_chat(messages)
        if forced is not None:
            yield from self._stream_json_tool(chat, forced, stop, run_manager)
        elif tools:
            yield from self._stream_with_tools(chat, tools, stop, run_manager)
        else:
            yield from self._stream_text(chat, None, stop, run_manager)

    # ------------------------------------------------------------------
    # Streaming modes
    # ------------------------------------------------------------------
    def _stream_text(
        self, chat, tools, stop, run_manager
    ) -> Iterator[ChatGenerationChunk]:
        think = ThinkFilter()
        for piece in self.generate_text(chat, tools=tools, stop=stop):
            text = think.feed(piece)
            if text:
                yield self._text_chunk(text, run_manager)
        rest = think.flush()
        if rest:
            yield self._text_chunk(rest, run_manager)

    def _stream_with_tools(self, chat, tools, stop, run_manager):
        """Stream text, but collect a tool-call reply and emit it parsed."""
        think = ThinkFilter()
        pending = ""
        decided: Optional[str] = None  # "text" or "tool"
        for piece in self.generate_text(chat, tools=tools, stop=stop):
            text = think.feed(piece)
            if decided == "text":
                if text:
                    yield self._text_chunk(text, run_manager)
                continue
            pending += text
            head = pending.lstrip()
            if not head:
                continue
            if head.startswith("<tool_call>") or head.startswith("<function="):
                decided = "tool"
            elif "<tool_call>".startswith(head) or "<function=".startswith(head):
                continue  # could still become a tool call
            else:
                decided = "text"
                yield self._text_chunk(pending, run_manager)
                pending = ""
        pending += think.flush()
        if decided == "text":
            if pending:
                yield self._text_chunk(pending, run_manager)
            return
        if not pending.strip():
            return
        wrapped = (
            pending if "<tool_call>" in pending else f"<tool_call>{pending}</tool_call>"
        )
        content, calls = parse_tool_calls(wrapped)
        if not calls:
            yield self._text_chunk(pending, run_manager)
            return
        chunks = [
            tool_call_chunk(
                name=call["name"],
                args=json.dumps(call["args"], ensure_ascii=False),
                id=f"call_{uuid.uuid4().hex[:12]}",
                index=i,
            )
            for i, call in enumerate(calls)
        ]
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=content, tool_call_chunks=chunks)
        )

    def _stream_json_tool(self, chat, tool, stop, run_manager):
        """Structured output: stream the JSON reply as tool-call arguments."""
        function = tool["function"]
        schema = json.dumps(function.get("parameters", {}), ensure_ascii=False)
        instruction = self.json_instruction.format(schema=schema)
        chat = self._with_system(chat, instruction)
        extractor = JsonObjectExtractor()
        think = ThinkFilter()
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        first = True
        for piece in self.generate_text(chat, tools=None, stop=stop):
            args = extractor.feed(think.feed(piece))
            if args:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            tool_call_chunk(
                                name=function["name"] if first else None,
                                args=args,
                                id=call_id if first else None,
                                index=0,
                            )
                        ],
                    )
                )
                if run_manager:
                    run_manager.on_llm_new_token(args)
                first = False
            if extractor.done:
                break  # closing brace reached: stop generating
        if first:
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate_text(
        self,
        chat: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stop: Optional[List[str]] = None,
    ) -> Iterator[str]:
        """Stream decoded text for a chat. Closing the iterator early stops
        generation. Override this to plug in another inference backend."""
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        model, processor = self.load()
        tokenizer = getattr(processor, "tokenizer", processor)
        template_kwargs = {"enable_thinking": self.enable_thinking}
        if tools:
            template_kwargs["tools"] = tools
        inputs = processor.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )
        device_guard = guard(str(model.device))
        with device_guard:
            inputs = inputs.to(model.device)

        stop_event = threading.Event()
        criteria = [_StopOnEvent(stop_event)]
        if device_guard is MPS_LOCK:
            criteria.append(_YieldDevice(MPS_LOCK))
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=None
        )
        generation = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=self.repetition_penalty,
            stopping_criteria=StoppingCriteriaList(criteria),
        )
        if self.temperature > 0:
            generation.update(
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
            )
        else:
            generation["do_sample"] = False
        if stop:
            generation.update(stop_strings=list(stop), tokenizer=tokenizer)

        errors: List[BaseException] = []

        def run() -> None:
            try:
                with device_guard:
                    model.generate(**generation)
            except BaseException as e:  # surfaced in the consumer thread
                errors.append(e)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            for text in streamer:
                if text:
                    yield text
        finally:
            stop_event.set()
            thread.join()
        if errors:
            raise errors[0]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def to_chat(messages: Sequence[BaseMessage]) -> List[Dict[str, Any]]:
        """LangChain messages to chat-template dicts."""
        chat = []
        for message in messages:
            content = message.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            if isinstance(message, SystemMessage):
                chat.append({"role": "system", "content": content})
            elif isinstance(message, HumanMessage):
                chat.append({"role": "user", "content": content})
            elif isinstance(message, ToolMessage):
                chat.append({"role": "tool", "content": str(content)})
            elif isinstance(message, AIMessage):
                entry: Dict[str, Any] = {"role": "assistant", "content": content}
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["args"]},
                        }
                        for c in message.tool_calls
                    ]
                chat.append(entry)
            else:
                chat.append({"role": "user", "content": str(content)})
        # Chat templates (Qwen, Gemma, ...) reject a system message anywhere
        # but first: merge every system message into one at the front.
        systems = [m["content"] for m in chat if m["role"] == "system"]
        if len(systems) > 1 or (systems and chat[0]["role"] != "system"):
            rest = [m for m in chat if m["role"] != "system"]
            chat = [{"role": "system", "content": "\n\n".join(systems)}] + rest
        return chat

    @staticmethod
    def _with_system(
        chat: List[Dict[str, Any]], instruction: str
    ) -> List[Dict[str, Any]]:
        chat = [dict(m) for m in chat]
        if chat and chat[0]["role"] == "system":
            chat[0]["content"] = f"{chat[0]['content']}\n\n{instruction}"
        else:
            chat.insert(0, {"role": "system", "content": instruction})
        return chat

    @staticmethod
    def _forced_tool(
        tools: List[Dict[str, Any]], tool_choice: Any
    ) -> Optional[Dict[str, Any]]:
        if not tools or tool_choice in (None, "auto", "none", False):
            return None
        if isinstance(tool_choice, dict):
            name = tool_choice.get("function", {}).get("name") or tool_choice.get(
                "name"
            )
        elif tool_choice in _FORCED_CHOICES or tool_choice is True:
            if len(tools) != 1:
                return None
            return tools[0]
        else:
            name = str(tool_choice)
        return next((t for t in tools if t["function"]["name"] == name), None)

    @staticmethod
    def _text_chunk(text: str, run_manager) -> ChatGenerationChunk:
        if run_manager:
            run_manager.on_llm_new_token(text)
        return ChatGenerationChunk(message=AIMessageChunk(content=text))
