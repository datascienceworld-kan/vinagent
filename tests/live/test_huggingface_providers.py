"""Hugging Face providers with the heavy models replaced by fakes."""

import asyncio
import json
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from vinagent.agent.agent import Agent
from vinagent.executor.base import AgentResponse
from vinagent.modalities.audio import PCM16_MONO_16K, AudioFormat, wav_to_pcm
from vinagent.providers import ElianaSTT, F5TTSVietnamese, HuggingFaceChatModel
from vinagent.providers.huggingface_llm import (
    JsonObjectExtractor,
    ThinkFilter,
    parse_tool_calls,
    resolve_device,
)

from audio_fakes import tone
from fakes import with_dummy_tool

ANSWER = "Xin chào bạn! Hôm nay trời đẹp. Bạn cần gì?"


# ---------------------------------------------------------------------------
# A HuggingFaceChatModel whose "model" emits scripted text pieces
# ---------------------------------------------------------------------------
class ScriptedChatModel(HuggingFaceChatModel):
    script: list = []
    calls: list = []
    gate: object = None  # threading.Event: pause after the first `pause_after` pieces
    pause_after: int = 0
    produced: int = 0
    closed_early: bool = False

    def generate_text(self, chat, tools=None, stop=None):
        self.calls.append({"chat": chat, "tools": tools})
        self.produced = 0
        finished = False
        try:
            for i, piece in enumerate(self.script):
                if self.gate is not None and i == self.pause_after:
                    self.gate.wait(5)
                self.produced = i + 1
                yield piece
            finished = True
        finally:
            if not finished:
                self.closed_early = True


def pieces(text, size=4):
    return [text[i : i + size] for i in range(0, len(text), size)]


def scripted(text, size=4, **kwargs):
    return ScriptedChatModel(script=pieces(text, size), calls=[], **kwargs)


# ---------------------------------------------------------------------------
# Stream filters and parsers
# ---------------------------------------------------------------------------
def test_think_filter_across_chunk_boundaries():
    f = ThinkFilter()
    out = "".join(
        f.feed(p) for p in ["Hel", "lo <thi", "nk>secret</th", "ink> world", "<"]
    )
    assert out + f.flush() == "Hello  world<"
    g = ThinkFilter()
    assert g.feed("<think>never closed") + g.flush() == ""


def test_json_object_extractor():
    e = JsonObjectExtractor()
    text = 'Sure! ```json\n{"a": "x } y", "b": {"c": "\\"q\\""}}\n``` trailing'
    out = "".join(e.feed(p) for p in pieces(text, 3))
    assert json.loads(out) == {"a": "x } y", "b": {"c": '"q"'}}
    assert e.done


def test_parse_tool_calls_json_and_xml():
    content, calls = parse_tool_calls(
        'Let me check.\n<tool_call>\n{"name": "weather", "arguments": {"city": "Hà Nội"}}\n</tool_call>'
    )
    assert content == "Let me check."
    assert calls == [{"name": "weather", "args": {"city": "Hà Nội"}}]

    xml = (
        "<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n"
        "<parameter=b>\n3.5\n</parameter>\n<parameter=note>\nhi there\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert parse_tool_calls(xml)[1] == [
        {"name": "add", "args": {"a": 2, "b": 3.5, "note": "hi there"}}
    ]
    assert parse_tool_calls("no tools here") == ("no tools here", [])


def test_resolve_device():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cuda", "mps", "cpu")


# ---------------------------------------------------------------------------
# HuggingFaceChatModel through LangChain
# ---------------------------------------------------------------------------
def test_invoke_and_stream_text_without_think_blocks():
    llm = scripted("<think>plan</think>" + ANSWER)
    assert llm.invoke("chào").content == ANSWER
    chunks = [c.content for c in llm.stream("chào")]
    assert "".join(chunks) == ANSWER and len(chunks) > 1


def test_message_conversion_to_chat_template():
    chat = HuggingFaceChatModel.to_chat(
        [
            SystemMessage("sys"),
            HumanMessage("hi"),
            AIMessage("", tool_calls=[{"name": "f", "args": {"x": 1}, "id": "1"}]),
            ToolMessage("42", tool_call_id="1"),
        ]
    )
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "tool"]
    assert chat[2]["tool_calls"][0]["function"] == {"name": "f", "arguments": {"x": 1}}


def test_structured_output_streams_json_and_strips_fences():
    reply = '```json\n{"requires_tool": false, "answer": "' + ANSWER + '"}\n```\nDone!'
    llm = scripted(reply, size=5)
    structured = llm.with_structured_output(AgentResponse, method="function_calling")

    partials = list(structured.stream([HumanMessage("chào")]))
    assert partials[-1] == AgentResponse(requires_tool=False, answer=ANSWER)
    assert len(partials) > 3  # the answer grew while streaming
    system = llm.calls[-1]["chat"][0]
    assert system["role"] == "system" and '"requires_tool"' in system["content"]
    assert llm.calls[-1]["tools"] is None  # schema goes in the instruction
    assert llm.closed_early  # generation stopped at the closing brace


def test_bind_tools_parses_tool_calls_and_streams_plain_text():
    @tool
    def weather(city: str) -> str:
        """Current weather of a city."""
        return "sunny"

    call = (
        '<tool_call>\n{"name": "weather", "arguments": {"city": "Huế"}}\n</tool_call>'
    )
    llm = scripted(call)
    message = llm.bind_tools([weather]).invoke("thời tiết Huế?")
    assert message.tool_calls[0]["name"] == "weather"
    assert message.tool_calls[0]["args"] == {"city": "Huế"}
    assert llm.calls[-1]["tools"][0]["function"]["name"] == "weather"

    text_llm = scripted("Trời nắng. Rất đẹp.")
    chunks = list(text_llm.bind_tools([weather]).stream("hi"))
    assert "".join(c.content for c in chunks) == "Trời nắng. Rất đẹp."
    assert not any(c.tool_call_chunks for c in chunks)


def test_closing_the_stream_stops_generation():
    llm = scripted(ANSWER * 5, size=2)
    stream = llm.stream("hi")
    next(stream)
    stream.close()
    assert llm.closed_early and llm.produced < len(llm.script)


# ---------------------------------------------------------------------------
# With a vinagent Agent: sentence streaming from a local model
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_agent_streams_first_sentence_while_local_model_generates(tmp_path):
    reply = json.dumps({"requires_tool": False, "answer": ANSWER}, ensure_ascii=False)
    gate = threading.Event()
    split = reply.index("bạn! ") + len("bạn! ")
    llm = ScriptedChatModel(
        script=pieces(reply[:split], 4) + pieces(reply[split:], 4),
        calls=[],
        gate=gate,
        pause_after=len(pieces(reply[:split], 4)),
    )
    agent = with_dummy_tool(
        Agent(name="local", llm=llm, description="Trợ lý", agent_folder=str(tmp_path))
    )

    stream = agent.astream("chào")
    first = await asyncio.wait_for(stream.__anext__(), 5)
    assert first.content == "Xin chào bạn! "
    assert llm.produced < len(llm.script)  # the model is still generating
    gate.set()
    rest = [c.content async for c in stream if hasattr(c, "content")]
    assert first.content + "".join(rest) == ANSWER


# ---------------------------------------------------------------------------
# ElianaSTT
# ---------------------------------------------------------------------------
class FakeEliana:
    def __init__(self):
        self.seen = []

    def transcribe(self, path):
        with open(path, "rb") as f:
            self.seen.append(wav_to_pcm(f.read()))
        return "  xin chào các bạn  "


@pytest.mark.asyncio
async def test_eliana_stt_transcribes_pcm_via_temporary_wav():
    fake = FakeEliana()
    stt = ElianaSTT(model=fake)
    pcm = tone(300)
    transcript = await stt.transcribe(pcm, PCM16_MONO_16K)
    assert transcript.text == "xin chào các bạn" and transcript.language == "vi"
    assert fake.seen == [(pcm, PCM16_MONO_16K)]


@pytest.mark.asyncio
async def test_eliana_stt_rejects_audio_over_28_seconds():
    stt = ElianaSTT(model=FakeEliana())
    with pytest.raises(ValueError, match="28"):
        await stt.transcribe(bytes(PCM16_MONO_16K.frame_bytes(29_000)), PCM16_MONO_16K)


def test_eliana_stt_missing_package_message(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "eliana_asr":
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="pip install eliana-asr"):
        ElianaSTT().load()


# ---------------------------------------------------------------------------
# F5TTSVietnamese
# ---------------------------------------------------------------------------
class FakeF5:
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self.calls = []

    def infer(self, **kwargs):
        np = pytest.importorskip("numpy")
        self.calls.append(kwargs)
        n = self.sample_rate // 4  # 250 ms
        wave = 0.5 * np.sin(np.linspace(0, 200 * np.pi, n)).astype(np.float32)
        wave[0] = 2.0  # out of range: must be clipped
        return wave, self.sample_rate, None


@pytest.mark.asyncio
async def test_f5_tts_synthesizes_lowercase_text_in_chunks():
    pytest.importorskip("numpy")
    engine = FakeF5()
    tts = F5TTSVietnamese("ref.wav", "câu mẫu", engine=engine, speed=0.9, nfe_step=16)

    chunks = [c async for c in tts.synthesize("  Xin Chào   Việt Nam!  ")]

    call = engine.calls[0]
    assert call["gen_text"] == "xin chào việt nam!"
    assert (call["ref_file"], call["ref_text"]) == ("ref.wav", "câu mẫu")
    assert (call["speed"], call["nfe_step"]) == (0.9, 16)
    assert len(chunks) == 3  # 250 ms in 100 ms chunks
    assert all(len(c) % 2 == 0 for c in chunks)
    pcm = b"".join(chunks)
    assert len(pcm) == 24000 // 4 * 2
    assert pcm[:2] == (32767).to_bytes(2, "little", signed=True)  # clipped
    assert [c async for c in tts.synthesize("   ")] == []


def test_f5_tts_resamples_other_rates():
    pytest.importorskip("numpy")
    tts = F5TTSVietnamese("ref.wav", "x", engine=FakeF5(sample_rate=16000))
    assert len(tts.synthesize_sync("abc")) == 24000 // 4 * 2


def test_f5_tts_download_copies_config_as_vocab(tmp_path, monkeypatch):
    repo = tmp_path / "hub"
    repo.mkdir()
    (repo / "model_last.pt").write_bytes(b"weights")
    (repo / "config.json").write_text("a\nb\nc\n")
    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        return str(repo / filename)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    tts = F5TTSVietnamese("ref.wav", "x", cache_dir=tmp_path / "cache")
    ckpt, vocab = tts.download()

    assert calls == [
        ("hynt/F5-TTS-Vietnamese-ViVoice", "model_last.pt"),
        ("hynt/F5-TTS-Vietnamese-ViVoice", "config.json"),
    ]
    assert ckpt.endswith("model_last.pt")
    assert vocab.endswith("vocab.txt") and open(vocab).read() == "a\nb\nc\n"
