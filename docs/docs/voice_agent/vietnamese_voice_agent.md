# Local Vietnamese Voice Agent with Hugging Face Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datascienceworld-kan/vinagent/blob/main/cookbook/huggingface_vietnamese_voice_agent.ipynb)

!!! version-added "Available since v0.1.0"
    `VoiceAgent`, `AudioPipeline`, `LiveChatRoom` and the Hugging Face providers used below (`HuggingFaceChatModel`, `ElianaSTT`, `F5TTSVietnamese`) ship with `vinagent>=0.1.0`:

    ```bash
    pip install "vinagent>=0.1.0"
    ```

This guide runs a **fully local Vietnamese voice agent** on vinagent, using three models from Hugging Face:

| Role | Model | vinagent provider | License |
|---|---|---|---|
| LLM | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `HuggingFaceChatModel` | Apache-2.0 |
| STT (speech recognition) | [nhathoangdev/Eliana-ASR-1.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-1.0-vi) | `ElianaSTT` | CC BY-NC-SA 4.0 |
| TTS (speech synthesis) | [hynt/F5-TTS-Vietnamese-ViVoice](https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice) | `F5TTSVietnamese` | CC BY-NC-SA 4.0 |

Processing flow:

```
microphone (PCM 16 kHz) → VAD + end-of-turn detection → ElianaSTT → Agent (Qwen3.5) → sentence by sentence → F5-TTS → speaker
```

The agent answers **sentence by sentence, as soon as the LLM finishes each sentence**, so F5-TTS starts speaking the first sentence while Qwen is still generating the rest.

All code and artifacts live in the [`voice_agent/`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/) folder. The [notebook](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/huggingface_vietnamese_voice_agent.ipynb) does three things:

1. downloads the models and prepares a reference voice inside `voice_agent/`;
2. walks through the code in each file (read only, nothing to run);
3. calls the functions in [`voice_agent/main.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/main.py) to simulate **opening the microphone and getting a spoken reply**.

> **License note:** Eliana-ASR and F5-TTS-Vietnamese are for **non-commercial research use only**. F5-TTS clones a voice from a reference recording: only use **your own voice** or a voice you have permission to use. The model card forbids impersonating other people.

**Hardware:** about 5 GB of free disk for the models and 16 GB of RAM or more. A GPU (CUDA) or Apple Silicon (MPS) is much faster; CPU works but is slow.

## Layout of `voice_agent/`

```
cookbook/
├── huggingface_vietnamese_voice_agent.ipynb   ← this notebook
└── voice_agent/
    ├── config.py        model/artifact paths, default parameters
    ├── download.py      download models from Hugging Face into models/
    ├── models.py        load the LLM, STT and TTS from models/
    ├── agent.py         Agent + VoiceAgent (AudioPipeline)
    ├── audio_io.py      simulated microphone, real microphone, speaker
    ├── main.py          VoiceApp: open the mic, get a spoken reply
    ├── F5-TTS-Vietnamese/   F5-TTS fork (git clone, pip install -e)
    ├── models/              model weights (~5 GB, not committed)
    │   ├── qwen3.5-0.8b/
    │   ├── eliana-asr-1.0-vi/
    │   ├── f5-tts-vietnamese-vivoice/
    │   └── vocos-mel-24khz/
    └── artifacts/hf_voice_demo/
        ├── ref.wav          reference voice for F5-TTS
        └── tro_ly_giong_noi/    the Agent's memory and tools
```

`models/` and `F5-TTS-Vietnamese/` are listed in [`voice_agent/.gitignore`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/.gitignore).

## 0. Running on Google Colab

On Colab, the cell below clones the vinagent repo and moves into `vinagent/cookbook/`, the folder every later cell expects as its working directory. Choose a **GPU runtime** (*Runtime → Change runtime type → T4 GPU*). Locally it does nothing.

Colab has no microphone or speaker attached to the kernel: live playback is turned off (`PLAY = False`) and you listen to the replies with the audio player under each cell. The real-microphone section (6.4) only works locally.

After the installation cells in section 1 you must restart the runtime; **run this cell again after the restart**, then continue from section 2.

```python
import os
import sys

IN_COLAB = "google.colab" in sys.modules
PLAY = not IN_COLAB  # play replies on the speaker as they arrive (local only)

if IN_COLAB and not os.getcwd().endswith("vinagent/cookbook"):
    if not os.path.isdir("/content/vinagent"):
        !git clone --depth 1 https://github.com/datascienceworld-kan/vinagent.git /content/vinagent
    %cd /content/vinagent/cookbook
```

## 1. Installation

Use **a dedicated virtualenv** for this notebook, because:

* Qwen3.5 needs **the latest transformers** (installed from GitHub), which may not match the versions pinned in your current environment.
* Vietnamese F5-TTS uses **the fork** `nguyenthienhy/F5-TTS-Vietnamese`, not the `f5-tts` package on PyPI. The fork is cloned into `voice_agent/F5-TTS-Vietnamese`.

Run the cells below once, then **restart the kernel**. Every cell in this notebook runs with `cookbook/` as its working directory.

```python
# vinagent from source (this notebook lives in the repo's cookbook/ folder)
%pip install -e ..

# LLM: latest transformers for Qwen3.5
%pip install -U "transformers @ git+https://github.com/huggingface/transformers" accelerate huggingface_hub

# STT, WAV read/write, microphone and speaker
%pip install eliana-asr soundfile sounddevice
```

```python
# TTS: the Vietnamese F5-TTS fork, cloned into voice_agent/
![ -d voice_agent/F5-TTS-Vietnamese ] || git clone https://github.com/nguyenthienhy/F5-TTS-Vietnamese voice_agent/F5-TTS-Vietnamese
%pip install -e ./voice_agent/F5-TTS-Vietnamese

# recent torchaudio needs torchcodec (and ffmpeg) to read audio files
%pip install torchcodec
```

## 2. Check the environment

```python
import shutil
from pathlib import Path

import torch
import transformers

from vinagent.providers.huggingface_llm import resolve_device

print("transformers:", transformers.__version__)
print("torch:", torch.__version__)
print("device:", resolve_device("auto"))
print(f"free disk: {shutil.disk_usage(Path.cwd()).free / 1e9:.1f} GB")
```

Output:

```text
transformers: 5.20.2
torch: 2.14.1
device: mps
free disk: 9.0 GB
```

## 3. Download the models into `voice_agent/models/`

The models are declared in [`voice_agent/config.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/config.py): each one is a `ModelSpec` with its Hugging Face repo, its folder inside `models/` and the files to fetch (`allow_patterns`).

```python
MODELS = {
    "llm": ModelSpec("Qwen/Qwen3.5-0.8B", MODELS_DIR / "qwen3.5-0.8b", size="~1.8 GB"),
    "stt": ModelSpec(
        "nhathoangdev/Eliana-ASR-1.0-vi",
        MODELS_DIR / "eliana-asr-1.0-vi",
        allow_patterns=("config.json", "model.safetensors", "units.model"),
        size="~1.1 GB",
    ),
    "tts": ModelSpec(
        "hynt/F5-TTS-Vietnamese-ViVoice",
        MODELS_DIR / "f5-tts-vietnamese-vivoice",
        # the repo also has a 6000-hour checkpoint; fetch only the default one and its vocab
        allow_patterns=("model_last.pt", "config.json"),
        size="~1.4 GB",
    ),
    "vocoder": ModelSpec(
        "charactr/vocos-mel-24khz",
        MODELS_DIR / "vocos-mel-24khz",
        allow_patterns=("config.yaml", "pytorch_model.bin"),
        size="~50 MB",
    ),
}
```

[`voice_agent/download.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/download.py) uses `huggingface_hub.snapshot_download(..., local_dir=...)`. Unlike the default (the `~/.cache/huggingface` cache), `local_dir` writes **plain files** into `voice_agent/models/<name>/`, so the whole `voice_agent/` folder can be copied to another machine and run offline. Re-running only fetches what is missing.

```python
def download_model(name: str) -> Path:
    from huggingface_hub import snapshot_download

    spec = MODELS[name]
    spec.local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec.repo_id,
        local_dir=spec.local_dir,
        allow_patterns=list(spec.allow_patterns) if spec.allow_patterns else None,
    )
    return spec.local_dir
```

Two things to know about F5-TTS:

* the `hynt/F5-TTS-Vietnamese-ViVoice` repo **has no `vocab.txt`**: its `config.json` is actually the vocab. When loading, `F5TTSVietnamese` copies it to `vocab.txt` next to the checkpoint;
* F5-TTS also needs the `charactr/vocos-mel-24khz` vocoder. We download it into `models/` too, so nothing is fetched at run time.

You can also download from a terminal: `cd cookbook && python -m voice_agent.download` (or `python -m voice_agent.download llm stt`).

```python
from voice_agent.config import MODELS
from voice_agent.download import download_all, missing_models

for name, spec in MODELS.items():
    print(f"{name:<8} {spec.repo_id:<34} {spec.size:<8} -> {spec.local_dir.relative_to(Path.cwd())}")

print("\nMissing:", missing_models() or "none")
```

Output:

```text
llm      Qwen/Qwen3.5-0.8B                  ~1.8 GB  -> voice_agent/models/qwen3.5-0.8b
stt      nhathoangdev/Eliana-ASR-1.0-vi     ~1.1 GB  -> voice_agent/models/eliana-asr-1.0-vi
tts      hynt/F5-TTS-Vietnamese-ViVoice     ~1.4 GB  -> voice_agent/models/f5-tts-vietnamese-vivoice
vocoder  charactr/vocos-mel-24khz           ~50 MB   -> voice_agent/models/vocos-mel-24khz

Missing: none
```

```python
# The first run takes a few minutes (~5 GB); later runs only re-check
download_all()
```

Output:

```text
[llm] Qwen/Qwen3.5-0.8B (~1.8 GB) -> voice_agent/models/qwen3.5-0.8b
[stt] nhathoangdev/Eliana-ASR-1.0-vi (~1.1 GB) -> voice_agent/models/eliana-asr-1.0-vi
[tts] hynt/F5-TTS-Vietnamese-ViVoice (~1.4 GB) -> voice_agent/models/f5-tts-vietnamese-vivoice
[vocoder] charactr/vocos-mel-24khz (~50 MB) -> voice_agent/models/vocos-mel-24khz
{'llm': PosixPath('voice_agent/models/qwen3.5-0.8b'),
 'stt': PosixPath('voice_agent/models/eliana-asr-1.0-vi'),
 'tts': PosixPath('voice_agent/models/f5-tts-vietnamese-vivoice'),
 'vocoder': PosixPath('voice_agent/models/vocos-mel-24khz')}
```

```python
def folder_size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


for name, spec in MODELS.items():
    files = sorted(f.name for f in spec.local_dir.iterdir() if f.is_file())
    print(f"{name:<8} {folder_size(spec.local_dir):5.2f} GB  {files}")
```

Output:

```text
llm       1.77 GB  ['.gitattributes', 'LICENSE', 'README.md', 'chat_template.jinja', 'config.json', 'merges.txt', 'model.safetensors-00001-of-00001.safetensors', 'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'video_preprocessor_config.json', 'vocab.json']
stt       1.11 GB  ['config.json', 'model.safetensors', 'units.model']
tts       1.35 GB  ['config.json', 'model_last.pt']
vocoder   0.05 GB  ['config.yaml', 'pytorch_model.bin']
```

## 4. Prepare a reference voice for F5-TTS

F5-TTS needs **a 3–12 second reference recording** together with **the exact words spoken** in it. The agent's replies are spoken in this voice.

The reference voice is stored at `voice_agent/artifacts/hf_voice_demo/ref.wav` (`REF_WAV` in `config.py`). The repo ships a sample; to use your own, record yourself reading the Vietnamese sentence below in a quiet room and save it to that path, or set `RECORD = True` to record it right in the notebook.

```python
from voice_agent.config import REF_TEXT, REF_WAV

print("Sentence to read:", REF_TEXT)
print("Reference voice file:", REF_WAV.relative_to(Path.cwd()), "(found)" if REF_WAV.exists() else "(missing)")
```

Output:

```text
Sentence to read: cả hai bên hãy cố gắng hiểu cho nhau
Reference voice file: voice_agent/artifacts/hf_voice_demo/ref.wav (found)
```

```python
# (Optional) Record a 6-second reference voice with the microphone
RECORD = False  # set to True to record

if RECORD:
    import time

    import sounddevice as sd
    import soundfile as sf

    seconds, rate = 6, 24_000
    print("Start reading in 1 second:", REF_TEXT)
    time.sleep(1)
    audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32")
    sd.wait()
    REF_WAV.parent.mkdir(parents=True, exist_ok=True)
    sf.write(REF_WAV, audio, rate)
    print("Saved", REF_WAV)
```

## 5. The VoiceAgent code in `voice_agent/`

This section is **read only**: the snippets below are taken from the matching files (click a file name to open it). Section 6 runs them through `main.py`.

### [`voice_agent/config.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/config.py)

`VoiceAgentConfig` gathers every parameter: devices, LLM generation settings, the reference voice and the TTS `nfe_step`, the silence threshold of the audio pipeline, and the Agent's description and folder. To try another setup, just create a new `VoiceAgentConfig(...)`.

```python
@dataclass
class VoiceAgentConfig:
    """Parameters of the LLM, the TTS, the audio pipeline and the Agent."""

    device: str = "auto"  # TTS device. "auto": cuda, then mps, then cpu
    # LLM
    # "auto": cuda if available, otherwise cpu. On a Mac the LLM runs on CPU so
    # the TTS has the GPU (MPS) to itself and they never wait on each other.
    # Use "mps" to share the GPU.
    llm_device: str = "auto"
    max_new_tokens: int = 256
    temperature: float = 0.7
    # TTS
    ref_wav: Path = REF_WAV
    ref_text: str = REF_TEXT
    nfe_step: int = 16  # 32: slightly better quality, almost twice as slow
    # Audio pipeline
    end_silence_ms: int = 600  # silence that ends a user turn
    max_utterance_ms: int = 28_000  # Eliana-ASR limit
    # Agent
    agent_name: str = "tro_ly_giong_noi"
    # The prompt stays in Vietnamese: the agent speaks Vietnamese.
    description: str = (
        "Bạn là trợ lý giọng nói tiếng Việt thân thiện. "
        "Trả lời ngắn gọn bằng hai đến ba câu, không dùng markdown."
    )
    agent_folder: Path = ARTIFACTS_DIR
```

The description tells the agent: *"You are a friendly Vietnamese voice assistant. Answer briefly in two to three sentences, without markdown."*

### [`voice_agent/models.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/models.py)

Builds the three vinagent providers, pointing at local folders instead of Hub repo ids. `local_model()` raises a clear error when a model has not been downloaded.

* `HuggingFaceChatModel` (LLM): streams tokens from a background `generate` thread, and stopping the stream also stops generation (needed when the user barges in); supports `with_structured_output`, which the Agent uses to decide whether to call a tool; Qwen3.5's *thinking* mode is off by default.
* `ElianaSTT`: transcribes **one whole utterance** (up to 28 seconds) and returns lowercase text without punctuation.
* `F5TTSVietnamese`: synthesizes each sentence in full, then splits it into 100 ms chunks. `repo_id` accepts a local folder; `vocoder_local_path` points to the downloaded Vocos.

```python
def local_model(name: str) -> Path:
    spec = MODELS[name]
    if not is_downloaded(spec):
        raise FileNotFoundError(
            f"Model {spec.repo_id} not found in {spec.local_dir}. "
            f"Run: python -m voice_agent.download {name}"
        )
    return spec.local_dir


def llm_device(cfg: VoiceAgentConfig) -> str:
    """"auto": cuda if available, otherwise cpu, leaving MPS to the TTS."""
    if cfg.llm_device != "auto":
        return cfg.llm_device
    return "cuda" if resolve_device("auto") == "cuda" else "cpu"


def build_llm(cfg: VoiceAgentConfig) -> HuggingFaceChatModel:
    """Qwen3.5-0.8B: a LangChain chat model that streams token by token."""
    return HuggingFaceChatModel(
        model_id=str(local_model("llm")),
        device=llm_device(cfg),
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
    )


def build_stt(cfg: VoiceAgentConfig) -> ElianaSTT:
    """Eliana-ASR: transcribes one whole utterance (up to 28 seconds)."""
    device = resolve_device(cfg.device)
    return ElianaSTT(
        model_id=str(local_model("stt")),
        device="cuda" if device == "cuda" else None,
    )


def build_tts(cfg: VoiceAgentConfig) -> F5TTSVietnamese:
    """Vietnamese F5-TTS: speaks the reply in the voice from ref.wav."""
    if not Path(cfg.ref_wav).exists():
        raise FileNotFoundError(
            f"Reference voice {cfg.ref_wav} not found: record 3-12 seconds reading {cfg.ref_text!r}"
        )
    tts_dir = local_model("tts")
    return F5TTSVietnamese(
        ref_audio=cfg.ref_wav,
        ref_text=cfg.ref_text,
        repo_id=str(tts_dir),  # a local folder instead of a repo id
        cache_dir=tts_dir,  # vocab.txt is created next to the checkpoint
        vocoder_local_path=local_model("vocoder"),
        device=resolve_device(cfg.device),
        nfe_step=cfg.nfe_step,
    )


def load_models(cfg: VoiceAgentConfig, verbose: bool = True):
    """Build and load all three models; return (llm, stt, tts)."""
    llm, stt, tts = build_llm(cfg), build_stt(cfg), build_tts(cfg)
    for name, model in (("LLM", llm), ("STT", stt), ("TTS", tts)):
        start = time.perf_counter()
        model.load()
        if verbose:
            print(f"Loaded {name} in {time.perf_counter() - start:.1f} s")
    return llm, stt, tts
```

### [`voice_agent/agent.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/agent.py)

Separates **the brain** from **the ears and mouth**: `Agent` is an ordinary vinagent agent (it works for text chat too), and `VoiceAgent` wraps it with an `AudioPipeline`. The pipeline handles VAD, end-of-turn detection (`end_silence_ms`), STT, and cuts the streaming reply into sentences for the TTS.

```python
from vinagent.adapters import VoiceAgent
from vinagent.agent.agent import Agent
from vinagent.modalities.audio import AudioPipeline

from voice_agent.config import VoiceAgentConfig


def build_agent(llm, cfg: VoiceAgentConfig) -> Agent:
    """A plain vinagent Agent: astream yields each sentence as soon as the LLM finishes it."""
    return Agent(
        name=cfg.agent_name,
        llm=llm,
        description=cfg.description,
        agent_folder=str(cfg.agent_folder),
    )


def build_voice_agent(
    agent: Agent, stt, tts, cfg: VoiceAgentConfig, participant_id: str = "voice"
) -> VoiceAgent:
    """Wrap the Agent in an AudioPipeline: VAD + end-of-turn detection + STT + TTS.

    The VoiceAgent listens to the microphone continuously; each finished user
    turn becomes a TRANSCRIPT sent to the Agent, and the reply is spoken
    sentence by sentence. If the user talks over it, the reply being spoken is
    cancelled (barge-in).
    """
    pipeline = AudioPipeline(
        stt=stt,
        tts=tts,
        end_silence_ms=cfg.end_silence_ms,
        max_utterance_ms=cfg.max_utterance_ms,
    )
    return VoiceAgent(agent, pipeline=pipeline, participant_id=participant_id)
```

### [`voice_agent/audio_io.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/audio_io.py)

The pipeline takes PCM16 mono 16 kHz in 20 ms frames. `simulated_microphone` plays existing audio **at real-time pace**, then adds silence so the pipeline knows the user has finished, so the pipeline cannot tell it apart from a real microphone. `live_microphone` is a real microphone through `sounddevice`. `Speaker` plays each audio chunk on a background thread as soon as it arrives, and `flush()`es when the user barges in.

```python
async def simulated_microphone(
    pcm: bytes,
    frame_ms: int = 20,
    trailing_silence_ms: int = 1200,
    realtime: bool = True,
) -> AsyncIterator[bytes]:
    """Play 16 kHz PCM like a microphone: 20 ms frames at real-time pace, then
    some silence so the pipeline knows the user has finished speaking."""
    frame = PCM16_MONO_16K.frame_bytes(frame_ms)
    audio = pcm + bytes(PCM16_MONO_16K.frame_bytes(trailing_silence_ms))
    for i in range(0, len(audio), frame):
        yield audio[i : i + frame]
        if realtime:
            await asyncio.sleep(frame_ms / 1000)


async def live_microphone(seconds: float, frame_ms: int = 20) -> AsyncIterator[bytes]:
    """A real microphone for ``seconds`` seconds (needs ``pip install sounddevice``).

    The sounddevice callback runs on its own thread; frames are handed to the
    event loop through an asyncio.Queue.
    """
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    frames: asyncio.Queue = asyncio.Queue()
    samples_per_frame = PCM16_MONO_16K.sample_rate * frame_ms // 1000

    def callback(data, _frames, _time, status):
        loop.call_soon_threadsafe(frames.put_nowait, bytes(data))

    total = int(seconds * 1000 / frame_ms)
    with sd.RawInputStream(
        samplerate=PCM16_MONO_16K.sample_rate,
        channels=1,
        dtype="int16",
        blocksize=samples_per_frame,
        callback=callback,
    ):
        for _ in range(total):
            yield await frames.get()


class Speaker:

    def play(self, chunk: bytes) -> None:
        if self._thread is not None:
            self._queue.put(chunk)

    def flush(self) -> None:
        """Drop audio not played yet (the user talked over the agent)."""
        while not self._queue.empty():
            self._queue.get_nowait()

    ...
```

### [`voice_agent/main.py`](https://github.com/datascienceworld-kan/vinagent/blob/main/cookbook/voice_agent/main.py)

`VoiceApp` loads the models **once** in `start()`, registers the `VoiceAgent` in a `LiveChatRoom` and opens a session. On each `converse(microphone)`, the microphone stream is sent into the room as an `AUDIO_INPUT` event; meanwhile a subscriber task (`session.subscribe()`) receives the resulting events in order:

`SPEECH_STARTED` → `TRANSCRIPT` (what the user said) → `TEXT_DELTA`… (each reply sentence) → `TEXT_DONE` → `AUDIO_DELTA`… (audio, played on the speaker right away) → `AUDIO_DONE`

Each exchange is collected into a `VoiceTurn` with its latencies. `ask_text`, `ask_wav` and `listen` only differ in their microphone source.

```python
class VoiceApp:

    async def start(self, verbose: bool = True) -> "VoiceApp":
        llm, stt, self.tts = await asyncio.to_thread(load_models, self.cfg, verbose)
        agent = build_agent(llm, self.cfg)
        self.voice = build_voice_agent(agent, stt, self.tts, self.cfg)
        self.room = LiveChatRoom(name="Voice agent")
        self.room.register(self.voice)
        self.session = await self.room.create_session(user=self.user)
        return self

    async def converse(
        self,
        microphone: AsyncIterator[bytes],
        play: bool = True,
        verbose: bool = True,
        speech_end: Optional[float] = None,
    ) -> List[VoiceTurn]:
        """Send a microphone stream into the room; return every exchange in it.

        Reply audio is played on the speaker as soon as each chunk arrives.
        """
        if self.session is None:
            raise RuntimeError("Call await app.start() first")
        speaker = Speaker(self.output_format, enabled=play).start()
        turns: Dict[str, VoiceTurn] = {}
        heard_at: Dict[str, float] = {}
        start = time.perf_counter()
        subscription = self.session.subscribe()

        def log(text: str) -> None:
            if verbose:
                print(f"[{time.perf_counter() - start:6.2f}s] {text}", flush=True)

        def since_transcript(turn: VoiceTurn, key: str, now: float) -> None:
            if turn.turn_id in heard_at and key not in turn.latency:
                turn.latency[key] = now - heard_at[turn.turn_id]

        async def record() -> None:
            async for event in subscription:
                now = time.perf_counter()
                if event.type == T.SPEECH_STARTED:
                    speaker.flush()  # barge-in: stop speaking
                    log("(speech detected)")
                    continue
                if event.turn_id is None:
                    if event.type == T.ERROR:
                        log(f"ERROR: {event.content}")
                    continue
                turn = turns.setdefault(
                    event.turn_id,
                    VoiceTurn(event.turn_id, output_format=self.output_format),
                )
                if event.type == T.TRANSCRIPT:
                    heard_at[turn.turn_id] = now
                    turn.transcript = event.content
                    if speech_end is not None:
                        turn.latency["speech_to_transcript"] = now - speech_end
                    log(f"User : {event.content}")
                elif event.type == T.TEXT_DELTA:
                    since_transcript(turn, "first_text", now)
                    log(f"Agent: {event.content}")
                elif event.type == T.TEXT_DONE:
                    since_transcript(turn, "text_done", now)
                    turn.reply = event.content
                elif event.type == T.AUDIO_DELTA:
                    if not turn.audio:
                        since_transcript(turn, "first_audio", now)
                        log("(audio playback started)")
                    turn.audio += event.content
                    speaker.play(event.content)
                elif event.type == T.TURN_CANCELLED:
                    turn.cancelled = True
                    log(f"(reply cancelled: {event.metadata.get('reason')})")
                elif event.type == T.ERROR:
                    log(f"ERROR: {event.content}")

        recorder = asyncio.create_task(record())
        try:
            await self.room.send(
                LiveEvent(
                    T.AUDIO_INPUT,
                    self.session.session_id,
                    self.user.participant_id,
                    content=microphone,
                )
            )
        finally:
            subscription.close()
            await recorder
            await asyncio.to_thread(speaker.stop)
        return [t for t in turns.values() if t.transcript is not None]

    async def ask_pcm(self, pcm: bytes, **kwargs) -> List[VoiceTurn]:
        """Play 16 kHz PCM into the pipeline as if the user were speaking into the mic."""
        speech_end = time.perf_counter() + PCM16_MONO_16K.duration_ms(len(pcm)) / 1000
        return await self.converse(
            simulated_microphone(pcm), speech_end=speech_end, **kwargs
        )

    async def ask_wav(self, path, **kwargs) -> List[VoiceTurn]:
        """A question recorded in a WAV file."""
        return await self.ask_pcm(load_wav_16k(path), **kwargs)

    async def ask_text(self, text: str, **kwargs) -> List[VoiceTurn]:
        """No microphone needed: F5-TTS reads the question, then it is played into the pipeline."""
        return await self.ask_pcm(await self.synthesize_16k(text), **kwargs)

    async def listen(self, seconds: float, **kwargs) -> List[VoiceTurn]:
        """A real microphone for ``seconds`` seconds; several questions in a row are fine."""
        print(f"Listening for {seconds:.0f} seconds, speak now...")
        return await self.converse(live_microphone(seconds), **kwargs)

    ...
```

## 6. Run it: open the microphone and get a spoken reply

### 6.1. Start the `VoiceApp`

Loads all three models (about a minute the first time), then creates the Agent, the VoiceAgent, the room and the session.

```python
from IPython.display import Audio, display

from voice_agent.config import VoiceAgentConfig
from voice_agent.main import VoiceApp

cfg = VoiceAgentConfig(
    temperature=0.7,  # 0.3 if the model often returns malformed JSON
    nfe_step=32,      # 16 for faster TTS
)
app = await VoiceApp(cfg).start()
```

Output:

```text
Loaded LLM in 10.2 s
Loaded STT in 10.5 s
Loaded TTS in 8.6 s
```

### 6.2. Ask by voice (simulated microphone)

No microphone needed: `ask_text` has F5-TTS read the question aloud, then plays that audio into the pipeline **in 20 ms frames at real-time pace**, as if the user were speaking. The reply is printed as it arrives and **played on the speaker as soon as the first audio chunk arrives** (`play=PLAY`, needs `sounddevice`).

The question below asks *"What is the capital city of Vietnam?"*.

```python
turns = await app.ask_text("Thủ đô của Việt Nam là thành phố nào?", play=PLAY)

for turn in turns:
    print()
    print(turn.report())
    display(Audio(turn.wav(), rate=turn.output_format.sample_rate))
```

Output:

```text
[  0.49s] (speech detected)
[  3.89s] User : thủ đô của việt nam là thành phố nào
2026-12-20 08:59:04,651 - INFO - [tro_ly_giong_noi] No authentication card provided, skipping authentication
2026-12-20 08:59:04,653 - INFO - [tro_ly_giong_noi] I am chatting with user
2026-12-20 08:59:04,654 - INFO - [tro_ly_giong_noi] No tools registered. Streaming direct answer.
[  7.21s] Agent: Thành phố thủ đô của Việt Nam là Hà Nội.
[ 26.32s] (audio playback started)

User said   : 'thủ đô của việt nam là thành phố nào'
Agent reply : 'Thành phố thủ đô của Việt Nam là Hà Nội.\n'
  speech end -> transcript         2.61 s
  transcript -> first sentence     3.32 s
  transcript -> first audio        22.43 s
  transcript -> LLM done           4.50 s
  reply audio duration             1.88 s
```

How to read the latencies:

* **speech end → transcript** includes the time needed to notice the user has finished (`end_silence_ms`, 600 ms by default) plus the STT time.
* If **"first audio"** is smaller than **"LLM done"**, the agent started speaking while the LLM was still generating text.

> If the reply appears all at once at the end instead of sentence by sentence, the model did not return JSON matching the schema and the Agent fell back to a plain LLM call. A 0.8B model sometimes ignores instructions; lowering `temperature` (for example to `0.3`) usually helps.

### 6.3. Multi-turn conversation

The session stays open, so the Agent remembers the previous turn: the next question can refer back to it. It asks *"What famous dishes does that city have?"*.

```python
turns = await app.ask_text("Thành phố đó có những món ăn nổi tiếng nào?", play=PLAY)

for turn in turns:
    print()
    print(turn.report())
    display(Audio(turn.wav(), rate=turn.output_format.sample_rate))
```

Output:

```text
[  0.53s] (speech detected)
[  3.61s] User : thành phố đó có những món ăn nổi tiếng nào
2026-12-20 08:59:48,322 - INFO - [tro_ly_giong_noi] No authentication card provided, skipping authentication
2026-12-20 08:59:48,322 - INFO - [tro_ly_giong_noi] I am chatting with user
2026-12-20 08:59:48,324 - INFO - [tro_ly_giong_noi] No tools registered. Streaming direct answer.
[  4.85s] Agent: Hà Nội nổi tiếng với nhiều món ăn ngon như gà rán, bún bò Huế, phở và bánh ngọt đặc trưng.
[ 23.47s] (audio playback started)

User said   : 'thành phố đó có những món ăn nổi tiếng nào'
Agent reply : 'Hà Nội nổi tiếng với nhiều món ăn ngon như gà rán, bún bò Huế, phở và bánh ngọt đặc trưng.\n'
  speech end -> transcript         1.63 s
  transcript -> first sentence     1.24 s
  transcript -> first audio        19.86 s
  transcript -> LLM done           1.44 s
  reply audio duration             4.11 s
```

### 6.4. Use your own voice

* **A recorded file:** `await app.ask_wav("question.wav")`; WAV files at any sample rate and channel count are converted to 16 kHz mono.
* **A real microphone (local only):** set `LIVE_MIC = True` and speak for 15 seconds. You can ask several questions in a row, and talk over the agent while it answers to interrupt it (barge-in). Use headphones so the agent does not hear its own voice through the speaker.

```python
LIVE_MIC = False  # set to True to use a real microphone

if LIVE_MIC:
    turns = await app.listen(15)
    for turn in turns:
        print()
        print(turn.report())
```

### 6.5. Run from a terminal

`main.py` also runs as a script (each run reloads the models):

```bash
cd cookbook
python -m voice_agent.main --text "Vì sao bầu trời có màu xanh?"
python -m voice_agent.main --wav question.wav --save reply.wav
python -m voice_agent.main --mic 15
```

### Clean up

```python
await app.close()
```

## 7. Tips and limitations

* **Speed:** on CPU, F5-TTS is the slowest step. Lowering `nfe_step` (32 → 16) makes synthesis almost twice as fast. CUDA or MPS is many times faster than CPU.
* **LLM quality:** Qwen3.5-0.8B is small and suits short answers. The agent description (`VoiceAgentConfig.description`) should ask for "short answers, no markdown" so replies read well aloud.
* **STT:** Eliana-ASR accepts up to 28 seconds per turn and returns lowercase text without punctuation. The model card mentions a newer Eliana-ASR-2.0-vi: change the `repo_id` of `"stt"` in `config.py` and download again.
* **TTS:** voice quality depends heavily on the reference: use a clean recording without noise, and `REF_TEXT` must match the spoken words exactly. For the 6000-hour checkpoint, add `model_last_6000h.pt` and `config_6000h.json` to `allow_patterns` and pass the matching `ckpt_filename` and `vocab_filename` in `models.py`.
* **VAD:** the default `EnergyVAD` is simple and only looks at signal energy. For a real microphone in a noisy room, swap in a model-based VAD (Silero, WebRTC) through `AudioPipeline(vad=...)` in `agent.py`.
* **Licenses:** Eliana-ASR and F5-TTS-Vietnamese are CC BY-NC-SA 4.0, for non-commercial use only.
