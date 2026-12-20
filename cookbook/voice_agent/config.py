"""Paths and default parameters of the voice agent.

Every artifact lives inside voice_agent/:

    voice_agent/
    ├── models/                      weights downloaded from Hugging Face (download.py)
    │   ├── qwen3.5-0.8b/
    │   ├── eliana-asr-1.0-vi/
    │   ├── f5-tts-vietnamese-vivoice/
    │   └── vocos-mel-24khz/
    └── artifacts/hf_voice_demo/
        ├── ref.wav                  reference voice for F5-TTS
        └── tro_ly_giong_noi/        the Agent's memory and tools
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts" / "hf_voice_demo"


@dataclass(frozen=True)
class ModelSpec:
    """A Hugging Face repo and where it is stored inside models/."""

    repo_id: str
    local_dir: Path
    allow_patterns: Optional[Tuple[str, ...]] = None  # None: download the whole repo
    size: str = ""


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

# Reference voice for F5-TTS: 3-12 seconds; REF_TEXT must match the spoken words exactly.
REF_WAV = ARTIFACTS_DIR / "ref.wav"
REF_TEXT = "cả hai bên hãy cố gắng hiểu cho nhau"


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
    # Pipeline audio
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
