"""Load the LLM, STT and TTS from the folders in voice_agent/models/."""

from __future__ import annotations

import time
from pathlib import Path

from vinagent.providers import ElianaSTT, F5TTSVietnamese, HuggingFaceChatModel
from vinagent.providers.huggingface_llm import resolve_device

from voice_agent.config import MODELS, VoiceAgentConfig
from voice_agent.download import is_downloaded


def local_model(name: str) -> Path:
    spec = MODELS[name]
    if not is_downloaded(spec):
        raise FileNotFoundError(
            f"Model {spec.repo_id} not found in {spec.local_dir}. "
            f"Run: python -m voice_agent.download {name}"
        )
    return spec.local_dir


def llm_device(cfg: VoiceAgentConfig) -> str:
    """ "auto": cuda if available, otherwise cpu, leaving MPS to the TTS."""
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
